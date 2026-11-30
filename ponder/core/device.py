"""Compute backend.

Every numeric kernel in this package runs on torch tensors placed by this module,
so the whole toolset runs on an NVIDIA GPU when one is present and on CPU otherwise.

    PONDER_DEVICE = auto (default) | cuda | cuda:N | cpu

`auto` and `cuda` pick the CUDA GPU with the most free memory. A tool result
carries `"device"` whenever a kernel actually ran through `tensor()`.

GPU memory pressure (the GPU is shared with other programs):

    is_oom(exc)        True for every form a CUDA memory failure takes (OutOfMemoryError,
                       AcceleratorError, cuBLAS / cuSOLVER / cuDNN handle allocation failures)
    use(dev)           per-call override of the device (a context manager); get() follows it
    fallback()         where to retry after an OOM: a GPU with clearly more free memory, else the CPU
    repick()           choose the process device again (after a fallback) unless it is pinned
    retry_elsewhere(fn) run fn; after an OOM run it once more on fallback() (or the CPU) and re-pick
    release_if_large() return cached GPU memory above PONDER_GPU_KEEP_MB (default 2048)

    PONDER_CPU_FALLBACK = 1 (default) | 0   retry a call that ran out of GPU memory elsewhere
"""

from __future__ import annotations

import contextvars
import os
import re
import subprocess
import threading
from contextlib import contextmanager
from typing import Any, Iterator

import numpy as np
import torch

F64 = torch.float64
F32 = torch.float32

_lock = threading.Lock()
_device: torch.device | None = None
_used: contextvars.ContextVar[str | None] = contextvars.ContextVar("ponder_device_used", default=None)
_override: contextvars.ContextVar[torch.device | None] = contextvars.ContextVar("ponder_device_override", default=None)

OOM_HINT = (
    "The GPU is busy (other programs are using its memory). Narrow the input with query_data "
    "(fewer rows or columns) or call again in a minute; a server operator can pin PONDER_DEVICE=cpu."
)
_OOM_MARKS = (
    "out of memory",
    "CUBLAS_STATUS_ALLOC_FAILED",
    "CUBLAS_STATUS_NOT_INITIALIZED",
    "CUSOLVER_STATUS_ALLOC_FAILED",
    "CUSOLVER_STATUS_INTERNAL_ERROR",
    "cusolverDnCreate",
    "cublasCreate",
    "CUDNN_STATUS_ALLOC_FAILED",
)
_FALLBACK_MARGIN_MIB = 2048


def _torch_uuids(count: int) -> list[str]:
    """'GPU-<uuid>' of each torch device index (no CUDA context is created); [] when torch cannot tell."""
    try:
        return [f"GPU-{torch.cuda.get_device_properties(i).uuid}" for i in range(count)]
    except Exception:
        return []


def _gpu_free_rows() -> list[tuple[int, int]]:
    """(torch device index, free MiB) for every visible GPU, asked of nvidia-smi so no CUDA context is
    created per GPU.

    nvidia-smi numbers GPUs physically (PCI order, all of them) while torch numbers the GPUs it can see
    (CUDA_VISIBLE_DEVICES, CUDA_DEVICE_ORDER), so rows are matched to torch indices by GPU UUID; when the
    UUIDs cannot be matched the nvidia-smi index is used as is. Empty when nvidia-smi is missing or fails.
    """
    try:
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=index,uuid,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=5,
            check=True,
        ).stdout
        rows: list[tuple[int, str, int]] = []
        for line in out.strip().splitlines():
            parts = [p.strip() for p in line.split(",")]
            if len(parts) != 3:
                continue
            try:
                rows.append((int(parts[0]), parts[1], int(parts[2])))
            except ValueError:
                continue
        count = torch.cuda.device_count()
        logical = {u: i for i, u in enumerate(_torch_uuids(count))}
        if logical and any(u in logical for _i, u, _f in rows):
            return sorted((logical[u], free) for _i, u, free in rows if u in logical)
        return [(i, free) for i, _u, free in rows if i < count]
    except Exception:
        return []


def _freest_gpu() -> int:
    """Index of the GPU with the most free memory (ties: lowest index); 0 when nvidia-smi cannot tell."""
    rows = _gpu_free_rows()
    if rows:
        return max(rows, key=lambda r: (r[1], -r[0]))[0]
    return 0


def _pick() -> torch.device:
    want = os.environ.get("PONDER_DEVICE", "auto").strip().lower() or "auto"
    if want == "cpu" or not torch.cuda.is_available():
        return torch.device("cpu")
    if re.fullmatch(r"cuda:\d+", want):
        index = int(want.split(":", 1)[1])
        if index < torch.cuda.device_count():
            return torch.device(f"cuda:{index}")
    return torch.device(f"cuda:{_freest_gpu()}")


def get() -> torch.device:
    """The compute device: the per-call override set by use() when there is one, else the process
    device (resolved once per process)."""
    over = _override.get()
    if over is not None:
        return over
    global _device
    if _device is None:
        with _lock:
            if _device is None:
                _device = _pick()
    return _device


def reset() -> None:
    """Forget the resolved device and the override of the current context (tests, or after changing PONDER_DEVICE)."""
    global _device
    with _lock:
        _device = None
    _override.set(None)


def _as_device(dev: Any) -> torch.device:
    out = dev if isinstance(dev, torch.device) else torch.device(str(dev).strip().lower())
    if out.type == "cuda" and out.index is None:
        try:
            index = torch.cuda.current_device() if torch.cuda.is_available() else 0
        except Exception:
            index = 0
        out = torch.device(f"cuda:{index}")
    return out


@contextmanager
def use(dev: Any) -> Iterator[torch.device]:
    """Run the block on `dev` (a torch.device or a name such as 'cpu' / 'cuda:1'): get(), name(), is_gpu(),
    free_bytes(), row_chunk(), tensor(), empty_cache() and info() follow it. Restored on exit.

    `dev=None` runs the block on the process device (no override)."""
    target = None if dev is None else _as_device(dev)
    token = _override.set(target)
    try:
        yield target if target is not None else get()
    finally:
        _override.reset(token)


def overridden() -> bool:
    """True inside a use() block."""
    return _override.get() is not None


def pinned() -> bool:
    """True when PONDER_DEVICE names one device ('cpu' or 'cuda:N'), so it is never re-chosen."""
    want = os.environ.get("PONDER_DEVICE", "auto").strip().lower()
    return want == "cpu" or re.fullmatch(r"cuda:\d+", want) is not None


def _fallback_enabled() -> bool:
    return os.environ.get("PONDER_CPU_FALLBACK", "1").strip().lower() not in ("0", "off", "false", "no")


def fallback() -> torch.device | None:
    """Where to retry a call that ran out of GPU memory.

    None when PONDER_CPU_FALLBACK is off or the current device already is the CPU; another GPU
    when nvidia-smi shows it with more than 2 GiB more free memory than the current one; else the CPU.
    When PONDER_DEVICE pins one GPU ('cuda:N'), the other GPUs are left alone and the retry goes
    to the CPU. Never creates a CUDA context on another GPU just to ask.
    """
    if not _fallback_enabled():
        return None
    cur = get()
    if cur.type != "cuda":
        return None
    if pinned():
        return torch.device("cpu")
    index = cur.index if cur.index is not None else 0
    rows = _gpu_free_rows()
    free = dict(rows)
    others = [(i, f) for i, f in rows if i != index]
    if others:
        best_i, best_free = max(others, key=lambda r: (r[1], -r[0]))
        cur_free = free.get(index)
        if cur_free is None:
            try:
                cur_free = int(torch.cuda.mem_get_info(cur)[0] // 2**20)
            except Exception:
                cur_free = None
        if cur_free is not None and best_free - cur_free > _FALLBACK_MARGIN_MIB:
            return torch.device(f"cuda:{best_i}")
    return torch.device("cpu")


def repick() -> None:
    """Choose the process device again on the next get() (after a fallback), unless PONDER_DEVICE pins it.

    Only the process device is forgotten; a use() override of the current context stays in force.
    """
    global _device
    if pinned():
        return
    with _lock:
        _device = None


def retry_elsewhere(fn: Any, *args: Any, **kwargs: Any) -> tuple[Any, str | None]:
    """(fn(*args, **kwargs), None); after a GPU memory failure, (the same run on fallback(), that device's name).

    For GPU work a tool does after it has saved something, which core.result.tool can no longer retry as a whole:
    the cache is emptied, the work runs once more on fallback() (the CPU when there is none, so a pinned
    PONDER_DEVICE=cuda:N still finishes) and the process device is re-picked, so the next call does not start
    on the full GPU again. Other errors, a second failure, and any failure with
    PONDER_CPU_FALLBACK=0 propagate.
    """
    try:
        return fn(*args, **kwargs), None
    except Exception as exc:  # noqa: BLE001
        if not is_oom(exc) or not _fallback_enabled() or get().type != "cuda":
            raise
    empty_cache()
    alt = fallback() or torch.device("cpu")
    try:
        with use(alt):
            out = fn(*args, **kwargs)
    except Exception as exc:  # noqa: BLE001
        if alt.type != "cuda" or not is_oom(exc):
            raise
        empty_cache()
        alt = torch.device("cpu")
        with use(alt):
            out = fn(*args, **kwargs)
    if not overridden():
        repick()
    return out, str(alt)


def _keep_bytes() -> int:
    try:
        mib = float(os.environ.get("PONDER_GPU_KEEP_MB", "2048"))
    except ValueError:
        mib = 2048.0
    return int(max(0.0, mib) * 2**20)


def release_if_large() -> None:
    """Give cached GPU memory back to the driver when torch holds more than PONDER_GPU_KEEP_MB (default 2048) MiB."""
    dev = get()
    if dev.type != "cuda":
        return
    try:
        if torch.cuda.memory_reserved(dev) > _keep_bytes():
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()
    except Exception:
        pass


def _oom_one(exc: BaseException | None) -> bool:
    if exc is None:
        return False
    if isinstance(exc, torch.OutOfMemoryError):
        return True
    accel = getattr(torch, "AcceleratorError", None)
    kinds: tuple[type, ...] = (RuntimeError,) + ((accel,) if isinstance(accel, type) else ())
    if isinstance(exc, kinds):
        try:
            text = str(exc)
        except Exception:
            return False
        return any(mark in text for mark in _OOM_MARKS)
    return False


def is_oom(exc: BaseException) -> bool:
    """True when `exc` is a CUDA memory failure in any of its forms (also one level down its __cause__ / __context__).

    Other errors, e.g. 'device-side assert triggered', are never classed as OOM.
    """
    if _oom_one(exc):
        return True
    return _oom_one(getattr(exc, "__cause__", None)) or _oom_one(getattr(exc, "__context__", None))


def name() -> str:
    return str(get())


def is_gpu() -> bool:
    return get().type == "cuda"


def mark() -> None:
    """Record that the current tool call ran a kernel on the compute device."""
    _used.set(name())


def used() -> str | None:
    return _used.get()


def begin_call() -> contextvars.Token:
    return _used.set(None)


def end_call(token: contextvars.Token) -> str | None:
    value = _used.get()
    _used.reset(token)
    return value


def tensor(x: Any, dtype: torch.dtype | None = F64) -> torch.Tensor:
    """Put array-like `x` on the compute device. float64 by default (statistics); pass F32 for embeddings.

    `dtype=None` keeps the source dtype (use for integer indices and booleans).
    """
    mark()
    if isinstance(x, torch.Tensor):
        return x.to(device=get(), dtype=dtype) if dtype is not None else x.to(get())
    arr = np.asarray(x)
    if arr.dtype == object:
        arr = arr.astype(np.float64)
    elif not arr.flags.writeable:
        arr = arr.copy()
    out = torch.as_tensor(arr)
    return out.to(device=get(), dtype=dtype) if dtype is not None else out.to(get())


def numpy(t: Any) -> np.ndarray:
    """Bring a tensor back to a numpy array (no-op for arrays)."""
    if isinstance(t, torch.Tensor):
        return t.detach().cpu().numpy()
    return np.asarray(t)


def row_chunk(n_cols: int, itemsize: int = 8, budget_bytes: int | None = None) -> int:
    """Rows per block so a [rows, n_cols] temporary stays inside the memory budget.

    Use for pairwise kernels: loop over row blocks of this size instead of
    materialising an n x n matrix.
    """
    if budget_bytes is None:
        budget_bytes = free_bytes() // 8 if is_gpu() else 1 << 29
        budget_bytes = max(1 << 26, min(budget_bytes, 1 << 31))
    return max(1, int(budget_bytes // max(1, n_cols * itemsize)))


def free_bytes() -> int:
    if is_gpu():
        try:
            free, _total = torch.cuda.mem_get_info(get())
            return int(free)
        except Exception:
            return 1 << 30
    return 1 << 32


def empty_cache() -> None:
    dev = get()
    if dev.type == "cuda":
        try:
            with torch.cuda.device(dev):
                torch.cuda.empty_cache()
        except Exception:
            pass


def info() -> dict[str, Any]:
    """Device facts for diagnostics."""
    dev = get()
    out: dict[str, Any] = {"device": str(dev), "torch": torch.__version__}
    if dev.type == "cuda":
        free, total = torch.cuda.mem_get_info(dev)
        out.update(
            gpu=torch.cuda.get_device_name(dev),
            gpu_count=torch.cuda.device_count(),
            free_gb=round(free / 2**30, 1),
            total_gb=round(total / 2**30, 1),
            cuda=torch.version.cuda,
        )
    else:
        out["note"] = "no CUDA GPU in use; kernels run on CPU"
    return out
