"""Local neural models, loaded lazily onto the compute device. No API keys.

    embed()         sentence embeddings for retrieval, de-duplication and matching
    nli()           natural-language inference: does text A entail or contradict text B
    rerank()        cross-encoder relevance of passages to one query
    rerank_pairs()  cross-encoder relevance of each (query, passage) pair, in one batch

No network at run time: serve-time loads use the local cache only (the server also sets
HF_HUB_OFFLINE); only `ponder setup` downloads (warm(download=True)).
If a model cannot be loaded, `embed()` falls back to hashed character n-grams
(lexical, typo-tolerant) and `nli()` / `rerank()` report backend "unavailable";
callers must surface the backend name in their result, and `unavailable_hint(kind)`
says what to do about it. A GPU out-of-memory error while loading is not remembered:
it is re-raised (the @tool wrapper retries elsewhere) and the next call loads again.

Model probabilities (nli, rerank, rerank_pairs) are rounded to 3 decimals so thresholds
compare the same values on CPU and GPU (except within 0.0005 of a rounding boundary).

Embeddings are computed once per distinct text, cached in memory (24 entries and
PONDER_EMBED_CACHE_MB, default 1024) and, for the neural model and corpora of
1,000+ distinct texts in a persisted workspace, on disk under <workspace>/.embeddings
(PONDER_EMBED_DISK_MB, default 2048; delete the folder to clear it).

    PONDER_EMBED_MODEL   default BAAI/bge-small-en-v1.5
    PONDER_NLI_MODEL     default cross-encoder/nli-deberta-v3-small
    PONDER_RERANK_MODEL  default cross-encoder/ms-marco-MiniLM-L-6-v2
    PONDER_MODELS=off    never load neural models (lexical fallbacks only)
"""

from __future__ import annotations

import hashlib
import logging
import os
import re
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Sequence

import numpy as np
import torch

from . import device

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

log = logging.getLogger("ponder.models")

NLI_LABELS = ("entailment", "contradiction", "neutral")
HASH_DIM = 4096
DECIMALS = 3
_BGE_QUERY = "Represent this sentence for searching relevant passages: "

_lock = threading.RLock()
_loaded: dict[str, Any] = {}
_failed: dict[str, tuple[str, str]] = {}
_cache: "OrderedDict[tuple, torch.Tensor]" = OrderedDict()
_CACHE_ITEMS = 24
_DISK_MIN_TEXTS = 1000
_allow_download = False

HINT_OFF = "models are switched off (PONDER_MODELS=off); unset it and run 'ponder setup' if they are not downloaded"
HINT_MISSING = "run 'ponder setup' once to download the local models"


def _name(kind: str) -> str:
    defaults = {
        "embed": "BAAI/bge-small-en-v1.5",
        "nli": "cross-encoder/nli-deberta-v3-small",
        "rerank": "cross-encoder/ms-marco-MiniLM-L-6-v2",
    }
    return os.environ.get(f"PONDER_{kind.upper()}_MODEL", defaults[kind])


def _enabled() -> bool:
    return os.environ.get("PONDER_MODELS", "on").strip().lower() not in ("off", "0", "false", "no")


def _construct(cls: Any, name: str, dev: str, *, local_only: bool = True) -> Any:
    """The only place a model class is instantiated (tests monkeypatch it)."""
    return cls(name, device=dev, local_files_only=local_only)


def _failure_tag(exc: BaseException) -> str:
    """'missing' when the weights are not in the local cache, else 'broken'."""
    text = str(exc)
    low = text.lower()
    if isinstance(exc, OSError) or type(exc).__name__ in ("LocalEntryNotFoundError", "EntryNotFoundError", "RepositoryNotFoundError"):
        return "missing"
    if "not found" in low or "local_files_only" in text or "local cache" in low:
        return "missing"
    return "broken"


def _attempt(kind: str, *, local_only: bool = True) -> Any | None:
    """Construct the model for the current device (caller holds _lock). OOM is re-raised, never recorded."""
    name = _name(kind)
    dev = str(device.get())
    key, fkey = f"{kind}:{name}:{dev}", f"{kind}:{name}"
    if not local_only and not _allow_download:
        local_only = True
    try:
        from sentence_transformers import CrossEncoder, SentenceTransformer

        cls = SentenceTransformer if kind == "embed" else CrossEncoder
        model = _construct(cls, name, dev, local_only=local_only)
    except Exception as exc:
        if device.is_oom(exc):
            log.warning("loading model %s on %s ran out of GPU memory; not remembered, the next call retries", name, dev)
            device.empty_cache()
            raise
        tag = _failure_tag(exc)
        _failed[fkey] = (tag, f"{type(exc).__name__}: {exc}"[:200])
        log.warning("model %s unavailable (%s): %s", name, tag, _failed[fkey][1])
        return None
    _loaded[key] = model
    _failed.pop(fkey, None)
    return model


def _load(kind: str) -> Any | None:
    """Load a model once per device from the local cache; None if unavailable (reason kept in `_failed`).

    A GPU out-of-memory error is re-raised and not remembered, so the call can be retried on another
    device and a later call loads again.
    """
    name = _name(kind)
    key, fkey = f"{kind}:{name}:{device.get()}", f"{kind}:{name}"
    with _lock:
        if not _enabled():
            return None
        if key in _loaded:
            return _loaded[key]
        if fkey in _failed:
            return None
        return _attempt(kind, local_only=True)


def unavailable_hint(kind: str) -> str:
    """What to do when model `kind` ('embed', 'nli' or 'rerank') is not available."""
    if not _enabled():
        return HINT_OFF
    try:
        failure = _failed.get(f"{kind}:{_name(kind)}")
    except KeyError:
        return HINT_MISSING
    if failure is not None and failure[0] == "broken":
        return f"the model failed to load ({failure[1][:80]}); restart the server"
    return HINT_MISSING


def _digest(texts: Sequence[str]) -> str:
    h = hashlib.blake2b(digest_size=16)
    for t in texts:
        h.update(t.encode("utf-8", "replace"))
        h.update(b"\x00")
    return h.hexdigest()


def _safe(text: object) -> str:
    """A string the tokenizers and the disk can take: half a character (text cut mid-emoji) becomes '?'."""
    t = "" if text is None else str(text)
    try:
        t.encode("utf-8")
        return t
    except UnicodeEncodeError:
        return t.encode("utf-8", "replace").decode("utf-8")


def _hash_embed(texts: Sequence[str]) -> torch.Tensor:
    from sklearn.feature_extraction.text import HashingVectorizer

    vec = HashingVectorizer(analyzer="char_wb", ngram_range=(3, 5), n_features=HASH_DIM, alternate_sign=True, norm="l2", lowercase=True)
    out = torch.empty((len(texts), HASH_DIM), dtype=device.F32, device=device.get())
    for start in range(0, len(texts), 8192):
        block = vec.transform(texts[start : start + 8192]).toarray().astype(np.float32)
        out[start : start + 8192] = torch.from_numpy(block).to(device.get())
    return out


def _env_mib(name: str, default: float) -> int:
    try:
        mib = float(os.environ.get(name, str(default)))
    except ValueError:
        mib = float(default)
    return int(max(0.0, mib) * 2**20)


def _nbytes(t: torch.Tensor) -> int:
    return int(t.numel() * t.element_size())


def _cache_put(key: tuple, value: torch.Tensor) -> None:
    """Insert into the memory cache, then evict oldest entries beyond 24 items or PONDER_EMBED_CACHE_MB."""
    cap = _env_mib("PONDER_EMBED_CACHE_MB", 1024)
    with _lock:
        _cache[key] = value
        _cache.move_to_end(key)
        while len(_cache) > _CACHE_ITEMS:
            _cache.popitem(last=False)
        total = sum(_nbytes(t) for t in _cache.values())
        while _cache and total > cap:
            _old, dropped = _cache.popitem(last=False)
            total -= _nbytes(dropped)


def _cache_bytes() -> int:
    with _lock:
        return sum(_nbytes(t) for t in _cache.values())


def _disk_dir() -> Path | None:
    """<workspace>/.embeddings when the workspace keeps files on disk, else None."""
    try:
        from .store import get_store

        store = get_store()
        if not getattr(store, "persist", False) or getattr(store, "root", None) is None:
            return None
        return Path(store.root) / ".embeddings"
    except Exception as exc:  # pragma: no cover
        log.debug("embedding disk cache unavailable: %s", exc)
        return None


def _disk_path(backend: str, dev: torch.device, is_query: bool, uniq: Sequence[str]) -> Path | None:
    """The cache file for these distinct texts. The digest also covers the full model name, so two models
    with the same short name (e.g. a fine-tuned copy in a local folder) never share vectors."""
    folder = _disk_dir()
    if folder is None:
        return None
    safe_backend = re.sub(r"[^A-Za-z0-9._-]+", "_", backend)[:80]
    digest = _digest([f"model={_name('embed')}", *uniq])
    return folder / f"{safe_backend}-{dev.type}-{'q' if is_query else 'p'}-{digest}.npy"


def _disk_read(path: Path, rows: int, dim: int) -> np.ndarray | None:
    try:
        if not path.is_file():
            return None
        arr = np.load(path, allow_pickle=False, mmap_mode=None)
        if arr.dtype != np.float32 or arr.shape != (rows, dim):
            log.debug("embedding cache file %s has shape %s %s, expected (%d, %d) float32; ignored", path, arr.shape, arr.dtype, rows, dim)
            return None
        if not np.isfinite(arr).all():
            log.debug("embedding cache file %s holds NaN or infinite values; ignored", path)
            return None
        try:
            os.utime(path)
        except OSError:
            pass
        return arr
    except Exception as exc:
        log.debug("embedding cache file %s not read: %s", path, exc)
        return None


_TMP_STALE_S = 3600


def _disk_write(path: Path, arr: np.ndarray) -> None:
    """Write atomically (temporary file, then os.replace); any failure is logged at debug level and ignored."""
    tmp = path.with_name(f"{path.name}.tmp-{os.getpid()}-{threading.get_ident()}")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(tmp, "wb") as fh:
            np.save(fh, np.ascontiguousarray(arr, dtype=np.float32), allow_pickle=False)
        os.replace(tmp, path)
    except Exception as exc:
        log.debug("embedding cache file %s not written: %s", path, exc)
        try:
            tmp.unlink(missing_ok=True)
        except OSError:
            pass
        return
    _disk_evict(path.parent, keep=path)


def _disk_evict(folder: Path, keep: Path) -> None:
    """Delete the oldest files (by mtime) while the folder holds more than PONDER_EMBED_DISK_MB.

    Temporary files older than an hour (left by a process killed while writing) are removed too."""
    cap = _env_mib("PONDER_EMBED_DISK_MB", 2048)
    try:
        now = time.time()
        for f in folder.glob("*.npy.tmp-*"):
            try:
                if now - f.stat().st_mtime > _TMP_STALE_S:
                    f.unlink()
            except OSError:
                continue
        files = []
        for f in folder.glob("*.npy"):
            try:
                st = f.stat()
            except OSError:
                continue
            files.append((st.st_mtime_ns, f.name, f, st.st_size))
        total = sum(size for *_rest, size in files)
        if total <= cap:
            return
        files.sort(key=lambda r: (r[2] == keep, r[0], r[1]))
        for _mtime, _name_, f, size in files:
            if total <= cap:
                break
            try:
                f.unlink()
                total -= size
            except OSError:
                continue
    except OSError as exc:
        log.debug("embedding cache eviction in %s failed: %s", folder, exc)


def _dimension(model: Any) -> int:
    getter = getattr(model, "get_embedding_dimension", None) or model.get_sentence_embedding_dimension
    return int(getter())


def embed(texts: Sequence[str], *, is_query: bool = False, batch_size: int = 256) -> tuple[torch.Tensor, str]:
    """Embed texts. Returns (L2-normalised float32 [n, d] tensor on the compute device, backend name).

    Backend is the model's short name, or "hash-ngram" for the lexical fallback.
    Set `is_query=True` for a search query matched against passages. Each distinct
    text is encoded once (repeats are gathered from it); results are cached by
    content in memory and, for large corpora in a persisted workspace, on disk.
    """
    items = [_safe(t) for t in texts]
    device.mark()
    model = _load("embed")
    backend = _name("embed").split("/")[-1] if model is not None else "hash-ngram"
    dev = device.get()
    if not items:
        dim = HASH_DIM if model is None else _dimension(model)
        return torch.empty((0, int(dim)), dtype=device.F32, device=dev), backend
    key = (backend if model is None else _name("embed"), str(dev), bool(is_query), len(items), _digest(items))
    with _lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key], backend
    uniq = list(dict.fromkeys(items))
    vecs: torch.Tensor | None = None
    disk = _disk_path(backend, dev, is_query, uniq) if (model is not None and len(uniq) >= _DISK_MIN_TEXTS) else None
    if disk is not None:
        arr = _disk_read(disk, len(uniq), _dimension(model))
        if arr is not None:
            vecs = torch.from_numpy(arr).to(device=dev, dtype=device.F32)
    if vecs is None:
        if model is None:
            vecs = _hash_embed(uniq)
        else:
            feed = [_BGE_QUERY + t for t in uniq] if (is_query and "bge" in backend.lower()) else uniq
            with torch.inference_mode():
                enc = model.encode(
                    feed, batch_size=batch_size, convert_to_tensor=True, normalize_embeddings=True, show_progress_bar=False
                )
            vecs = enc.to(device=dev, dtype=device.F32).clone()
            if disk is not None:
                _disk_write(disk, device.numpy(vecs))
    if len(uniq) < len(items):
        pos = {t: i for i, t in enumerate(uniq)}
        inverse = torch.as_tensor([pos[t] for t in items], dtype=torch.long, device=vecs.device)
        out = vecs.index_select(0, inverse)
    else:
        out = vecs
    _cache_put(key, out)
    return out, backend


def _round(values: np.ndarray) -> np.ndarray:
    return np.round(np.asarray(values, dtype=np.float64), DECIMALS)


def nli(premises: Sequence[str], hypotheses: Sequence[str], batch_size: int = 128) -> tuple[np.ndarray | None, str]:
    """Inference for each (premise, hypothesis) pair.

    Returns (probabilities [n, 3] in the order NLI_LABELS = entailment,
    contradiction, neutral, rounded to 3 decimals; backend name). Probabilities
    are None and backend is "unavailable" when the model cannot be loaded.

    NLI models are unreliable on unrelated pairs (they often say
    "contradiction"). Gate on topical relevance first, e.g. embedding cosine,
    and only trust NLI for pairs that are about the same thing.
    """
    if len(premises) != len(hypotheses):
        raise ValueError("premises and hypotheses differ in length")
    model = _load("nli")
    if model is None:
        return None, "unavailable"
    device.mark()
    if not len(premises):
        return np.empty((0, 3)), _name("nli").split("/")[-1]
    pairs = [(_safe(p), _safe(h)) for p, h in zip(premises, hypotheses)]
    with torch.inference_mode():
        logits = model.predict(pairs, batch_size=batch_size, convert_to_tensor=True, show_progress_bar=False)
        probs = torch.softmax(logits.to(torch.float32), dim=1)
    id2label = {int(k): str(v).lower() for k, v in model.model.config.id2label.items()}
    order = [next(i for i, lab in id2label.items() if lab.startswith(want[:6])) for want in NLI_LABELS]
    return _round(device.numpy(probs[:, order])), _name("nli").split("/")[-1]


def rerank_pairs(queries: Sequence[str], texts: Sequence[str], batch_size: int = 128) -> tuple[np.ndarray | None, str]:
    """Cross-encoder relevance of each (queries[i], texts[i]) pair in one batched call.

    Returns (scores in 0..1 rounded to 3 decimals, backend) or (None, "unavailable").
    """
    if len(queries) != len(texts):
        raise ValueError("queries and texts differ in length")
    model = _load("rerank")
    if model is None:
        return None, "unavailable"
    device.mark()
    if not len(texts):
        return np.empty(0), _name("rerank").split("/")[-1]
    with torch.inference_mode():
        logits = model.predict(
            [(_safe(q), _safe(t)) for q, t in zip(queries, texts)],
            batch_size=batch_size,
            convert_to_tensor=True,
            show_progress_bar=False,
        )
        scores = torch.sigmoid(logits.to(torch.float32).reshape(-1))
    return _round(device.numpy(scores)), _name("rerank").split("/")[-1]


def rerank(query: str, texts: Sequence[str], batch_size: int = 128) -> tuple[np.ndarray | None, str]:
    """Cross-encoder relevance of each text to the query: (scores in 0..1, 3 decimals, backend) or (None, "unavailable")."""
    return rerank_pairs([query] * len(texts), texts, batch_size=batch_size)


def status() -> dict[str, Any]:
    """Which models are configured, loaded or unavailable; unavailable ones carry `reason` and `remedy`."""
    out: dict[str, Any] = {}
    enabled = _enabled()
    for kind in ("embed", "nli", "rerank"):
        name = _name(kind)
        fkey = f"{kind}:{name}"
        loaded = any(k.startswith(fkey + ":") for k in list(_loaded))
        failure = _failed.get(fkey)
        if not enabled:
            state = "off"
        elif loaded:
            state = "loaded"
        elif failure is not None:
            state = "unavailable"
        else:
            state = "not loaded yet"
        out[kind] = {"model": name, "state": state}
        if state == "off":
            out[kind]["reason"] = "PONDER_MODELS=off"
            out[kind]["remedy"] = unavailable_hint(kind)
        elif state == "unavailable":
            out[kind]["reason"] = failure[1]
            out[kind]["remedy"] = unavailable_hint(kind)
    return out


def warm(kinds: Sequence[str] = ("embed", "nli", "rerank"), download: bool = True) -> dict[str, Any]:
    """Load the named models now; with download=True (only `ponder setup`) fetch any that are not cached."""
    global _allow_download
    with _lock:
        _allow_download = bool(download)
        try:
            for kind in kinds:
                try:
                    model = _load(kind)
                    fkey = f"{kind}:{_name(kind)}"
                    if model is None and download and _enabled() and _failed.get(fkey, ("",))[0] == "missing":
                        _attempt(kind, local_only=False)
                except Exception as exc:
                    log.warning("model %s not loaded: %s", kind, exc)
        finally:
            _allow_download = False
    return status()


def clear_cache() -> None:
    """Empty the in-memory embedding cache (the disk cache stays)."""
    with _lock:
        _cache.clear()
