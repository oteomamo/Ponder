"""Small local model judge for Ponder posts.

The judge reads ONE post, a one-line claim made by the keyword rules and at most 8 official
evidence lines, and answers {"verdict": supports|contradicts|unrelated|insufficient, "reason"}.
Everything else (topic, place, resource choice, rule stances) is decided before it runs, so the
model has very little to do.

    judge = Judge()                    # model from PONDER_LLM, else DEFAULT_MODEL; "off" disables
    judge.start_background_load()      # at app startup; never blocks
    judge.status()                     # {model, loaded, loading, device, error} for /health
    judge.judge(post, claim, lines)    # {verdict, reason, ms, model, error, cached}; never raises
    await judge.ajudge(post, claim, lines)

Import-light: torch and transformers are imported only inside the loader thread.
Offline only: the snapshot is resolved in the local Hugging Face cache and loaded by path with
local_files_only=True; HF_HUB_OFFLINE / TRANSFORMERS_OFFLINE are set before the lazy import.
"""
from __future__ import annotations

import ast
import asyncio
import gc
import hashlib
import json
import os
import re
import sys
import threading
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable, Iterable

VERDICTS = ("supports", "contradicts", "unrelated", "insufficient")

DEFAULT_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BENCH_MODELS = ("Qwen/Qwen3-0.6B", "Qwen/Qwen3-1.7B", "Qwen/Qwen3-4B-Instruct-2507")

PROMPT_PATH = Path(__file__).resolve().parent / "prompts" / "judge.md"

MAX_POST_CHARS = 500
MAX_CLAIM_CHARS = 160
MAX_LINES = 8
MAX_LINE_CHARS = 200
MAX_REASON_WORDS = 25
MAX_NEW_TOKENS = 80
DEFAULT_TIMEOUT_S = 6.0
CACHE_SIZE = 512
GPU_HEADROOM_BYTES = 1 << 30
RETRY_AFTER_S = 300.0

OFF_VALUES = {"off", "none", "no", "0", "false", "disabled", "disable"}

SYNONYMS: dict[str, str] = {}
for _v, _words in {
    "supports": ("supports", "support", "supported", "supporting", "supportive", "confirms", "confirm",
                 "confirmed", "confirming", "corroborates", "corroborated", "consistent", "verified"),
    "contradicts": ("contradicts", "contradict", "contradicted", "contradicting", "contradiction",
                    "contradictory", "refutes", "refute", "refuted", "disproves", "disproved", "denies",
                    "inconsistent"),
    "unrelated": ("unrelated", "not related", "irrelevant", "not relevant", "off topic", "no coverage",
                  "not covered", "does not cover", "unrelated evidence"),
    "insufficient": ("insufficient", "insufficient evidence", "insufficient data", "insufficient information",
                     "inconclusive", "unclear", "uncertain", "unknown", "undetermined", "undecided",
                     "cannot decide", "cannot determine", "cannot tell", "cant decide", "cant tell",
                     "can not decide", "not enough", "not enough evidence", "unverified", "unverifiable",
                     "neutral"),
}.items():
    for _w in _words:
        SYNONYMS[_w] = _v

TOPIC_NOUN = {
    "flood": "flooding", "wind": "wind damage", "outage": "a power outage", "downed_line": "a downed line",
    "road_closure": "a blocked road", "evacuation": "an evacuation order", "fire": "a fire",
    "trapped": "someone trapped", "medical": "a medical emergency",
}


def make_claim(topic: str | None, place: str | None = None, posted: str | None = None, *,
               zone: str | None = None, question: bool = False, negated: bool = False) -> str:
    """The one-line claim the judge expects, from keyword-rule output.

    make_claim("outage", "Levy Ave", "14:05 EST", zone="A")
    -> "a power outage at Levy Ave (zone A), posted 14:05 EST"
    negated=True adds "; the post says it is over", question=True "; the post asks a question".
    """
    noun = TOPIC_NOUN.get(topic or "", (topic or "a hazard").replace("_", " "))
    s = noun
    if place:
        s += f" at {place}"
        if zone:
            s += f" (zone {zone})"
    elif zone:
        s += f" in zone {zone}"
    if negated:
        s += "; the post says it is over"
    if posted:
        s += f", posted {posted}"
    if question:
        s += "; the post asks a question"
    return _clip(_one_line(s), MAX_CLAIM_CHARS)


_CTRL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_THINK_TAG = re.compile(r"</?\s*think\s*>", re.I)


def _neutral(s: str) -> str:
    """Remove control characters and anything the chat template would read as a special token."""
    s = _CTRL.sub(" ", s.replace("\r\n", "\n").replace("\r", "\n"))
    s = s.replace("<|", "< |").replace("|>", "| >")
    s = _THINK_TAG.sub("(think)", s)
    return s.replace('"""', "''")


def _one_line(s: str) -> str:
    return " ".join(s.split())


def _clip(s: str, limit: int) -> str:
    if len(s) <= limit:
        return s
    return s[: limit - 1].rstrip() + "…"


def _as_text(x: Any) -> str:
    if x is None:
        return ""
    if isinstance(x, str):
        return x
    if isinstance(x, dict):
        for k in ("line", "text", "fact"):
            if isinstance(x.get(k), str):
                return x[k]
    for k in ("line", "text"):
        v = getattr(x, k, None)
        if isinstance(v, str):
            return v
    return str(x)


def prepare_inputs(post_text: Any, claim: Any, lines: Any) -> tuple[str, str, list[str]]:
    """Clean and truncate: post <= 500 chars, claim <= 160, at most 8 lines of <= 200 chars."""
    post = _neutral(_as_text(post_text)).strip()
    post = re.sub(r"\n{3,}", "\n\n", re.sub(r"[ \t]+", " ", post))
    post = _clip(post, MAX_POST_CHARS)
    claim_s = _clip(_one_line(_neutral(_as_text(claim))), MAX_CLAIM_CHARS)
    if lines is None:
        items: list[Any] = []
    elif isinstance(lines, (str, bytes, dict)):
        items = [lines.decode("utf-8", "replace") if isinstance(lines, bytes) else lines]
    else:
        try:
            items = list(lines)
        except TypeError:
            items = [lines]
    out: list[str] = []
    for it in items:
        t = _clip(_one_line(_neutral(_as_text(it))), MAX_LINE_CHARS)
        if t:
            out.append(t)
        if len(out) >= MAX_LINES:
            break
    return post, claim_s, out


_COMMENT = re.compile(r"<!--.*?-->", re.S)


def load_prompt(path: Path | str = PROMPT_PATH) -> tuple[str, str]:
    """(prompt text without HTML comments, version = sha256 of that text, 12 hex)."""
    text = _COMMENT.sub("", Path(path).read_text(encoding="utf-8")).strip()
    return text, hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


def build_user_message(post: str, claim: str, lines: list[str]) -> str:
    body = "\n".join(f"L{i}: {t}" for i, t in enumerate(lines, 1)) if lines else "(none)"
    return f'POST: """{post}"""\nCLAIM: {claim}\nOFFICIAL LINES:\n{body}'


def build_messages(prompt: str, post: str, claim: str, lines: list[str]) -> list[dict]:
    return [{"role": "system", "content": prompt},
            {"role": "user", "content": build_user_message(post, claim, lines)}]


_FENCE = re.compile(r"```[a-zA-Z]*")
_VERDICT_KV = re.compile(r"""["']?verdict["']?\s*[:=]\s*["']?([A-Za-z][A-Za-z '’_-]{1,40}?)\s*(?:["',}\n]|$)""", re.I)
_REASON_KV = re.compile(r"""["']?reason["']?\s*[:=]\s*["']([^"\n]*)""", re.I)


def _strip_think(s: str) -> str:
    s = re.sub(r"<think>.*?</think>", " ", s, flags=re.S | re.I)
    if re.search(r"</think>", s, re.I):
        s = re.split(r"</think>", s, flags=re.I)[-1]
    if re.search(r"<think>", s, re.I):
        s = re.split(r"<think>", s, flags=re.I)[0]
    return s


def _json_objects(s: str) -> Iterable[str]:
    """Every balanced {...} span, outermost first, honouring JSON strings."""
    i = 0
    while True:
        start = s.find("{", i)
        if start < 0:
            return
        depth, in_str, esc = 0, False, False
        end = -1
        for j in range(start, len(s)):
            c = s[j]
            if in_str:
                if esc:
                    esc = False
                elif c == "\\":
                    esc = True
                elif c == in_str:
                    in_str = False
                continue
            if c in "\"'" and (c == '"' or depth > 0 and s[j - 1] in "{:, "):
                in_str = c
            elif c == "{":
                depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    end = j
                    break
        if end < 0:
            return
        yield s[start:end + 1]
        i = end + 1


def _load_obj(span: str) -> dict | None:
    for attempt in (span, re.sub(r",\s*}", "}", span),
                    span.replace("“", '"').replace("”", '"')):
        try:
            v = json.loads(attempt)
            return v if isinstance(v, dict) else None
        except (ValueError, TypeError):
            pass
    try:
        v = ast.literal_eval(span)
        return v if isinstance(v, dict) else None
    except (ValueError, SyntaxError, TypeError, MemoryError, RecursionError):
        return None


def normalize_verdict(v: Any) -> str | None:
    if not isinstance(v, str):
        return None
    s = v.lower().replace("'", "").replace("’", "")
    s = re.sub(r"[^a-z]+", " ", s).strip()
    return SYNONYMS.get(s)


def _cap_words(s: str, n: int = MAX_REASON_WORDS) -> str:
    words = _one_line(s).split(" ")
    return " ".join(words[:n]) if words != [""] else ""


def parse_verdict(raw: Any) -> tuple[str | None, str, str | None]:
    """Model text -> (verdict | None, reason, error | None). Never raises."""
    try:
        if not isinstance(raw, str) or not raw.strip():
            return None, "", "unparseable"
        s = _FENCE.sub(" ", _strip_think(raw)).strip()
        for span in _json_objects(s):
            obj = _load_obj(span)
            if not obj:
                continue
            low = {str(k).strip().lower(): val for k, val in obj.items()}
            if "verdict" not in low:
                continue
            verdict = normalize_verdict(low["verdict"])
            if verdict is None:
                return None, "", "unparseable"
            reason = low.get("reason", low.get("explanation", ""))
            reason = reason if isinstance(reason, str) else ""
            return verdict, _cap_words(reason.strip().strip('"')), None
        matches = list(_VERDICT_KV.finditer(s))
        if matches:
            verdict = normalize_verdict(matches[-1].group(1))
            if verdict:
                r = _REASON_KV.search(s)
                return verdict, _cap_words(r.group(1)) if r else "", None
        return None, "", "unparseable"
    except Exception:                             # pragma: no cover
        return None, "", "unparseable"


class SnapshotError(RuntimeError):
    """The local snapshot is incomplete; retrying will not help."""


def hf_cache_dir() -> Path:
    if os.environ.get("HF_HUB_CACHE"):
        return Path(os.environ["HF_HUB_CACHE"])
    if os.environ.get("HF_HOME"):
        return Path(os.environ["HF_HOME"]) / "hub"
    return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_snapshot(model_id: str, cache_dir: Path | str | None = None) -> Path:
    """Local snapshot folder for a repo id (refs/main, else the trees/ listing, else the only or
    newest snapshot), or model_id itself when it is a directory. Raises FileNotFoundError."""
    p = Path(model_id).expanduser()
    if p.is_dir():
        return p
    repo = Path(cache_dir or hf_cache_dir()) / ("models--" + model_id.replace("/", "--"))
    snaps = repo / "snapshots"
    ref = repo / "refs" / "main"
    if ref.is_file():
        rev = ref.read_text().strip()
        if (snaps / rev).is_dir():
            return snaps / rev
    if not snaps.is_dir():
        raise FileNotFoundError(f"{model_id} is not in the local Hugging Face cache ({repo})")
    cands = [d for d in snaps.iterdir() if d.is_dir() and (d / "config.json").exists()]
    with_tree = [d for d in cands if (repo / "trees" / f"{d.name}.json").is_file()]
    pool = with_tree or cands
    if not pool:
        raise FileNotFoundError(f"{model_id}: no snapshot with config.json under {snaps}")
    return max(pool, key=lambda d: d.stat().st_mtime)


def check_snapshot(snap: Path | str) -> list[str]:
    """Problems that would stop an offline load ([] = complete). Checks config, tokenizer and every
    weight shard (through symlinks), and file sizes against trees/<rev>.json when it exists."""
    snap = Path(snap)
    problems: list[str] = []

    def need(name: str) -> None:
        f = snap / name
        if not f.exists():
            problems.append(f"missing {name}")

    need("config.json")
    need("tokenizer_config.json")
    if not (snap / "tokenizer.json").exists() and not ((snap / "vocab.json").exists() and (snap / "merges.txt").exists()):
        problems.append("missing tokenizer.json (or vocab.json + merges.txt)")
    shards: list[str] = []
    idx = snap / "model.safetensors.index.json"
    if idx.exists():
        try:
            shards = sorted(set(json.loads(idx.read_text())["weight_map"].values()))
        except (ValueError, KeyError, OSError) as e:
            problems.append(f"unreadable model.safetensors.index.json ({type(e).__name__})")
    elif (snap / "model.safetensors").exists():
        shards = ["model.safetensors"]
    else:
        problems.append("missing model weights (model.safetensors or an index)")
    for s in shards:
        need(s)
    tree = snap.parent.parent / "trees" / f"{snap.name}.json"
    if tree.is_file():
        try:
            listing = json.loads(tree.read_text()).get("files", {})
        except (ValueError, OSError):
            listing = {}
        wanted = {"config.json", "generation_config.json", "tokenizer.json", "tokenizer_config.json",
                  "vocab.json", "merges.txt", "model.safetensors.index.json", *shards}
        for name, meta in listing.items():
            if name not in wanted:
                continue
            f = snap / name
            if not f.exists():
                if f"missing {name}" not in problems:
                    problems.append(f"missing {name}")
            elif isinstance(meta, dict) and meta.get("size") is not None and f.stat().st_size != meta["size"]:
                problems.append(f"{name} is {f.stat().st_size} bytes, expected {meta['size']}")
    return problems


def weights_bytes(snap: Path | str) -> int:
    snap = Path(snap)
    return sum(f.stat().st_size for f in snap.glob("*.safetensors") if f.exists())


def pick_device(requested: str, need_bytes: int, torch_mod: Any) -> str:
    """'auto' -> the CUDA device with the most free memory (if it fits), else 'cpu' when
    PONDER_LLM_CPU=1, else raise RuntimeError. An explicit 'cuda:N' or 'cpu' is used as given."""
    req = (requested or "auto").strip().lower()
    if req != "auto":
        if req.startswith("cuda") and not torch_mod.cuda.is_available():
            raise RuntimeError(f"device {requested} asked for but CUDA is not available")
        return "cuda:0" if req == "cuda" else req
    best_free, best_i = -1, None
    if torch_mod.cuda.is_available():
        for i in range(torch_mod.cuda.device_count()):
            try:
                free, _total = torch_mod.cuda.mem_get_info(i)
            except Exception:
                continue
            if free > best_free:
                best_free, best_i = free, i
    if best_i is not None and best_free >= need_bytes:
        return f"cuda:{best_i}"
    if os.environ.get("PONDER_LLM_CPU") == "1":
        return "cpu"
    if best_i is None:
        raise RuntimeError("no CUDA device; set PONDER_LLM_CPU=1 to run the judge on the CPU")
    raise RuntimeError(f"no GPU with {need_bytes / 2**30:.1f} GB free (best cuda:{best_i} has "
                       f"{best_free / 2**30:.1f} GB); set PONDER_LLM_CPU=1 to use the CPU")


GenerateFn = Callable[[list, float], str]


class Judge:
    """Small local model judge. Thread-safe; one generation at a time; never raises from judge()."""

    def __init__(self, model_id: str | None = None, device: str | None = None, *,
                 prompt_path: Path | str | None = None, cache_size: int = CACHE_SIZE,
                 max_new_tokens: int = MAX_NEW_TOKENS, generate_fn: GenerateFn | None = None,
                 warmup: bool = True):
        env_model = os.environ.get("PONDER_LLM", "").strip()
        self.model_id = (model_id or env_model or DEFAULT_MODEL).strip()
        self.disabled = self.model_id.lower() in OFF_VALUES
        self.device_request = device or os.environ.get("PONDER_LLM_DEVICE", "auto")
        self.prompt_path = Path(prompt_path) if prompt_path else PROMPT_PATH
        self.cache_size = max(0, int(cache_size))
        self.max_new_tokens = max(8, min(int(max_new_tokens), MAX_NEW_TOKENS))
        self.warmup = warmup
        self._lock = threading.Lock()
        self._state = threading.Lock()
        self._cache: OrderedDict[str, tuple[str, str]] = OrderedDict()
        self._gen: GenerateFn | None = generate_fn
        self._loaded = generate_fn is not None and not self.disabled
        self._loading = False
        self._device: str | None = "fake" if generate_fn is not None else None
        self._error: str | None = None
        self._failed_at = float("-inf")
        self._permanent = False
        self._thread: threading.Thread | None = None
        self._model = self._tok = None
        self._prompt_cache: tuple[float, str, str] | None = None
        self.load_s: float | None = None
        self.snapshot: str | None = None
        self.vram_bytes: int | None = None

    def status(self) -> dict:
        with self._state:
            return {"model": "off" if self.disabled else self.model_id, "loaded": self._loaded,
                    "loading": self._loading, "device": self._device,
                    "error": "disabled (PONDER_LLM=off)" if self.disabled else self._error}

    def _may_retry(self) -> bool:
        """A failed load is retried after RETRY_AFTER_S unless it can never succeed (bad snapshot)."""
        return (self._error is not None and not self._permanent
                and time.monotonic() - self._failed_at >= RETRY_AFTER_S)

    def start_background_load(self) -> threading.Thread | None:
        """Load in a daemon thread. No-op when disabled, loaded or loading, or after a failure
        (a transient failure such as a full GPU is retried after RETRY_AFTER_S)."""
        with self._state:
            if self.disabled or self._loaded or self._loading:
                return None
            if self._error is not None and not self._may_retry():
                return None
            self._loading = True
            self._thread = threading.Thread(target=self._load_guarded, name="ponder-llm-load", daemon=True)
            self._thread.start()
            return self._thread

    def load(self) -> bool:
        """Blocking load. True when the model is ready."""
        if self.disabled:
            return False
        with self._state:
            if self._error is not None and not self._loading:
                self._failed_at = float("-inf")
                self._permanent = False
        self.start_background_load()
        th = self._thread
        if th is not None:
            th.join()
        return self._loaded

    def _load_guarded(self) -> None:
        t0 = time.perf_counter()
        try:
            gen, device = self._load_backend()
            with self._state:
                self._gen, self._device, self._loaded, self._error = gen, device, True, None
                self.load_s = time.perf_counter() - t0
        except BaseException as e:
            with self._state:
                self._error = _one_line(f"{type(e).__name__}: {e}")[:300]
                self._loaded = False
                self._model = self._tok = None
                self._failed_at = time.monotonic()
                self._permanent = isinstance(e, (FileNotFoundError, SnapshotError))
            del e
            gc.collect()
            torch = sys.modules.get("torch")
            if torch is not None:
                try:
                    torch.cuda.empty_cache()
                except Exception:
                    pass
        finally:
            with self._state:
                self._loading = False

    def _load_backend(self) -> tuple[GenerateFn, str]:
        os.environ["HF_HUB_OFFLINE"] = "1"
        os.environ["TRANSFORMERS_OFFLINE"] = "1"
        os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
        snap = resolve_snapshot(self.model_id)
        problems = check_snapshot(snap)
        if problems:
            raise SnapshotError(f"incomplete local snapshot {snap.name[:12]}: " + "; ".join(problems[:4]))
        self.snapshot = str(snap)
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        from transformers.utils import logging as hf_logging
        hf_logging.set_verbosity_error()
        device = pick_device(self.device_request, weights_bytes(snap) + GPU_HEADROOM_BYTES, torch)
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
        dtype = torch.bfloat16 if device.startswith("cuda") else torch.float32
        model = AutoModelForCausalLM.from_pretrained(str(snap), local_files_only=True, dtype=dtype)
        model.to(device)
        model.eval()
        gcfg = model.generation_config
        gcfg.do_sample = False
        gcfg.temperature = None
        gcfg.top_p = None
        gcfg.top_k = None
        if hasattr(gcfg, "min_p"):
            gcfg.min_p = None
        if gcfg.pad_token_id is None:
            gcfg.pad_token_id = tok.pad_token_id if tok.pad_token_id is not None else tok.eos_token_id
        thinking = "enable_thinking" in (tok.chat_template or "")
        self._model, self._tok = model, tok
        gen = _make_hf_generate(model, tok, device, self.max_new_tokens, thinking, torch)
        if device.startswith("cuda"):
            self.vram_bytes = int(torch.cuda.memory_allocated(torch.device(device)))
        if self.warmup:
            try:
                gen([{"role": "system", "content": "Reply with JSON."},
                     {"role": "user", "content": 'Say {"verdict": "insufficient", "reason": "warm up"}'}], 20.0)
            except Exception:
                pass
        return gen, device

    def unload(self) -> None:
        """Free the model (before another one is loaded)."""
        with self._lock:
            with self._state:
                model, self._model, self._tok = self._model, None, None
                self._gen = None
                self._loaded = False
                dev, self._device = self._device, None
        del model
        gc.collect()
        if dev and str(dev).startswith("cuda"):
            try:
                import torch
                torch.cuda.empty_cache()
            except Exception:
                pass

    def _prompt(self) -> tuple[str, str]:
        """Prompt text and version; re-read when the file changes, so prompt edits apply without a restart."""
        try:
            mtime = self.prompt_path.stat().st_mtime
        except OSError:
            mtime = -1.0
        pc = self._prompt_cache
        if pc is None or pc[0] != mtime:
            text, ver = load_prompt(self.prompt_path)
            self._prompt_cache = pc = (mtime, text, ver)
        return pc[1], pc[2]

    def cache_key(self, version: str, post: str, claim: str, lines: list[str]) -> str:
        blob = json.dumps([self.model_id, version, post, claim, lines], ensure_ascii=False)
        return hashlib.sha256(blob.encode("utf-8")).hexdigest()

    def _cache_get(self, key: str) -> tuple[str, str] | None:
        if not self.cache_size:
            return None
        with self._state:
            hit = self._cache.get(key)
            if hit is not None:
                self._cache.move_to_end(key)
            return hit

    def _cache_put(self, key: str, val: tuple[str, str]) -> None:
        if not self.cache_size:
            return
        with self._state:
            self._cache[key] = val
            self._cache.move_to_end(key)
            while len(self._cache) > self.cache_size:
                self._cache.popitem(last=False)

    def clear_cache(self) -> None:
        with self._state:
            self._cache.clear()

    def _out(self, t0: float, verdict: str | None = None, reason: str = "", error: str | None = None,
             cached: bool = False, raw: str | None = None, debug: bool = False) -> dict:
        d = {"verdict": verdict, "reason": reason, "ms": int(round((time.perf_counter() - t0) * 1000)),
             "model": "off" if self.disabled else self.model_id, "error": error, "cached": cached}
        if debug:
            d["raw"] = raw
        return d

    def judge(self, post_text: Any, claim: Any, lines: Any, timeout_s: float = DEFAULT_TIMEOUT_S, *,
              debug: bool = False) -> dict:
        """{verdict: supports|contradicts|unrelated|insufficient|None, reason (<= 25 words), ms, model,
        error|None, cached}. verdict None with error 'disabled', 'loading', 'not loaded: ...',
        'timeout', 'busy', 'unparseable' or 'generate failed: ...'. Never raises."""
        t0 = time.perf_counter()
        try:
            try:
                timeout_s = float(timeout_s)
                if timeout_s != timeout_s or timeout_s <= 0:
                    raise ValueError
            except (TypeError, ValueError):
                timeout_s = DEFAULT_TIMEOUT_S
            timeout_s = min(timeout_s, 600.0)
            if self.disabled:
                return self._out(t0, error="disabled", debug=debug)
            post, claim_s, lines_l = prepare_inputs(post_text, claim, lines)
            prompt, version = self._prompt()
            key = self.cache_key(version, post, claim_s, lines_l)
            hit = self._cache_get(key)
            if hit is not None:
                return self._out(t0, hit[0], hit[1], cached=True, debug=debug)
            with self._state:
                loaded, loading, err, gen = self._loaded, self._loading, self._error, self._gen
            if not loaded or gen is None:
                if not loading and self.start_background_load() is not None:
                    return self._out(t0, error="loading", debug=debug)
                if err and not loading:
                    return self._out(t0, error=f"not loaded: {err}"[:200], debug=debug)
                return self._out(t0, error="loading", debug=debug)
            messages = build_messages(prompt, post, claim_s, lines_l)
            return self._run(t0, t0 + timeout_s, gen, messages, key, debug)
        except Exception as e:
            return self._out(t0, error=f"internal: {type(e).__name__}", debug=debug)

    def _run(self, t0: float, deadline: float, gen: GenerateFn, messages: list, key: str, debug: bool) -> dict:
        box: dict[str, Any] = {}
        done = threading.Event()

        def work() -> None:
            try:
                left = deadline - time.perf_counter()
                if left <= 0:
                    box["error"] = "timeout"
                    return
                if not self._lock.acquire(timeout=left):
                    box["error"] = "busy"
                    return
                try:
                    left = deadline - time.perf_counter()
                    if left <= 0.05:
                        box["error"] = "timeout"
                        return
                    raw = gen(messages, left)
                    box["raw"] = raw
                    v, r, _e = parse_verdict(raw)
                    if v is not None:
                        self._cache_put(key, (v, r))
                finally:
                    self._lock.release()
            except BaseException as e:
                box["error"] = _one_line(f"generate failed: {type(e).__name__}: {e}")[:200]
            finally:
                done.set()

        threading.Thread(target=work, name="ponder-llm-judge", daemon=True).start()
        if not done.wait(max(0.0, deadline - time.perf_counter())):
            return self._out(t0, error="timeout", debug=debug)
        if "error" in box:
            return self._out(t0, error=box["error"], raw=box.get("raw"), debug=debug)
        raw = box.get("raw")
        v, r, e = parse_verdict(raw)
        if v is None and time.perf_counter() >= deadline - 0.05:
            e = "timeout"
        return self._out(t0, v, r, e, raw=raw, debug=debug)

    async def ajudge(self, post_text: Any, claim: Any, lines: Any, timeout_s: float = DEFAULT_TIMEOUT_S, *,
                     debug: bool = False) -> dict:
        """judge() in a worker thread, same timeout. Never raises."""
        t0 = time.perf_counter()
        try:
            try:
                limit = float(timeout_s) + 1.0
            except (TypeError, ValueError):
                limit = DEFAULT_TIMEOUT_S + 1.0
            return await asyncio.wait_for(
                asyncio.to_thread(self.judge, post_text, claim, lines, timeout_s, debug=debug), limit)
        except asyncio.TimeoutError:
            return self._out(t0, error="timeout", debug=debug)
        except Exception as e:
            return self._out(t0, error=f"internal: {type(e).__name__}", debug=debug)


def _make_hf_generate(model: Any, tok: Any, device: str, max_new_tokens: int, thinking: bool,
                      torch: Any) -> GenerateFn:
    from transformers import StoppingCriteria, StoppingCriteriaList

    class JsonDone(StoppingCriteria):
        """Stop as soon as the generated text holds a complete {...} object."""

        def __init__(self, n_prompt: int):
            self.n_prompt = n_prompt

        def __call__(self, input_ids, scores, **kwargs):
            text = tok.decode(input_ids[0, self.n_prompt:], skip_special_tokens=True)
            done = "}" in text and next(_json_objects(_strip_think(text)), None) is not None
            return torch.full((input_ids.shape[0],), done, dtype=torch.bool, device=input_ids.device)

    def generate(messages: list, seconds_left: float) -> str:
        kw = {"enable_thinking": False} if thinking else {}
        text = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True, **kw)
        enc = tok(text, return_tensors="pt").to(device)
        n = enc["input_ids"].shape[1]
        with torch.inference_mode():
            out = model.generate(**enc, max_new_tokens=max_new_tokens, do_sample=False,
                                 max_time=max(0.1, float(seconds_left) - 0.05),
                                 stopping_criteria=StoppingCriteriaList([JsonDone(n)]))
        return tok.decode(out[0, n:], skip_special_tokens=True)

    return generate
