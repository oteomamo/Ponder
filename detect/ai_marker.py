"""Step 1: AI marker. Metadata only, no pixels, no model.

Flags an image when any of these holds:
  * a C2PA manifest names an AI generator (claim generator), or one of its actions carries an
    AI digitalSourceType;
  * the IPTC DigitalSourceType is trainedAlgorithmicMedia or compositeWithTrainedAlgorithmicMedia;
  * the EXIF / XMP / PNG software field names a known generator.

NO_MARKER means "no marker found", never "the image is real": markers are easy to strip.

Posts carry ``image_meta = {c2pa_generator, iptc_source_type, software}``. For real files,
``read_image_meta(bytes or path)`` fills the same three fields with Pillow (EXIF, XMP, PNG text
chunks) and, when it is installed, c2pa-python (signed manifest). Without c2pa-python a byte scan
still finds the IPTC source type and generator names inside an embedded manifest.
"""
from __future__ import annotations

import io
import json
import re
from dataclasses import dataclass
from pathlib import Path

try:
    import c2pa as _c2pa
except Exception:                       # noqa: BLE001
    _c2pa = None

AI_MARKER_FOUND = "AI_MARKER_FOUND"
NO_MARKER = "NO_MARKER"

AI_SOURCE_TYPES = {"trainedalgorithmicmedia", "compositewithtrainedalgorithmicmedia"}

GENERATORS = [
    r"dall[\s·\-_]?e", r"openai", r"chatgpt", r"gpt-?4o", r"gpt-image", r"sora",
    r"midjourney", r"stable[\s\-_]?diffusion", r"stability ai", r"sdxl", r"dreamstudio",
    r"firefly", r"generative (?:fill|expand)", r"imagen", r"gemini", r"nano banana", r"veo",
    r"bing image creator", r"image creator", r"microsoft designer", r"copilot",
    r"leonardo(?:\.ai)?", r"ideogram", r"runway(?:ml)?", r"flux(?:\.1)?", r"black forest labs",
    r"meta ai", r"imagine with meta", r"grok", r"kling", r"pika", r"luma (?:ai|dream machine|labs)",
    r"dream machine", r"craiyon", r"nightcafe", r"novelai", r"comfyui", r"automatic1111",
    r"invokeai", r"fooocus", r"playground ai", r"canva (?:magic|ai)", r"magic media", r"recraft",
    r"krea", r"hailuo", r"seedream", r"qwen-image",
]
_GEN_RX = re.compile(r"(?<![a-z0-9])(?:" + "|".join(GENERATORS) + r")(?![a-z0-9])", re.I)
_GEN_BYTES_RX = re.compile(rb"(?i)(?<![a-z0-9])(?:" + "|".join(GENERATORS).encode() + rb")(?![a-z0-9])")

MAX_BYTES = 25 * 1024 * 1024


@dataclass
class MarkerResult:
    result: str
    marker: str | None = None
    detail: str | None = None

    @property
    def found(self) -> bool:
        return self.result == AI_MARKER_FOUND

    def as_dict(self) -> dict:
        return {"result": self.result, "marker": self.marker, "detail": self.detail}


def names_generator(value) -> str | None:
    """The generator name matched in a free-text field, or None."""
    if not value:
        return None
    m = _GEN_RX.search(str(value))
    return m.group(0) if m else None


def is_ai_source_type(value) -> bool:
    """IPTC DigitalSourceType, given as the bare code or the full cv.iptc.org URL."""
    if not value:
        return False
    code = str(value).strip().rstrip("/").rsplit("/", 1)[-1].lower()
    return code in AI_SOURCE_TYPES


def check(image_meta: dict | None) -> MarkerResult:
    """image_meta {c2pa_generator, iptc_source_type, software} -> AI_MARKER_FOUND / NO_MARKER."""
    if not isinstance(image_meta, dict):
        return MarkerResult(NO_MARKER)
    gen = image_meta.get("c2pa_generator")
    if names_generator(gen):
        return MarkerResult(AI_MARKER_FOUND, "c2pa", f"C2PA names {str(gen).strip()[:60]}")
    for key, marker, where in (("iptc_source_type", "iptc", "IPTC"), ("c2pa_source_type", "c2pa", "C2PA")):
        st = image_meta.get(key)
        if is_ai_source_type(st):
            code = str(st).rstrip("/").rsplit("/", 1)[-1]
            return MarkerResult(AI_MARKER_FOUND, marker, f"{where} {code}")
    sw = image_meta.get("software")
    if names_generator(sw):
        return MarkerResult(AI_MARKER_FOUND, "software", f"software: {str(sw).strip()[:60]}")
    return MarkerResult(NO_MARKER)


_XMP_SOURCE_RX = re.compile(r"DigitalSourceType(?:\s*=\s*[\"']|>\s*(?:<rdf:li[^>]*>)?\s*)([^\"'<\s]+)", re.I)
_XMP_TOOL_RX = re.compile(r"(?:CreatorTool|tiff:Software|xmp:Software|softwareAgent)(?:\s*=\s*[\"']|>\s*)([^\"'<]+)",
                          re.I)
_BYTES_SOURCE_RX = re.compile(rb"(?i)(compositeWithTrainedAlgorithmicMedia|trainedAlgorithmicMedia)")


def _mime(data: bytes) -> str | None:
    if data[:3] == b"\xff\xd8\xff":
        return "image/jpeg"
    if data[:8] == b"\x89PNG\r\n\x1a\n":
        return "image/png"
    if data[:4] == b"RIFF" and data[8:12] == b"WEBP":
        return "image/webp"
    if data[:4] in (b"II*\x00", b"MM\x00*"):
        return "image/tiff"
    if data[4:12] in (b"ftypheic", b"ftypheix", b"ftypmif1"):
        return "image/heic"
    if data[4:12] == b"ftypavif":
        return "image/avif"
    if data[:6] in (b"GIF87a", b"GIF89a"):
        return "image/gif"
    return None


def _from_c2pa(data: bytes, mime: str | None, out: dict) -> None:
    if _c2pa is None or mime is None:
        return
    try:
        with _c2pa.Reader(mime, io.BytesIO(data)) as reader:
            store = json.loads(reader.json())
    except Exception:                    # noqa: BLE001
        return
    manifest = (store.get("manifests") or {}).get(store.get("active_manifest") or "") or {}
    names = [str(g.get("name") or "") + (f" {g['version']}" if g.get("version") else "")
             for g in manifest.get("claim_generator_info") or [] if isinstance(g, dict)]
    if manifest.get("claim_generator"):
        names.append(str(manifest["claim_generator"]))
    gen = next((n for n in names if names_generator(n)), names[0] if names else None)
    if gen:
        out["c2pa_generator"] = gen.strip()
    for a in manifest.get("assertions") or []:
        if not str(a.get("label", "")).startswith("c2pa.actions"):
            continue
        for act in (a.get("data") or {}).get("actions") or []:
            st = act.get("digitalSourceType")
            if st and (is_ai_source_type(st) or "c2pa_source_type" not in out):
                out["c2pa_source_type"] = st
            agent = act.get("softwareAgent")
            agent = agent.get("name") if isinstance(agent, dict) else agent
            if agent and names_generator(agent) and not out.get("software"):
                out["software"] = str(agent)
    out["c2pa_reader"] = "c2pa-python"


def _from_pillow(data: bytes, out: dict) -> None:
    try:
        from PIL import Image
    except ImportError:
        return
    try:
        with Image.open(io.BytesIO(data)) as im:
            exif = im.getexif()
            sw = exif.get(0x0131) if exif else None
            if sw and not out.get("software"):
                out["software"] = str(sw).strip("\x00 ").strip()
            info = dict(im.info)
    except Exception:                    # noqa: BLE001
        return
    xmp = info.get("xmp") or info.get("XML:com.adobe.xmp")
    if isinstance(xmp, bytes):
        xmp = xmp.decode("utf-8", "replace")
    if isinstance(xmp, str) and xmp:
        m = _XMP_SOURCE_RX.search(xmp)
        if m and not out.get("iptc_source_type"):
            out["iptc_source_type"] = m.group(1)
        t = _XMP_TOOL_RX.search(xmp)
        if t and not out.get("software"):
            out["software"] = t.group(1).strip()
    if not out.get("software"):
        if isinstance(info.get("Software"), str):
            out["software"] = info["Software"]
        elif isinstance(info.get("parameters"), str) and "steps:" in info["parameters"].lower():
            out["software"] = "Stable Diffusion (parameters text chunk)"
        elif "workflow" in info and "prompt" in info:
            out["software"] = "ComfyUI (workflow text chunk)"


def _from_bytes(data: bytes, out: dict) -> None:
    """Fallback without c2pa-python: strings inside an embedded manifest or XMP packet."""
    if not out.get("iptc_source_type") and not out.get("c2pa_source_type"):
        m = _BYTES_SOURCE_RX.search(data)
        if m:
            out["iptc_source_type"] = m.group(1).decode()
    if b"c2pa" in data and not out.get("c2pa_generator"):
        m = _GEN_BYTES_RX.search(data)
        if m:
            out["c2pa_generator"] = m.group(0).decode("utf-8", "replace")


def read_image_meta(source: bytes | str | Path) -> dict:
    """Image bytes or a file path -> {c2pa_generator, iptc_source_type, software} (+ c2pa_source_type)."""
    data = Path(source).read_bytes()[:MAX_BYTES] if isinstance(source, (str, Path)) else bytes(source[:MAX_BYTES])
    out: dict = {}
    mime = _mime(data)
    _from_c2pa(data, mime, out)
    _from_pillow(data, out)
    if "c2pa_reader" not in out:
        _from_bytes(data, out)
    result = {"c2pa_generator": out.get("c2pa_generator"), "iptc_source_type": out.get("iptc_source_type"),
              "software": out.get("software")}
    if out.get("c2pa_source_type"):
        result["c2pa_source_type"] = out["c2pa_source_type"]
    result["mime"] = mime
    return result


def c2pa_available() -> bool:
    return _c2pa is not None
