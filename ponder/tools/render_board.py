"""render_board: write the verified picture as one self-contained HTML status board."""

from __future__ import annotations

import ast
import html
import json
import math
import os
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import Roles, ToolFail, device, geo, get_store, iso, ok, parse_time, paths, resolve, roles, safety, snippet, tool
from ..core.schema import VERDICTS

MAX_POINTS = 3000
MAX_SEGMENTS = 6000
MAX_CREWS = 300
MAX_SUBSTATIONS = 60
MAX_ROWS = 200
MAX_TILES = 12
TITLE_BYTES = 480_000
SMALL = 5
LABELLED = 5
CELL_KM = 1.0
NEAR_KM = 25.0
WIDTH = 960.0
MIN_SPAN = 0.005

SUPPORTED, UNVERIFIED, CONTRADICTED = 0, 1, 2
_VCODE = {v: i for i, v in enumerate(VERDICTS)}
_REFUTED = _VCODE["refuted"]
_CLASS = np.array([SUPPORTED, SUPPORTED, UNVERIFIED, CONTRADICTED, CONTRADICTED])
_CLASS_CSS = ("s", "u", "x")
_NOT_A_PROBLEM = {"restored", "etr", "price"}
_OUTAGE_WORDS = {"outage", "outages", "power_out", "no_power", "service_out", "out_of_service", "blackout"}


def _is_outage(value: str) -> bool:
    """A claim_type or hazard naming an outage: 'outage', 'Power Outage', 'partial-outage', 'no_power'."""
    key = re.sub(r"[\s\-]+", "_", value.strip().lower())
    return key in _OUTAGE_WORDS or bool(_OUTAGE_WORDS.intersection(key.split("_")))
_STATUS = ("Outage confirmed", "Problem confirmed", "Reports being checked", "No verified problem")
_GRID_WORDS = {"status": _STATUS, "on": "power may still be on", "customers": "Customers out"}
_SERVICE_WORDS = {
    "status": ("Service loss confirmed", "Problem confirmed", "Reports being checked", "No verified problem"),
    "on": "service may still be running", "customers": "Customers without service",
}
_GRID_KINDS = {"substation", "feeder", "lateral", "transformer", "meter", "breaker", "recloser", "pole", "circuit", "line", "fuse"}
_STATUS_CSS = ("a-c", "a-p", "a-k", "a-n")
_ENERGIZED, _OUT, _UNKNOWN = 0, 1, 2
_STATE = {
    "out": _OUT, "outage": _OUT, "off": _OUT, "de-energized": _OUT, "deenergized": _OUT,
    "energized": _ENERGIZED, "energised": _ENERGIZED, "on": _ENERGIZED, "in_service": _ENERGIZED,
    "ok": _ENERGIZED, "normal": _ENERGIZED, "restored": _ENERGIZED,
}
_LEVEL = {"substation": 0, "feeder": 1, "lateral": 2, "transformer": 3}
_NICE_KM = (0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10, 20, 50, 100, 200, 500, 1000)
_BIDI = (0x061C, 0x200E, 0x200F, *range(0x202A, 0x202F), *range(0x2066, 0x206A))
_CTRL = re.compile("[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x9f" + "".join(map(chr, _BIDI)) + "]")
_URL = re.compile(r"(?i)http(s?)://")
_DOT = " · "
_DASH = "–"

_TRIANGLE = "M0-8L7.5 5.5L-7.5 5.5z"
_CROSS = "M-4-4L4 4M-4 4L4-4"
_STATION = '<rect class="sqr" x="-5.5" y="-5.5" width="11" height="11"/><rect class="sq" x="-4" y="-4" width="8" height="8"/>'
_BANG = '<text class="e" x="8.5" y="-1">!</text>'
_SHAPES = {
    (SUPPORTED, False): '<circle class="d" r="4.5"/>',
    (UNVERIFIED, False): '<circle class="rg" r="4"/><circle class="d" r="4"/>',
    (CONTRADICTED, False): f'<path class="rg" d="{_CROSS}"/><path class="d" d="{_CROSS}"/>',
    (SUPPORTED, True): f'<path class="d" d="{_TRIANGLE}"/>{_BANG}',
    (UNVERIFIED, True): f'<path class="rg" d="{_TRIANGLE}"/><path class="d" d="{_TRIANGLE}"/>{_BANG}',
    (CONTRADICTED, True): (
        f'<path class="rg" d="{_TRIANGLE}"/><path class="d" d="{_TRIANGLE}"/>'
        f'<path class="d2" d="M-2.2-.4L2.2 4M-2.2 4L2.2-.4"/>{_BANG}'
    ),
}

_LIGHT = {
    "surface": "#fcfcfb", "page": "#f9f9f7", "ink": "#0b0b0b", "ink2": "#52514e", "muted": "#898781",
    "hair": "#e1e0d9", "blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a",
}
_DARK = {
    "surface": "#1a1a19", "page": "#0d0d0d", "ink": "#f0efec", "ink2": "#c3c2b7", "muted": "#898781",
    "hair": "#2c2c2a", "blue": "#3987e5", "orange": "#d95926", "aqua": "#199e70",
}


def _tokens(values: dict[str, str], scheme: str) -> str:
    return "".join(f"--{k}:{v};" for k, v in values.items()) + f"color-scheme:{scheme}"


_CSS = (
    f".tb{{{_tokens(_LIGHT, 'light')}}}\n"
    "@media (prefers-color-scheme: dark){\n"
    f':root:where(:not([data-theme="light"])) .tb{{{_tokens(_DARK, "dark")}}}\n'
    "}\n"
    f':root[data-theme="dark"] .tb{{{_tokens(_DARK, "dark")}}}\n'
    + """\
*{box-sizing:border-box}
html{-webkit-text-size-adjust:100%}
body.tb{margin:0;background:var(--page);color:var(--ink);font:14px/1.45 system-ui,-apple-system,'Segoe UI',sans-serif}
.tb .wrap{max-width:1120px;margin:0 auto;padding:24px 16px 40px}
.tb h1{font-size:24px;line-height:1.2;margin:0;font-weight:650;letter-spacing:-.01em;overflow-wrap:anywhere}
.tb h2{font-size:14px;line-height:1.3;margin:0;font-weight:650}
.tb .hd{display:flex;flex-wrap:wrap;gap:12px 24px;justify-content:space-between;align-items:flex-start;padding-bottom:16px;border-bottom:1px solid var(--hair)}
.tb .hd>div{min-width:0}
.tb .sub{margin:4px 0 0;color:var(--ink2);overflow-wrap:anywhere}
.tb .hd-m{display:flex;flex-wrap:wrap;gap:8px 12px;align-items:center;color:var(--ink2);font-size:13px}
.tb .badge{background:var(--ink);color:var(--surface);font-weight:650;font-size:12px;letter-spacing:.02em;padding:4px 10px;border-radius:4px}
.tb .tag{border:1px solid var(--hair);font-size:12px;padding:3px 9px;border-radius:4px}
.tb .tiles{display:grid;grid-template-columns:repeat(auto-fit,minmax(136px,1fr));gap:12px;margin:20px 0}
.tb .tile{background:var(--surface);border:1px solid var(--hair);border-radius:8px;padding:14px 16px;min-width:0}
.tb .tile .l{display:flex;align-items:center;gap:6px;color:var(--ink2);font-size:12px;min-width:0}
.tb .tile .l span{min-width:0;overflow-wrap:anywhere}
.tb .tile .v{font-size:28px;line-height:1.15;font-weight:650;margin-top:6px;font-variant-numeric:proportional-nums;overflow-wrap:anywhere}
.tb .tile .n{color:var(--ink2);font-size:12px;margin-top:2px;overflow-wrap:anywhere}
.tb .card{background:var(--surface);border:1px solid var(--hair);border-radius:8px;padding:16px;margin:0 0 16px;min-width:0}
.tb .cap{display:flex;flex-wrap:wrap;gap:8px 24px;justify-content:space-between;align-items:baseline;margin:0 0 12px}
.tb .legend{display:flex;flex-wrap:wrap;gap:6px 16px;list-style:none;margin:0;padding:0;color:var(--ink2);font-size:12px}
.tb .legend li{display:inline-flex;align-items:center;gap:6px}
.tb .key{flex:none;overflow:visible;vertical-align:-3px}
.tb .skip{position:absolute;left:-9999px;color:var(--ink)}
.tb .skip:focus{position:static;display:inline-block;margin:0 0 8px}
.tb svg.map{display:block;width:100%;height:auto}
.tb svg text{font-family:inherit}
.tb .ln{fill:none;stroke-linecap:round;stroke-linejoin:round;vector-effect:non-scaling-stroke}
.tb .ln-e{stroke:var(--muted);stroke-width:1}
.tb .ln-u{stroke:var(--muted);stroke-width:1.5;stroke-dasharray:5 4}
.tb .ln-o{stroke:var(--ink);stroke-width:3}
.tb .ln-s{stroke:var(--ink2);stroke-width:1.5}
.tb .k{transform-origin:0 0;transform:scale(var(--k,1))}
.tb .a .k{transform:scale(var(--ka,1))}
.tb .a .lab{transform-box:fill-box;transform-origin:50% 0;transform:scale(var(--kt,1))}
.tb .a .lab.up{transform-origin:50% 100%}
.tb svg.map .m{outline:none}
.tb .h{fill:transparent;stroke:none}
.tb svg.map .m:hover .h{stroke:var(--ink2);stroke-width:1}
.tb svg.map .m:focus-visible .h{stroke:var(--ink);stroke-width:1.5}
.tb .rg{fill:var(--surface);stroke:var(--surface);stroke-width:6;stroke-linejoin:round;stroke-linecap:round}
.tb .s .d{fill:var(--blue);stroke:var(--surface);stroke-width:4;paint-order:stroke;stroke-linejoin:round}
.tb .u .d{fill:none;stroke:var(--ink2);stroke-width:2;stroke-linejoin:round}
.tb .x .rg{stroke-width:6.5}
.tb .x .d{fill:none;stroke:var(--orange);stroke-width:2.5;stroke-linecap:round;stroke-linejoin:round}
.tb .x .d2{fill:none;stroke:var(--orange);stroke-width:1.75;stroke-linecap:round}
.tb .c .d{fill:var(--aqua);stroke:var(--surface);stroke-width:4;paint-order:stroke;stroke-linejoin:round}
.tb .sqr{fill:var(--surface);stroke:var(--surface);stroke-width:4;stroke-linejoin:round}
.tb .sq{fill:none;stroke:var(--ink2);stroke-width:3}
.tb .a-c .d{fill:var(--blue);stroke:var(--surface);stroke-width:4;paint-order:stroke}
.tb .a-p .d{fill:var(--blue);fill-opacity:.35;stroke:var(--blue);stroke-width:2}
.tb .a-k .d{fill:none;stroke:var(--ink2);stroke-width:2;stroke-dasharray:4 3}
.tb .a-n .d{fill:none;stroke:var(--muted);stroke-width:1}
.tb .e,.tb .lab,.tb .lab2{fill:var(--ink);stroke:var(--surface);stroke-width:3;paint-order:stroke;stroke-linejoin:round;pointer-events:none}
.tb .e{font-size:10px;font-weight:700}
.tb .lab{font-size:11px;font-weight:650}
.tb .lab2{font-size:10.5px;font-weight:500;fill:var(--ink2)}
.tb .tw{overflow-x:auto;-webkit-overflow-scrolling:touch}
.tb table{border-collapse:collapse;width:100%;font-size:13px;font-variant-numeric:tabular-nums}
.tb th{text-align:left;font-weight:600;font-size:12px;color:var(--ink2);padding:0 16px 8px 0;border-bottom:1px solid var(--hair);white-space:nowrap}
.tb td{padding:8px 16px 8px 0;border-bottom:1px solid var(--hair);vertical-align:top}
.tb tr:last-child td{border-bottom:0}
.tb th:last-child,.tb td:last-child{padding-right:0}
.tb .num{text-align:right;white-space:nowrap}
.tb .nw{white-space:nowrap}
.tb td.what{min-width:220px}
.tb td.ev{min-width:150px;color:var(--ink2)}
.tb .ls{display:inline-block;border:1px solid var(--ink2);border-radius:3px;font-size:11px;font-weight:650;line-height:1.3;padding:0 4px;margin-right:6px;white-space:nowrap}
.tb .empty{margin:0;color:var(--ink2)}
.tb details>summary{cursor:pointer;font-weight:650}
.tb details[open]>summary{margin-bottom:12px}
.tb .ft{margin:0;color:var(--ink2);font-size:12px}
.tb .tip{position:fixed;z-index:9;left:0;top:0;max-width:min(280px,calc(100vw - 16px));background:var(--ink);color:var(--surface);border-radius:6px;padding:8px 10px;font-size:12px;line-height:1.35;pointer-events:none;overflow-wrap:anywhere}
.tb .tip[hidden]{display:none}
.tb .tip b{font-weight:650;margin-right:8px}
.tb .tip span{opacity:.8}
.tb .tip div{margin-top:2px}
"""
)

_JS = r"""(function(){
var d=document,tip=d.getElementById('tip'),svg=d.querySelector('svg.map');
if(!tip||!svg)return;
function fit(){
var w=svg.getBoundingClientRect().width,v=svg.viewBox.baseVal.width;if(!(w>0))return;
var k=Math.max(1,Math.min(3.2,v/w)),ka=Math.min(k,1.5);
svg.style.setProperty('--k',k.toFixed(2));svg.style.setProperty('--ka',ka.toFixed(2));svg.style.setProperty('--kt',(Math.min(k,2.2)/ka).toFixed(2));
var all=function(q){return [].slice.call(svg.querySelectorAll(q)).reverse();};
var ls=all('text.lab').concat(all('text.lab2')),kept=[],s=svg.getBoundingClientRect(),a,b,j,hit;
for(var n=0;n<ls.length;n++){ls[n].style.visibility='';a=ls[n].getBoundingClientRect();
hit=a.left<s.left||a.right>s.right||a.top<s.top||a.bottom>s.bottom;
for(j=0;j<kept.length&&!hit;j++){b=kept[j];hit=a.left<b.right&&b.left<a.right&&a.top<b.bottom&&b.top<a.bottom;}
if(hit)ls[n].style.visibility='hidden';else kept.push(a);}
}
var ms=svg.querySelectorAll('.m'),i,t;
for(i=0;i<ms.length;i++){t=ms[i].querySelector('title');if(t){ms[i].setAttribute('aria-label',t.textContent);ms[i].removeChild(t);}}
var cur=null;
function mark(e){var n=e.target;return n&&n.closest?n.closest('svg.map .m'):null;}
function add(tag,text){var n=d.createElement(tag);n.textContent=text;tip.appendChild(n);}
function show(m){
if(m===cur&&!tip.hidden)return;cur=m;
var p=(m.getAttribute('aria-label')||'').split(' · ');
while(tip.firstChild)tip.removeChild(tip.firstChild);
add('b',p.length>1?p[1]:p[0]);
if(p.length>1)add('span',p[0]);
if(p.length>2)add('div',p.slice(2).join(' · '));
tip.hidden=false;
var r=m.getBoundingClientRect(),w=tip.offsetWidth,h=tip.offsetHeight,W=d.documentElement.clientWidth;
var x=Math.max(8,Math.min(W-w-8,r.left+r.width/2-w/2)),y=r.top-h-6;if(y<8)y=r.bottom+6;
tip.style.left=x+'px';tip.style.top=y+'px';
}
function hide(){tip.hidden=true;}
d.addEventListener('pointerover',function(e){var m=mark(e);if(m)show(m);else hide();});
d.addEventListener('focusin',function(e){var m=mark(e);if(m)show(m);});
d.addEventListener('focusout',hide);
d.addEventListener('keydown',function(e){if(e.key==='Escape')hide();});
window.addEventListener('scroll',hide,{passive:true});
window.addEventListener('resize',fit);
fit();
})();"""


def _esc(value: Any) -> str:
    """Untrusted text made safe for HTML text and attribute values.

    A web address inside report text is written defanged (hxxps://...), the way incident reports quote a
    suspect link: it stays readable, nothing can turn it into a live link, and the file holds no URL at all.
    """
    return html.escape(_URL.sub(r"hxxp\1://", _CTRL.sub("", str(value))), quote=True)


def _clip(value: Any, width: int) -> str:
    return snippet(_CTRL.sub(" ", str(value)), width)


def _f(value: float) -> str:
    """A coordinate with one decimal, as short as it can be written."""
    text = f"{value:.1f}"
    if text.endswith(".0"):
        text = text[:-2]
    return "0" if text == "-0" else text


def _n(value: Any) -> str:
    return f"{int(round(float(value))):,}"


def _compact(value: Any) -> str:
    """A tile value: 1,284 / 12.9K / 4.2M; text is passed through."""
    if value is None:
        return _DASH
    if isinstance(value, (bool, np.bool_)):
        return "yes" if value else "no"
    if isinstance(value, (int, float, np.integer, np.floating)):
        f = float(value)
        if not math.isfinite(f):
            return _DASH
        a = abs(f)
        for limit, unit in ((1e9, "B"), (1e6, "M"), (1e4, "K")):
            if a >= limit:
                scaled = f / (limit if unit != "K" else 1e3)
                return f"{scaled:.1f}".removesuffix(".0") + unit
        if f == int(f):
            return f"{int(f):,}"
        return f"{f:,.1f}" if a >= 100 else f"{f:.3g}"
    return str(value)


def _plural(count: int, word: str) -> str:
    return f"{count:,} {word}" if count == 1 else f"{count:,} {word}s"


def _masked(value: Any) -> str:
    """A count for the public view: exact from SMALL up, '<5' below it, 0 as 0."""
    count = int(round(float(value)))
    return "0" if count <= 0 else f"<{SMALL}" if count < SMALL else f"{count:,}"


def _public_number(value: Any, rounded: bool = False) -> str:
    """A grand total for the public view: compact (12.9K) when large, masked like any public count when small.

    `rounded` is set when some area's share of this total is masked: the total is then given to the nearest
    SMALL ('~60'), so the masked share cannot be found by subtracting the other areas.
    """
    if float(value) < SMALL - 0.5:
        return _masked(value)
    return "~" + _compact(SMALL * int(round(float(value) / SMALL))) if rounded else _compact(value)


def _masked_plural(value: Any, word: str) -> str:
    count = int(round(float(value)))
    return f"fewer than {SMALL} {word}s" if 0 < count < SMALL else _plural(max(count, 0), word)


def _text_w(text: str, size: float) -> float:
    """Rough rendered width of a label: full-width and M-like glyphs are wider than the 0.64 em average."""
    units = sum(1.0 if unicodedata.east_asian_width(c) in "WF" else 0.95 if c in "MW@%" else 0.85 if c in "mw" else 0.64 for c in text)
    return units * size + 2


def _cols(df: pd.DataFrame) -> list[str]:
    return [str(c) for c in df.columns][:20]


def _col(df: pd.DataFrame, *names: str) -> str | None:
    lower = {str(c).lower(): str(c) for c in df.columns}
    return next((lower[n] for n in names if n in lower), None)


def _strs(df: pd.DataFrame, col: str | None) -> list[str]:
    """A column as stripped strings ('' for missing; whole floats without the trailing .0)."""
    if col is None:
        return [""] * len(df)
    out = []
    for v in df[col].tolist():
        if v is None or v is pd.NA or v is pd.NaT:
            out.append("")
        elif isinstance(v, float):
            out.append("" if v != v else str(int(v)) if v.is_integer() else str(v))
        else:
            out.append(str(v).strip())
    return out


def _roles(df: pd.DataFrame) -> Roles:
    """core.roles(), tolerant of a column of lists or dicts (it cannot be hashed, so it cannot be tested as an id)."""
    try:
        return roles(df)
    except TypeError:
        return Roles()


def _number(value: Any) -> float:
    try:
        return float(value)
    except (TypeError, ValueError, OverflowError):
        return math.nan


def _floats(df: pd.DataFrame, col: str | None) -> np.ndarray:
    """A column as float64; anything that is not a number (text, a list, missing) becomes NaN."""
    if col is None:
        return np.full(len(df), np.nan)
    try:
        return pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=np.float64, na_value=np.nan)
    except (TypeError, ValueError):
        return np.array([_number(v) for v in df[col].tolist()], dtype=np.float64)


def _life(df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """(life safety, unknown) per row, read with the one shared rule (core.safety): flag columns, then a
    hazard naming a life-safety hazard. Unknown is never drawn as safe: it is listed ahead of known-safe items.
    A table with none of the flag or hazard columns says nothing, so every row of it is unknown."""
    try:
        ls = safety.life_safety(df, use_tier=False)
    except (TypeError, ValueError):
        return np.zeros(len(df), dtype=bool), np.ones(len(df), dtype=bool)
    return np.asarray(ls.life, dtype=bool), np.asarray(ls.unknown, dtype=bool)


def _first(value: Any) -> str:
    """The first non-empty string of a list, a JSON or Python list written as text, or a plain string."""
    if isinstance(value, np.ndarray):
        value = value.tolist()
    if isinstance(value, (list, tuple)):
        return next((s for s in (_first(v) for v in value) if s), "")
    if value is None or value is pd.NA or (isinstance(value, float) and value != value):
        return ""
    text = str(value).strip()
    if text[:1] == "[" and text[-1:] == "]" and len(text) < 4000:
        for parse in (json.loads, ast.literal_eval):
            try:
                parsed = parse(text)
            except Exception:
                continue
            if isinstance(parsed, (list, tuple)):
                return _first(list(parsed))
    return text


def _latlon(df: pd.DataFrame, what: str, hint: str = "", need: bool = True) -> tuple[np.ndarray, np.ndarray] | None:
    found = _roles(df)
    lat, lon = found.lat or _col(df, "lat", "latitude"), found.lon or _col(df, "lon", "lng", "longitude")
    if lat and lon:
        return _floats(df, lat), _floats(df, lon)
    if not need:
        return None
    raise ToolFail(
        f"{what} has no lat and lon columns",
        hint=f"Add lat and lon in degrees{hint}. Columns: {_cols(df)}",
    )


def _usable(lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
    """Rows with real coordinates; (0, 0) is a placeholder for 'missing', never a service area."""
    return geo.valid(lat, lon) & ~((lat == 0) & (lon == 0))


def _slug(title: str) -> str:
    ascii_text = unicodedata.normalize("NFKD", title).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "-", ascii_text.lower()).strip("-")[:60].strip("-") or "board"


def _target(out_path: str | None, title: str, view: str, inputs: tuple[Any, ...] = ()) -> Path:
    """Where the board goes. A bare or relative name lands under <workspace>/boards and may not climb out of
    it (core.paths.output_path, the same rule as query_data's export_to); an absolute path is allowed; a
    directory (existing, or written with a trailing '/') gets the default file name."""
    name = f"{_slug(title)}-{view}.html"
    text = "" if out_path is None else str(out_path).strip()
    store = get_store()
    if text:
        unusable = ToolFail(
            f"out_path is not a usable path: {out_path!r}"[:200],
            hint="Pass a plain file name such as 'board.html' (written under the workspace boards folder) or an absolute path such as '/tmp/board.html'.",
        )
        try:
            given = Path(text).expanduser()
            if given.is_absolute():
                where = given
            else:
                home = store.workspace_dir()
                where = (home / "boards" / given) if home is not None else None
            folder = text.endswith(("/", os.sep)) or (where is not None and where.is_dir())
            value = str(given / name) if folder else str(given)
            if not folder and given.suffix.lower() not in (".html", ".htm"):
                raise ToolFail(
                    f"out_path must end in .html: {out_path}"[:200],
                    hint="Pass a file such as 'board.html' or '/tmp/board.html', or an existing directory to use the default file name.",
                )
            return paths.output_path(value, folder="boards", what="out_path", example="board.html", inputs=inputs)
        except (ValueError, RuntimeError) as exc:
            raise unusable from exc
    if not store.persist or store.root is None:
        raise ToolFail(
            "the workspace is memory-only, so there is no default place to write the board",
            hint="Pass out_path, e.g. out_path='/tmp/board.html'.",
        )
    return (store.root / "boards" / name).resolve()


def _write(path: Path, data: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp.write_bytes(data)
        os.replace(tmp, path)
    except (OSError, ValueError) as exc:
        try:
            tmp.unlink(missing_ok=True)
        except (OSError, ValueError):
            pass
        reason = getattr(exc, "strerror", None) or exc
        raise ToolFail(f"cannot write {path}: {reason}", hint="Pass an out_path in a writable directory.") from exc


def _order(*keys: np.ndarray) -> np.ndarray:
    """Row order by `keys` ascending: first key most significant, NaN last, ties keep the input order."""
    n = len(keys[0])
    if n == 0:
        return np.empty(0, dtype=np.int64)
    order = torch.arange(n, device=device.get())
    for key in reversed(keys):
        k = device.tensor(key)
        k = torch.where(torch.isnan(k), torch.full_like(k, float("inf")), k)
        order = order[torch.argsort(k[order], stable=True)]
    return device.numpy(order)


def _bincount(codes: np.ndarray, size: int) -> np.ndarray:
    if len(codes) == 0:
        return np.zeros(size, dtype=np.int64)
    return device.numpy(torch.bincount(device.tensor(codes, dtype=None), minlength=size))


def _fixed(values: np.ndarray, scale: float) -> torch.Tensor:
    """Values as int64 fixed point on the compute device. Integer sums are exact, so a total never depends on the
    order a GPU happens to add in: the same input gives the same bytes on every run and on CPU and CUDA alike."""
    return torch.round(device.tensor(values) * scale).to(torch.int64)


def _sum(values: np.ndarray, scale: float = 1e3) -> float:
    return float(_fixed(values, scale).sum()) / scale if len(values) else 0.0


def _counts(values: np.ndarray) -> np.ndarray:
    """Non-negative finite numbers (customers): missing, negative and infinite become 0; capped so sums stay exact."""
    return np.clip(np.nan_to_num(values, nan=0.0, posinf=0.0, neginf=0.0), 0.0, 1e9)


class _Frame:
    """Equirectangular fit of a lat/lon bounding box into the viewBox, x scaled by cos(mid latitude)."""

    def __init__(self, lat: np.ndarray, lon: np.ndarray, pad_x: float, pad_y: float) -> None:
        la, lo = device.tensor(lat), device.tensor(lon)
        lat0, lat1, lon0, lon1 = la.min(), la.max(), lo.min(), lo.max()
        self.clat, self.clon = (lat0 + lat1) / 2, (lon0 + lon1) / 2
        self.kx = torch.cos(torch.deg2rad(self.clat)).clamp_min(0.05)
        dx = ((lon1 - lon0) * self.kx).clamp_min(MIN_SPAN)
        dy = (lat1 - lat0).clamp_min(MIN_SPAN)
        plot_w = WIDTH - 2 * pad_x
        plot_h = (plot_w * dy / dx).clamp(280.0, 620.0)
        self.scale = torch.minimum(plot_w / dx, plot_h / dy)
        self.height = float(torch.round(plot_h + 2 * pad_y))
        self.km_per_unit = (geo.EARTH_KM * math.pi / 180.0) / float(self.scale)

    def xy(self, lat: np.ndarray, lon: np.ndarray) -> np.ndarray:
        """[n, 2] viewBox coordinates rounded to one decimal."""
        if len(lat) == 0:
            return np.empty((0, 2))
        la, lo = device.tensor(lat), device.tensor(lon)
        x = WIDTH / 2 + (lo - self.clon) * self.kx * self.scale
        y = self.height / 2 - (la - self.clat) * self.scale
        return device.numpy(torch.round(torch.stack([x, y], dim=1) * 10) / 10)


def _fan_out(xy: np.ndarray, height: float) -> tuple[np.ndarray, int]:
    """Spread markers that fall on exactly the same spot, and say how many were moved.

    Reports placed at their asset, or geocoded to one address, share a position to the last digit: drawn as
    they are, only the top marker could be seen or hovered. The first (highest-priority) marker of a group keeps
    the true position; the others sit around it on a tight sunflower spiral, so the cluster shows its size.
    """
    n = len(xy)
    if n < 2:
        return xy, 0
    t = device.tensor(xy)
    key = torch.round(t[:, 0] * 10).to(torch.int64) * 1_000_000 + torch.round(t[:, 1] * 10).to(torch.int64)
    order = torch.argsort(key, stable=True)
    same = torch.zeros(n, dtype=torch.bool, device=t.device)
    same[1:] = key[order][1:] == key[order][:-1]
    index = torch.arange(n, device=t.device)
    first = torch.cummax(torch.where(same, torch.zeros_like(index), index), dim=0).values
    rank = torch.empty(n, dtype=torch.int64, device=t.device)
    rank[order] = index - first
    moved = int((rank > 0).sum())
    if not moved:
        return xy, 0
    turn = rank.to(device.F64) * 2.399963229728653
    reach = 6.5 * torch.sqrt(rank.clamp_max(150).to(device.F64))
    out = t + torch.stack([reach * torch.cos(turn), reach * torch.sin(turn)], dim=1)
    out[:, 0] = out[:, 0].clamp(8.0, WIDTH - 8.0)
    out[:, 1] = out[:, 1].clamp(8.0, height - 8.0)
    return device.numpy(torch.round(out * 10) / 10), moved


def _counted_customers(per_asset: np.ndarray, parent: np.ndarray) -> np.ndarray:
    """Customers out per asset with roll-ups removed: a row counts only when no descendant also reports customers.

    Handles both conventions without double counting: numbers only on the leaves, or summed up the tree.
    """
    c = device.tensor(per_asset)
    par = device.tensor(parent, dtype=None)
    has_descendant = torch.zeros(len(per_asset), dtype=torch.bool, device=c.device)
    front = torch.nonzero(c > 0).flatten()
    for _ in range(64):
        up = par[front]
        up = torch.unique(up[up >= 0])
        up = up[~has_descendant[up]]
        if up.numel() == 0:
            break
        has_descendant[up] = True
        front = up
    return device.numpy(torch.where(has_descendant, torch.zeros_like(c), c))


def _group_sum(codes: np.ndarray, values: np.ndarray, size: int, scale: float = 1.0) -> np.ndarray:
    """Sum the rows of `values` ([n] or [n, k]) into `size` groups with a scatter-add, in fixed point (see `_fixed`)."""
    v = _fixed(values, scale)
    out = torch.zeros((size, *v.shape[1:]), dtype=torch.int64, device=v.device)
    if len(codes):
        out.index_add_(0, device.tensor(codes, dtype=None), v)
    return device.numpy(out.to(device.F64) / scale)


def _read_assets(df: pd.DataFrame) -> dict[str, Any]:
    id_col = _col(df, "asset_id") or _roles(df).id
    if not id_col:
        raise ToolFail("assets has no asset_id column", hint=f"Columns: {_cols(df)}")
    lat, lon = _latlon(df, "assets")
    ids = _strs(df, id_col)
    n = len(ids)
    pos: dict[str, int] = {}
    for i, asset in enumerate(ids):
        if asset:
            pos.setdefault(asset, i)
    parent = np.array([pos.get(p, -1) if p else -1 for p in _strs(df, _col(df, "parent_id"))], dtype=np.int64)
    parent[parent == np.arange(n)] = -1
    kind = [k.lower() for k in _strs(df, _col(df, "kind"))]
    feeder_col = _col(df, "feeder_id")
    feeder = None
    if feeder_col:
        feeder = [f or (ids[i] if kind[i] == "feeder" else "") for i, f in enumerate(_strs(df, feeder_col))]
    return {
        "n": n, "id": ids, "pos": pos, "parent": parent, "kind": kind, "feeder": feeder,
        "customers": _counts(_floats(df, _col(df, "customers"))),
        "lat": lat, "lon": lon, "ok": _usable(lat, lon),
        "state": np.zeros(n, dtype=np.int64), "cust_out": np.zeros(n),
    }


def _read_outage(df: pd.DataFrame, assets: dict[str, Any] | None) -> dict[str, Any]:
    id_col = _col(df, "asset_id") or _roles(df).entity
    state_col, co_col = _col(df, "state", "status"), _col(df, "customers_out")
    if not id_col or not (state_col or co_col):
        raise ToolFail(
            "outage needs asset_id plus state or customers_out",
            hint=f"Expected columns: asset_id, state (out|energized|unknown), customers_out. Columns: {_cols(df)}",
        )
    ids = _strs(df, id_col)
    co = _counts(_floats(df, co_col)) if co_col else None
    if state_col:
        state = np.array([_STATE.get(s.lower(), _UNKNOWN) for s in _strs(df, state_col)], dtype=np.int64)
    else:
        state = np.where(co > 0, _OUT, _ENERGIZED).astype(np.int64)
    if assets is None:
        total = _sum(co) if co is not None else None
        return {"customers": total, "n_out": int((state == _OUT).sum()), "n_unknown": int((state == _UNKNOWN).sum())}
    idx = np.array([assets["pos"].get(s, -1) for s in ids], dtype=np.int64)
    hit = idx >= 0
    assets["state"][idx[hit]] = state[hit]
    if co is not None:
        per_asset = _group_sum(idx[hit], co[hit], assets["n"], scale=1e3)
        stray = _sum(co[~hit])
    else:
        per_asset = np.where(assets["state"] == _OUT, assets["customers"], 0.0)
        stray = 0.0
    assets["cust_out"] = _counted_customers(per_asset, assets["parent"])
    return {
        "customers": _sum(assets["cust_out"]) + stray,
        "n_out": int((assets["state"] == _OUT).sum()),
        "n_unknown": int((assets["state"] == _UNKNOWN).sum()),
    }


_ITEM_NUMERIC = {
    "lat": np.float64, "lon": np.float64, "code": np.int64, "p": np.float64, "ls": bool,
    "nsrc": np.float64, "rank": np.float64, "tier": np.float64, "lsu": bool,
}
_ITEM_TEXT = ("id", "text", "driver", "next", "tid", "asset", "ctype", "hazard", "action")


def _add_claims(cols: dict[str, list], df: pd.DataFrame, has_assets: bool) -> pd.Timestamp | None:
    n, found = len(df), _roles(df)
    asset_col = _col(df, "asset_id")
    pos = _latlon(
        df, "claims", " (or pass assets, so claims with an asset_id sit at their asset)", need=not (asset_col and has_assets)
    )
    lat, lon = pos if pos else (np.full(n, np.nan), np.full(n, np.nan))
    ids = _strs(df, _col(df, "claim_id") or found.id or _col(df, "id"))
    verdict_col = _col(df, "verdict")
    driver_col = _col(df, "drivers", "driver")
    cols["id"] += [v or f"r{i + 1}" for i, v in enumerate(ids)]
    cols["text"] += _strs(df, _col(df, "text") or found.text)
    cols["lat"] += lat.tolist()
    cols["lon"] += lon.tolist()
    cols["code"] += [_VCODE.get(v.lower(), _VCODE["unverified"]) for v in _strs(df, verdict_col)] if verdict_col else [_VCODE["unverified"]] * n
    cols["p"] += _floats(df, _col(df, "p")).tolist()
    life, unknown = _life(df)
    cols["ls"] += life.tolist()
    cols["lsu"] += unknown.tolist()
    cols["driver"] += [_first(v) for v in df[driver_col].tolist()] if driver_col else [""] * n
    cols["next"] += _strs(df, _col(df, "next_check"))
    cols["nsrc"] += _floats(df, _col(df, "n_sources", "n_independent")).tolist()
    cols["rank"] += [math.nan] * n
    cols["tier"] += [math.nan] * n
    cols["tid"] += [""] * n
    cols["asset"] += _strs(df, asset_col)
    cols["ctype"] += [c.lower() for c in _strs(df, _col(df, "claim_type"))]
    cols["hazard"] += [h.lower() for h in _strs(df, _col(df, "hazard"))]
    cols["action"] += [c.lower() for c in _strs(df, _col(df, "action"))]
    time_col = _col(df, "received_time") or found.time
    if time_col and pd.api.types.is_datetime64_any_dtype(df[time_col]) and df[time_col].notna().any():
        return pd.Timestamp(df[time_col].max())
    return None


def _add_tasks(cols: dict[str, list], df: pd.DataFrame, has_assets: bool) -> None:
    """Tasks decorate the claim they came from (same id, or a claim_id column); the rest become items of their own."""
    n, found = len(df), _roles(df)
    tids = [v or f"t{i + 1}" for i, v in enumerate(_strs(df, _col(df, "task_id") or found.id))]
    link = _strs(df, _col(df, "claim_id"))
    asset_col = _col(df, "asset_id")
    assets_of, hazard = _strs(df, asset_col), _strs(df, _col(df, "hazard"))
    text = _strs(df, _col(df, "text", "description"))
    tier, score = _floats(df, _col(df, "tier")), _floats(df, _col(df, "score"))
    rank = _floats(df, _col(df, "rank"))
    if not np.isfinite(rank).any():
        rank = np.empty(n)
        rank[_order(tier, -score)] = np.arange(1, n + 1)
    why_col = _col(df, "why", "drivers")
    why = [_first(v) for v in df[why_col].tolist()] if why_col else [""] * n
    verdict_col = _col(df, "verdict")
    codes = [_VCODE.get(v.lower(), _VCODE["unverified"]) for v in _strs(df, verdict_col)] if verdict_col else [_VCODE["unverified"]] * n
    ls, lsu = _life(df)
    ls = ls | (tier == 0)
    lsu = lsu & ~ls
    pos = _latlon(df, "tasks", need=False)
    index: dict[str, int] = {}
    for i, v in enumerate(cols["id"]):
        index.setdefault(v, i)
    loose = []
    for j in range(n):
        i = index.get(link[j] or tids[j])
        if i is None:
            loose.append(j)
            continue
        current = cols["rank"][i]
        if not cols["tid"][i] or rank[j] < current or (current != current and rank[j] == rank[j]):
            cols["rank"][i], cols["tier"][i], cols["tid"][i] = float(rank[j]), float(tier[j]), tids[j]
        cols["ls"][i] = bool(cols["ls"][i] or ls[j])
        cols["lsu"][i] = bool(not cols["ls"][i] and (cols["lsu"][i] or lsu[j]))
        cols["driver"][i] = cols["driver"][i] or why[j]
        cols["text"][i] = cols["text"][i] or text[j] or hazard[j].replace("_", " ")
        cols["asset"][i] = cols["asset"][i] or assets_of[j]
        cols["hazard"][i] = cols["hazard"][i] or hazard[j].lower()
    if loose and pos is None and not (asset_col and has_assets):
        _latlon(df, "tasks", " (or pass assets, so tasks with an asset_id sit at their asset)")
    lat, lon = pos if pos else (np.full(n, np.nan), np.full(n, np.nan))
    for j in loose:
        what = text[j] or " at ".join(s for s in (hazard[j].replace("_", " "), assets_of[j]) if s)
        row = {
            "id": tids[j], "text": what, "lat": float(lat[j]), "lon": float(lon[j]), "code": codes[j], "p": math.nan,
            "ls": bool(ls[j]), "lsu": bool(lsu[j]), "driver": why[j], "next": "", "nsrc": math.nan, "rank": float(rank[j]),
            "tier": float(tier[j]), "tid": tids[j], "asset": assets_of[j], "ctype": "", "hazard": hazard[j].lower(), "action": "",
        }
        for key, value in row.items():
            cols[key].append(value)


def _read_items(claims: Any, tasks: Any, assets: dict[str, Any] | None) -> tuple[dict[str, Any], pd.Timestamp | None]:
    cols: dict[str, list] = {k: [] for k in (*_ITEM_NUMERIC, *_ITEM_TEXT)}
    latest = None
    lexicon = None
    if claims is not None:
        frame = resolve(claims, what="claims")
        lexicon = frame.attrs.get("lexicon")
        latest = _add_claims(cols, frame, assets is not None)
    if tasks is not None:
        frame = resolve(tasks, what="tasks")
        lexicon = lexicon or frame.attrs.get("lexicon")
        _add_tasks(cols, frame, assets is not None)
    it: dict[str, Any] = {k: np.asarray(v, dtype=_ITEM_NUMERIC[k]) if k in _ITEM_NUMERIC else v for k, v in cols.items()}
    if assets is not None:
        for i in np.flatnonzero(~_usable(it["lat"], it["lon"])):
            j = assets["pos"].get(it["asset"][i]) if it["asset"][i] else None
            if j is not None and assets["ok"][j]:
                it["lat"][i], it["lon"][i] = assets["lat"][j], assets["lon"][j]
    it["n"] = len(it["id"])
    it["lexicon"] = lexicon
    return it, latest


_WITH = "assigned_with"


def _plan_key(eta: float, crew: str) -> tuple[bool, float]:
    """Which of several plan rows of one task is shown: an assigned row first, then the earliest ETA."""
    return (not (crew or math.isfinite(eta)), eta if math.isfinite(eta) else math.inf)


def _read_plan(df: pd.DataFrame) -> dict[str, tuple[float, str, str, str]]:
    """task -> (eta_min, crew, lead task, status). A row with status ASSIGNED_WITH is shown under its lead task:
    the lead's ETA and crew, and 'with <lead>'. task_id / crew_id (allocate's plan) or task / crew. The status
    says why a task has no crew (NO_CAPACITY, WIND_LIMIT, ...)."""
    task_col = _col(df, "task_id", "task")
    if not task_col:
        raise ToolFail("plan has no task_id column", hint=f"Expected columns: task_id, crew_id, order, eta_min (allocate's plan). Columns: {_cols(df)}")
    out: dict[str, tuple[float, str, str, str]] = {}
    tasks, crews = _strs(df, task_col), _strs(df, _col(df, "crew_id", "crew"))
    raw_status, lead = _strs(df, _col(df, "status")), _strs(df, _col(df, "covered_by"))
    status = [s.lower() for s in raw_status]
    etas = _floats(df, _col(df, "eta_min", "eta")).tolist()
    members = []
    for j, task in enumerate(tasks):
        if not task:
            continue
        if status[j] == _WITH and lead[j] and lead[j] != task:
            members.append(j)
            continue
        eta, known = etas[j], out.get(task)
        if known is None or _plan_key(eta, crews[j]) < _plan_key(known[0], known[1]):
            out[task] = (eta, crews[j], "", raw_status[j])
    for j in members:
        eta, crew, _, _ = out.get(lead[j], (etas[j], crews[j], "", ""))
        out.setdefault(tasks[j], (eta, crew or crews[j], lead[j], raw_status[j]))
    return out


def _plan_cell(entry: tuple[float, str, str, str] | None) -> str:
    """The ETA cell: '12 min · CR1', '32 min · CR7 · with T1', or 'unassigned · wind limit'."""
    eta, crew, lead, status = entry if entry is not None else (math.nan, "", "", "")
    with_lead = f"with {_clip(lead, 24)}" if lead else ""
    text = _DOT.join(s for s in (_eta(eta), _clip(crew, 24), with_lead) if s)
    if text:
        return _esc(text)
    reason = status.strip().lower().replace("_", " ")
    return _esc("unassigned" + (f"{_DOT}{_clip(reason, 24)}" if reason and reason not in ("assigned", "unassigned") else ""))


def _read_crews(df: pd.DataFrame) -> dict[str, Any]:
    lat, lon = _latlon(df, "crews")
    keep = np.flatnonzero(_usable(lat, lon))
    ids = _strs(df, _col(df, "crew_id") or _roles(df).id)
    skill = _strs(df, _col(df, "skill"))
    return {
        "id": [ids[i] or f"crew {i + 1}" for i in keep], "skill": [skill[i] for i in keep],
        "lat": lat[keep], "lon": lon[keep], "n": int(len(df)),
    }


def _small_whole(value: Any) -> bool:
    """True for a whole number from 1 to SMALL - 1 (an int, an integral float, or text that reads as one)."""
    if isinstance(value, (bool, np.bool_)) or value is None:
        return False
    if isinstance(value, str):
        text = value.strip().replace(",", "")
        if not re.fullmatch(r"[+-]?\d+(?:\.0*)?", text):
            return False
        value = text
    number = _number(value)
    return math.isfinite(number) and number == int(number) and 1 <= number < SMALL


_LEADING_COUNT = re.compile(r"\s*\+?(\d+)(?:\.0*)?(\s+[^\W\d_].*)", re.S)


def _public_kpi(value: Any) -> tuple[str, bool]:
    """A caller's tile value for the public view, and whether it was masked: a whole number from 1 to SMALL - 1,
    alone or leading a few words ('3 crews'), is written '<5'."""
    if _small_whole(value):
        return _masked(_number(str(value).replace(",", ""))), True
    if isinstance(value, str):
        lead = _LEADING_COUNT.fullmatch(value)
        if lead and 1 <= int(lead.group(1)) < SMALL:
            return f"<{SMALL}{lead.group(2)}", True
    return _compact(value), False


def _kpi_tiles(kpis: Any, public: bool = False) -> tuple[list[tuple[str, str, str, str]], int]:
    """The caller's tiles, and how many values were masked: in the public view a whole number under SMALL is '<5'."""
    example = "Example: {'Customers out': 1840} or [{'label': 'Customers out', 'value': 1840, 'note': 'falling'}]."
    if isinstance(kpis, dict):
        rows = [{"label": k, "value": v} for k, v in kpis.items()]
    elif isinstance(kpis, (list, tuple)) and all(isinstance(r, dict) and "label" in r and "value" in r for r in kpis):
        rows = list(kpis)
    else:
        raise ToolFail("kpis must be a dict of label -> value, or a list of {label, value, note}", hint=example)
    if len(rows) > MAX_TILES:
        raise ToolFail(f"kpis has {len(rows)} tiles; one row holds at most {MAX_TILES}", hint="Pass the 4 to 8 numbers that matter.")
    values = [_public_kpi(r["value"]) if public else (_compact(r["value"]), False) for r in rows]
    tiles = [(str(r["label"]), shown, str(r.get("note") or ""), "") for r, (shown, _) in zip(rows, values)]
    return tiles, sum(masked for _, masked in values)


def _key(inner: str, width: int = 16, box: str = "-9 -9 18 18") -> str:
    return f'<svg class="key" width="{width}" height="16" viewBox="{box}" aria-hidden="true" focusable="false">{inner}</svg>'


def _item_key(klass: int, life_safety: bool = False) -> str:
    inner = f'<g class="{_CLASS_CSS[klass]}">{_SHAPES[(klass, life_safety)]}</g>'
    return _key(inner, 22, "-9 -10 25 20") if life_safety else _key(inner)


def _area_key(status: int) -> str:
    return _key(f'<g class="{_STATUS_CSS[status]}"><circle class="d" r="6"/></g>')


def _line_key(css: str) -> str:
    return _key(f'<path class="ln {css}" d="M1 8h22"/>', 24, "0 0 24 16")


def _tile(label: str, value: str, note: str = "", key: str = "") -> str:
    note_html = f'<div class="n">{_esc(note)}</div>' if note else ""
    return f'<div class="tile"><div class="l">{key}<span>{_esc(label)}</span></div><div class="v">{_esc(value)}</div>{note_html}</div>'


def _table(head: list[tuple[str, str]], rows: list[list[str]]) -> str:
    """`head` is (label, css class) per column; cells are already-escaped HTML."""
    out = ['<div class="tw"><table><thead><tr>']
    for label, css in head:
        out.append(f'<th scope="col" class="{css}">{_esc(label)}</th>' if css else f'<th scope="col">{_esc(label)}</th>')
    out.append("</tr></thead><tbody>\n")
    for row in rows:
        cells = "".join(f'<td class="{css}">{cell}</td>' if css else f"<td>{cell}</td>" for cell, (_, css) in zip(row, head))
        out.append(f"<tr>{cells}</tr>\n")
    out.append("</tbody></table></div>")
    return "".join(out)


def _legend(entries: list[tuple[str, str]]) -> str:
    return '<ul class="legend">' + "".join(f"<li>{key}<span>{_esc(text)}</span></li>" for key, text in entries) + "</ul>"


def _scale_bar(frame: _Frame) -> tuple[str, tuple[float, float, float, float]]:
    """The scale bar in the bottom-left corner, and the box it occupies (no label may be placed there)."""
    nice = max((v for v in _NICE_KM if v <= 130 * frame.km_per_unit), default=_NICE_KM[0])
    length = nice / frame.km_per_unit
    label = f"{nice:g} km" if nice >= 1 else f"{int(round(nice * 1000))} m"
    y = frame.height - 12
    svg = (
        f'<path class="ln ln-s" d="M16 {_f(y)}h{_f(length)}"/>'
        f'<g transform="translate(16 {_f(y - 6)})"><g class="k"><text class="lab2">{label}</text></g></g>'
    )
    return svg, (10.0, y - 20.0, 22.0 + max(length, _text_w(label, 10.5)), frame.height)


class _Placer:
    """Greedy label placement: a label goes where it stays inside the viewBox and overlaps nothing placed before."""

    def __init__(self, height: float) -> None:
        self.height = height
        self.boxes: list[tuple[float, float, float, float]] = []

    def block(self, x0: float, y0: float, x1: float, y1: float) -> None:
        self.boxes.append((x0, y0, x1, y1))

    def _fits(self, box: tuple[float, float, float, float]) -> bool:
        x0, y0, x1, y1 = box
        if x0 < 2 or y0 < 2 or x1 > WIDTH - 2 or y1 > self.height - 2:
            return False
        return not any(x0 < b[2] and b[0] < x1 and y0 < b[3] and b[1] < y1 for b in self.boxes)

    def beside(self, x: float, y: float, text: str, gap_right: float, gap_left: float, size: float, force: bool) -> str:
        """SVG attributes for a label to the side of (x, y), on the side facing the middle of the map first.

        The rows are one label height apart, so labels of markers stacked on one spot fan out instead of
        landing on each other. A forced label (a rank) has five rows on each side to choose from.
        """
        width = _text_w(text, size)
        side = 1 if x < WIDTH / 2 else -1
        pitch = size + 2.0
        if force:
            options = [(s, 4.0 + pitch * row) for row in (0, -1, 1, -2, 2) for s in (side, -side)]
        else:
            options = [(s, 4.0 + pitch * row) for s in (side, -side) for row in (0, -1, 1)]
        for s, dy in options:
            x0 = x + gap_right if s > 0 else x - gap_left - width
            box = (x0, y + dy - size + 1, x0 + width, y + dy + 3)
            if self._fits(box):
                self.boxes.append(box)
                break
        else:
            if not force:
                return ""
            s, dy = options[0]
        dx = gap_right if s > 0 else -gap_left
        return f' x="{_f(dx)}" y="{_f(dy)}"' + (' text-anchor="end"' if s < 0 else "")

    def under(self, x: float, y: float, radius: float, text: str, size: float = 11.0) -> str:
        """SVG attributes for a label centred under the circle at (x, y), or above it when that is taken.

        Near the left or right edge the label slides inward, so a long area name stays inside the viewBox.
        """
        half = _text_w(text, size) / 2
        centre = min(max(x, 3 + half), WIDTH - 3 - half) if 2 * half < WIDTH - 6 else x
        shift = f' x="{_f(centre - x)}"' if abs(centre - x) >= 0.05 else ""
        for dy, css in ((radius + 14, "lab"), (-(radius + 6), "lab up")):
            box = (centre - half, y + dy - size + 1, centre + half, y + dy + 3)
            if self._fits(box):
                self.boxes.append(box)
                return f' class="{css}"{shift} y="{_f(dy)}" text-anchor="middle"'
        return ""


def _marker_titles(it: dict[str, Any], drawn: np.ndarray) -> list[str]:
    """Escaped tooltip text per drawn item: id, verdict, clipped text.

    Escaping and multi-byte scripts can make one tooltip several times longer than its characters. The text
    clip therefore shrinks, the same for every marker, until all tooltips together fit TITLE_BYTES.
    """
    parts = []
    for i in drawn:
        verdict = VERDICTS[it["code"][i]] + (", life safety" if it["ls"][i] else "")
        parts.append((_clip(str(it["id"][i])[:400], 40), verdict, _clip(str(it["text"][i])[:800], 72)))
    titles: list[str] = []
    for id_width, text_width in ((40, 72), (40, 48), (40, 32), (24, 20), (16, 0)):
        titles = [
            _esc(_DOT.join(s for s in (snippet(a, id_width), verdict, snippet(text, text_width) if text_width else "") if s))
            for a, verdict, text in parts
        ]
        if sum(len(t.encode("utf-8")) for t in titles) <= TITLE_BYTES:
            break
    return titles


def _eta(minutes: float) -> str:
    """'45 min', '2 h 05 min', '3 d'; empty when the plan gives no usable time."""
    if not math.isfinite(minutes):
        return ""
    minutes = max(0.0, minutes)
    if minutes < 120:
        return f"{int(round(minutes))} min"
    if minutes < 2880:
        return f"{int(minutes // 60)} h {int(minutes % 60):02d} min"
    return f"{min(int(minutes // 1440), 999):,} d"


def _tree_svg(assets: dict[str, Any], child: np.ndarray, xy: np.ndarray) -> list[str]:
    """One path per line state: energized or no data (hairline), unknown (dashed), out (3px)."""
    parent = assets["parent"][child]
    parts = []
    for state, css in ((_ENERGIZED, "ln-e"), (_UNKNOWN, "ln-u"), (_OUT, "ln-o")):
        rows = np.flatnonzero(assets["state"][child] == state)
        if len(rows):
            d = "".join(
                f"M{_f(xy[parent[r], 0])} {_f(xy[parent[r], 1])}L{_f(xy[child[r], 0])} {_f(xy[child[r], 1])}" for r in rows
            )
            parts.append(f'<path class="ln {css}" d="{d}"/>\n')
    return parts


def _page(
    *, title: str, subtitle: str | None, view: str, stamp: tuple[str, str], tiles: list[str], map_title: str,
    legend: str, svg: str, queue_title: str, queue: str, details_title: str, details: str, footer: str,
) -> str:
    if view == "public":
        badge = '<span class="badge">DRAFT: requires approval before release</span>'
    else:
        badge = '<span class="tag">Operator view: internal, contains report text</span>'
    when = f'<time datetime="{stamp[0]}">{stamp[1]}</time>' if stamp[0] else stamp[1]
    sub = f'<p class="sub">{_esc(_clip(subtitle, 240))}</p>' if subtitle is not None and str(subtitle).strip() else ""
    return "".join([
        '<!doctype html>\n<html lang="en">\n<head>\n<meta charset="utf-8">\n',
        '<meta name="viewport" content="width=device-width, initial-scale=1">\n',
        f"<title>{_esc(title)} ({view} view)</title>\n<style>\n{_CSS}</style>\n</head>\n",
        '<body class="tb">\n<main class="wrap">\n',
        f'<header class="hd"><div><h1>{_esc(title)}</h1>{sub}</div>',
        f'<div class="hd-m">{badge}<span>As of {when}</span></div></header>\n',
        '<section class="tiles" aria-label="Headline numbers">\n', "\n".join(tiles), "\n</section>\n",
        '<figure class="card">\n',
        f'<figcaption class="cap"><h2>{_esc(map_title)}</h2>{legend}</figcaption>\n',
        '<a class="skip" href="#queue">Skip the map: go to the table</a>\n', svg, "</figure>\n",
        f'<section class="card" id="queue">\n<div class="cap"><h2>{_esc(queue_title)}</h2></div>\n{queue}\n</section>\n',
        f'<details class="card">\n<summary>{_esc(details_title)}</summary>\n{details}\n</details>\n',
        f'<p class="ft">{footer}</p>\n</main>\n',
        '<div id="tip" class="tip" role="tooltip" hidden></div>\n',
        f"<script>\n{_JS}\n</script>\n</body>\n</html>\n",
    ])


def _operator(
    it: dict[str, Any], order: np.ndarray, klass: np.ndarray, assets: dict[str, Any] | None,
    crews: dict[str, Any] | None, plan: dict[str, tuple[float, str, str, str]] | None, top_k: int, tasks_given: bool,
) -> dict[str, Any]:
    n = it["n"]
    usable = _usable(it["lat"], it["lon"])
    placed = order[usable[order]]
    drawn = placed[:MAX_POINTS]
    queue_rank = it["rank"].copy()
    if not tasks_given:
        queue_rank[order] = np.arange(1, n + 1)

    lats, lons = [it["lat"][drawn]], [it["lon"][drawn]]
    child = np.empty(0, dtype=np.int64)
    subs = np.empty(0, dtype=np.int64)
    lines_cut = subs_cut = 0
    if assets is not None:
        child = np.flatnonzero((assets["parent"] >= 0) & assets["ok"])
        child = child[assets["ok"][assets["parent"][child]]]
        if len(child) > MAX_SEGMENTS:
            weight = np.array([2.0, 0.0, 1.0])[assets["state"][child]]
            level = np.array([_LEVEL.get(assets["kind"][i], 4) for i in child], dtype=np.float64)
            lines_cut = len(child) - MAX_SEGMENTS
            child = np.sort(child[_order(weight, level)[:MAX_SEGMENTS]])
        subs = np.array([i for i in range(assets["n"]) if assets["kind"][i] == "substation" and assets["ok"][i]], dtype=np.int64)
        subs_cut = max(0, len(subs) - MAX_SUBSTATIONS)
        subs = subs[:MAX_SUBSTATIONS]
        nodes = np.unique(np.concatenate([child, assets["parent"][child], subs]))
        lats.append(assets["lat"][nodes])
        lons.append(assets["lon"][nodes])
    n_crews = 0
    if crews is not None:
        n_crews = min(len(crews["id"]), MAX_CREWS)
        lats.append(crews["lat"][:n_crews])
        lons.append(crews["lon"][:n_crews])
    all_lat, all_lon = np.concatenate(lats), np.concatenate(lons)
    if len(all_lat) == 0 and n == 0:
        raise ToolFail("nothing to draw: the tables passed have no rows", hint="Pass claims or tasks with at least one row, or assets.")
    if len(all_lat) == 0:
        raise ToolFail(
            "nothing has usable coordinates, so there is no map to draw",
            hint="Check that lat and lon hold degrees (not empty, not 0,0), or pass assets so items sit at their asset_id.",
        )
    frame = _Frame(all_lat, all_lon, pad_x=52.0, pad_y=40.0)
    item_xy, fanned = _fan_out(frame.xy(it["lat"][drawn], it["lon"][drawn]), frame.height)

    placer = _Placer(frame.height)
    scale_bar, scale_box = _scale_bar(frame)
    placer.block(*scale_box)
    svg = [f'<svg class="map" viewBox="0 0 {_f(WIDTH)} {_f(frame.height)}" role="group" aria-label="Map of the service area">\n']
    labelled = [k for k in range(len(drawn)) if np.isfinite(queue_rank[drawn[k]])][:LABELLED]
    for k in labelled:
        x, y = item_xy[k]
        placer.block(x - 10, y - 11, x + 10, y + 9)
    if assets is not None:
        asset_xy = np.full((assets["n"], 2), np.nan)
        asset_xy[nodes] = frame.xy(assets["lat"][nodes], assets["lon"][nodes])
        svg += _tree_svg(assets, child, asset_xy)
        for i in subs:
            placer.block(asset_xy[i, 0] - 7, asset_xy[i, 1] - 7, asset_xy[i, 0] + 7, asset_xy[i, 1] + 7)
    labels: dict[int, str] = {}
    for k in labelled:
        i = int(drawn[k])
        text = f"#{int(queue_rank[i])}"
        gap = 17.0 if it["ls"][i] else 10.0
        labels[i] = f'<text class="lab"{placer.beside(item_xy[k, 0], item_xy[k, 1], text, gap, 11.0, 11.0, True)}>{text}</text>'
    stations = []
    for i in subs:
        name = _clip(assets["id"][i], 24)
        attrs = placer.beside(asset_xy[i, 0], asset_xy[i, 1], name, 9.0, 9.0, 10.5, False)
        label = f'<text class="lab2"{attrs}>{_esc(name)}</text>' if attrs else ""
        stations.append(
            f'<g transform="translate({_f(asset_xy[i, 0])} {_f(asset_xy[i, 1])})"><title>Substation {_esc(name)}</title>'
            f'<g class="k">{_STATION}{label}</g></g>\n'
        )
    if n_crews:
        crew_xy = frame.xy(crews["lat"][:n_crews], crews["lon"][:n_crews])
        for j in range(n_crews):
            title = _DOT.join(s for s in (_clip(crews["id"][j], 40), "crew", _clip(crews["skill"][j], 40)) if s)
            svg.append(
                f'<g class="m c" tabindex="0" role="img" transform="translate({_f(crew_xy[j, 0])} {_f(crew_xy[j, 1])})">'
                f'<title>{_esc(title)}</title><g class="k"><circle class="h" r="12"/>'
                '<rect class="d" x="-4" y="-4" width="8" height="8"/></g></g>\n'
            )
    titles = _marker_titles(it, drawn)
    for k in range(len(drawn) - 1, -1, -1):
        i = int(drawn[k])
        svg.append(
            f'<g class="m {_CLASS_CSS[klass[i]]}" tabindex="0" role="img" transform="translate({_f(item_xy[k, 0])} {_f(item_xy[k, 1])})">'
            f'<title>{titles[k]}</title><g class="k"><circle class="h" r="12"/>{_SHAPES[(int(klass[i]), bool(it["ls"][i]))]}{labels.get(i, "")}</g></g>\n'
        )
    svg += stations
    svg.append(scale_bar)
    svg.append("\n</svg>\n")

    legend = [
        (_item_key(SUPPORTED), "Supported (confirmed or probable)"),
        (_item_key(UNVERIFIED), "Unverified"),
        (_item_key(CONTRADICTED), "Contradicted (refuted or unlikely)"),
        (_item_key(UNVERIFIED, True), "Life safety: triangle marked !, drawn in its verdict's style"),
    ]
    if n_crews:
        legend.append((_key('<g class="c"><rect class="d" x="-4" y="-4" width="8" height="8"/></g>'), "Crew"))
    if len(subs):
        legend.append((_key(_STATION), "Substation"))
    if len(child):
        states = assets["state"][child]
        legend.append((_line_key("ln-e"), "In service or no outage data"))
        if (states == _OUT).any():
            legend.append((_line_key("ln-o"), "Out of service"))
        if (states == _UNKNOWN).any():
            legend.append((_line_key("ln-u"), "Service state unknown"))

    in_queue = order[np.isfinite(queue_rank[order])]
    head = [("Rank", "num"), ("Tier", "num"), ("What", "what"), ("Verdict", "nw"), ("Evidence", "ev"), ("Next check", "ev")]
    if plan is not None:
        head.append(("ETA", "nw"))
    rows = []
    for i in in_queue[:top_k]:
        ls = bool(it["ls"][i])
        what = ('<span class="ls">Life safety</span>' if ls else "") + (_esc(_clip(it["text"][i], 90)) or _DASH)
        tier = str(int(it["tier"][i])) if np.isfinite(it["tier"][i]) else "0" if ls else _DASH
        row = [
            str(int(queue_rank[i])), tier, what, f"{_item_key(int(klass[i]), ls)} {VERDICTS[it['code'][i]]}",
            _esc(_clip(it["driver"][i], 90)) or _DASH, _esc(_clip(it["next"][i], 90)) or _DASH,
        ]
        if plan is not None:
            row.append(_plan_cell(plan.get(it["tid"][i] or it["id"][i])))
        rows.append(row)
    queue = _table(head, rows) if rows else '<p class="empty">No items to rank: pass claims or tasks.</p>'

    head = [
        ("ID", "nw"), ("Verdict", "nw"), ("Score", "num"), ("Life safety", "nw"), ("What", "what"),
        ("Sources", "num"), ("Lat", "num"), ("Lon", "num"),
    ]
    rows = []
    for i in order[:MAX_ROWS]:
        ls = bool(it["ls"][i])
        rows.append([
            _esc(_clip(it["id"][i], 40)), f"{_item_key(int(klass[i]), ls)} {VERDICTS[it['code'][i]]}",
            f"{it['p'][i]:.2f}" if np.isfinite(it["p"][i]) else _DASH, "yes" if ls else "unknown" if it["lsu"][i] else _DASH,
            _esc(_clip(it["text"][i], 90)) or _DASH, _n(it["nsrc"][i]) if np.isfinite(it["nsrc"][i]) else _DASH,
            f"{it['lat'][i]:.4f}" if usable[i] else _DASH, f"{it['lon'][i]:.4f}" if usable[i] else _DASH,
        ])
    details = _table(head, rows) if rows else '<p class="empty">No items.</p>'
    more = len(placed) - len(drawn)
    unplaced = n - len(placed)
    notes = [f"{_plural(len(drawn), 'point')} drawn"]
    if fanned:
        notes.append(f"{fanned:,} sharing a position fanned out around it")
    if more:
        notes.append(f"{more:,} lower-priority not drawn")
    if unplaced:
        notes.append(f"{unplaced:,} without a location")
    unknown_ls = int(it["lsu"].sum())
    if unknown_ls:
        notes.append(f"{unknown_ls:,} with life-safety status unknown, listed before known-safe items")
    if lines_cut:
        notes.append(f"{lines_cut:,} asset lines not drawn")
    if subs_cut:
        notes.append(f"{subs_cut:,} substations not drawn")
    if crews is not None and len(crews["id"]) > n_crews:
        notes.append(f"{len(crews['id']) - n_crews:,} crews not drawn")
    return {
        "svg": "".join(svg), "legend": _legend(legend), "map_title": "Service area",
        "queue_title": "Ranked queue" if tasks_given else "Priority queue: life safety first, then verdict and evidence score",
        "queue": queue, "details": details,
        "details_title": f"All items: table view of the map ({min(n, MAX_ROWS):,} of {n:,}, highest priority first)",
        "notes": notes, "drawn": int(len(drawn)), "more": int(more), "unplaced": int(unplaced),
    }


def _ancestor_of_kind(assets: dict[str, Any], kind: str) -> list[str]:
    """Per asset, the id of the nearest asset of `kind` up its parent chain (itself included); '' when none."""
    n = assets["n"]
    is_kind = torch.as_tensor(np.array([k == kind for k in assets["kind"]], dtype=bool), device=device.get())
    parent = device.tensor(assets["parent"], dtype=None)
    anc = torch.where(is_kind, torch.arange(n, device=parent.device), torch.full_like(parent, -1))
    cur = parent.clone()
    for _ in range(64):
        open_ = (anc < 0) & (cur >= 0)
        if not bool(open_.any()):
            break
        hit = open_ & is_kind[cur.clamp_min(0)]
        anc = torch.where(hit, cur, anc)
        cur = torch.where(open_ & ~hit, parent[cur.clamp_min(0)], torch.full_like(cur, -1))
    return [assets["id"][j] if j >= 0 else "" for j in device.numpy(anc).tolist()]


def _words(assets: dict[str, Any] | None, lexicon: Any) -> dict[str, Any]:
    """Public wording: a power grid's ('Outage confirmed', 'Customers out') when the asset tree has grid kinds or
    feeders, or (with no asset kinds) the claims were read with the default lexicon; else neutral service words."""
    kinds = {k for k in assets["kind"] if k} if assets is not None else set()
    if kinds:
        grid = bool(kinds & _GRID_KINDS) or bool(assets["feeder"] is not None and any(assets["feeder"]))
    else:
        grid = not (isinstance(lexicon, str) and lexicon.strip() and lexicon.strip().lower() not in ("default", "grid"))
    return _GRID_WORDS if grid else _SERVICE_WORDS


def _leaf_parent_kind(assets: dict[str, Any]) -> str | None:
    """The kind most leaf assets hang from (feeder above transformers, pressure_zone above DMAs), when the tree has
    at least two assets of it: the natural service area of a tree with no feeders. None otherwise."""
    n, parent, kind = assets["n"], assets["parent"], assets["kind"]
    if n == 0:
        return None
    has_child = np.zeros(n, dtype=bool)
    has_child[parent[parent >= 0]] = True
    tally = Counter(kind[int(parent[i])] for i in np.flatnonzero(~has_child & (parent >= 0)) if kind[int(parent[i])])
    counts = Counter(k for k in kind if k)
    for k, _ in sorted(tally.items(), key=lambda kv: (-kv[1], kv[0])):
        if counts[k] >= 2:
            return k
    return None


def _area_of_assets(assets: dict[str, Any] | None, area_kind: str | None) -> tuple[list[str] | None, str]:
    """The area every asset belongs to and the area word: area_kind's ancestor, else feeder_id, else feeder kind,
    else the kind the leaf assets hang from (pressure_zone above DMAs)."""
    if assets is None:
        return None, ""
    if area_kind:
        if area_kind not in assets["kind"]:
            kinds = sorted({k for k in assets["kind"] if k})
            shown = [_clip(k, 40) for k in kinds[:12]] + ([f"+{len(kinds) - 12} more"] if len(kinds) > 12 else [])
            hint = (
                f"Use one of the asset kinds {shown}, or leave area_kind empty to group by feeder or 1 km cells."
                if kinds else "assets has no kind column (or it is empty): add one, or leave area_kind empty to group by feeder or 1 km cells."
            )
            raise ToolFail(f"area_kind='{_clip(area_kind, 60)}' is not a kind in assets", hint=hint)
        return _ancestor_of_kind(assets, area_kind), area_kind.replace("_", " ")
    if assets["feeder"] is not None and any(assets["feeder"]):
        return assets["feeder"], "feeder"
    if "feeder" in assets["kind"]:
        return _ancestor_of_kind(assets, "feeder"), "feeder"
    above = _leaf_parent_kind(assets)
    if above:
        return _ancestor_of_kind(assets, above), above.replace("_", " ")
    return None, ""


def _areas(it: dict[str, Any], assets: dict[str, Any] | None, area_kind: str | None = None) -> dict[str, Any]:
    """Aggregate items to areas of the asset tree (area_kind, else feeders) or to ~1 km grid cells.

    Status per area: 0 'Outage confirmed' only for a confirmed outage claim or when the outage table shows
    assets or customers out; 1 'Problem confirmed' for any other confirmed problem (damage, a hazard: the
    power may still be on); 2 being checked (also an open life-safety item rated unlikely); 3 nothing verified.
    """
    n = it["n"]
    usable = _usable(it["lat"], it["lon"])
    code = it["code"]
    problem = np.array([c not in _NOT_A_PROBLEM for c in it["ctype"]], dtype=bool)
    outage = problem & np.array([_is_outage(c) or _is_outage(h) for c, h in zip(it["ctype"], it["hazard"])], dtype=bool)
    held = (code == 3) & (it["ls"] | it["lsu"])
    flags = np.stack(
        [np.ones(n, dtype=bool), (code == 0) & problem, (code == 1) | (code == 2) | held, (code >= 3) & ~held, (code == 0) & outage],
        axis=1,
    ).astype(np.float64)
    area = np.full(n, -1, dtype=np.int64)
    member_of, word = _area_of_assets(assets, area_kind)
    if member_of is not None:
        names = sorted({f for f in member_of if f})
        code_of = {f: i for i, f in enumerate(names)}
        fcode = np.array([code_of.get(f, -1) for f in member_of], dtype=np.int64)
        member = assets["ok"] & (fcode >= 0)
        ref = np.flatnonzero(member)
        ones = np.ones(len(ref))
        sums = _group_sum(fcode[ref], np.stack([assets["lat"][ref], assets["lon"][ref], ones], axis=1), len(names), scale=1e7)
        seen = sums[:, 2] > 0
        lat = np.where(seen, sums[:, 0] / np.maximum(sums[:, 2], 1), np.nan)
        lon = np.where(seen, sums[:, 1] / np.maximum(sums[:, 2], 1), np.nan)
        for i, asset in enumerate(it["asset"]):
            j = assets["pos"].get(asset) if asset else None
            if j is not None:
                area[i] = fcode[j]
        loose = np.flatnonzero((area < 0) & usable)
        if len(loose) and len(ref):
            dist, near = geo.nearest(it["lat"][loose], it["lon"][loose], assets["lat"][ref], assets["lon"][ref], k=1)
            close = dist[:, 0] <= NEAR_KM
            area[loose[close]] = fcode[ref[near[close, 0]]]
        on = fcode >= 0
        n_out = _bincount(fcode[on & (assets["state"] == _OUT)], len(names))
        customers = _group_sum(fcode[on], assets["cust_out"][on], len(names), scale=1e3)
        kind = word
    else:
        rows = np.flatnonzero(usable)
        names, lat, lon, n_out, customers, kind = [], np.empty(0), np.empty(0), None, None, "1 km grid cell"
        if len(rows):
            la, lo = device.tensor(it["lat"][rows]), device.tensor(it["lon"][rows])
            ref_lat = float(torch.round(la.mean()))
            dlat = CELL_KM / 110.574
            dlon = CELL_KM / (111.320 * max(0.05, math.cos(math.radians(ref_lat))))
            iy, ix = torch.floor(la / dlat).to(torch.int64), torch.floor(lo / dlon).to(torch.int64)
            cells, inverse = torch.unique(torch.stack([iy, ix], dim=1), dim=0, return_inverse=True)
            area[rows] = device.numpy(inverse)
            centre = device.numpy((cells.to(device.F64) + 0.5) * device.tensor([dlat, dlon]))
            lat, lon = centre[:, 0], centre[:, 1]
            row_of = device.numpy(cells[:, 0].max() - cells[:, 0]) + 1
            col_of = device.numpy(cells[:, 1] - cells[:, 1].min())
            names = [f"{_letters(int(c))}{int(r)}" for c, r in zip(col_of, row_of)]
    on_area = area >= 0
    counts = _group_sum(area[on_area], flags[on_area], len(names)) if len(names) else np.zeros((0, 5))
    out = counts[:, 4] > 0
    if n_out is not None:
        out |= (n_out > 0) | (customers > 0)
    status = np.where(out, 0, np.where(counts[:, 1] > 0, 1, np.where(counts[:, 2] > 0, 2, 3))).astype(np.int64)
    return {
        "names": names, "lat": lat, "lon": lon, "counts": counts[:, :4].astype(np.int64), "status": status,
        "customers": customers, "kind": kind, "unplaced": int(n - on_area.sum()),
    }


def _letters(index: int) -> str:
    text = ""
    index += 1
    while index > 0:
        index, rem = divmod(index - 1, 26)
        text = chr(65 + rem) + text
    return text


def _public(
    it: dict[str, Any], assets: dict[str, Any] | None, top_k: int, show_customers: bool, area_kind: str | None = None, words: dict[str, Any] | None = None
) -> dict[str, Any]:
    words = words or _GRID_WORDS
    label = words["status"]
    ar = _areas(it, assets, area_kind)
    names, counts, status = ar["names"], ar["counts"], ar["status"]
    n_areas = len(names)
    if n_areas == 0:
        raise ToolFail(
            "no area to draw: no item has usable coordinates and no feeder is known",
            hint="Pass claims with lat and lon in degrees, or assets with feeder_id.",
        )
    reports = counts[:, 0].astype(np.float64)
    shown = np.where(reports > 0, np.maximum(reports, float(SMALL)), 0.0)
    order = _order(status.astype(np.float64), -shown)
    located = np.isfinite(ar["lat"]) & np.isfinite(ar["lon"])
    drawn = order[located[order]][:MAX_POINTS]
    if len(drawn) == 0:
        raise ToolFail("no area has usable coordinates", hint="Check that assets carry lat and lon in degrees.")
    frame = _Frame(ar["lat"][drawn], ar["lon"][drawn], pad_x=104.0, pad_y=84.0)
    xy = frame.xy(ar["lat"][drawn], ar["lon"][drawn])
    top = float(device.tensor(shown[drawn]).max())
    radius = device.numpy(8.0 + 12.0 * torch.sqrt(device.tensor(shown[drawn]) / max(top, 1.0)))
    radius = np.round(radius * 2) / 2

    show_customers = show_customers and ar["customers"] is not None
    placer = _Placer(frame.height)
    scale_bar, scale_box = _scale_bar(frame)
    placer.block(*scale_box)
    for k in range(min(len(drawn), 400)):
        placer.block(xy[k, 0] - radius[k], xy[k, 1] - radius[k], xy[k, 0] + radius[k], xy[k, 1] + radius[k])
    marks, labels = [], []
    for k, a in enumerate(drawn):
        name = _clip(names[a], 28)
        text = name + (f"{_DOT}{_masked(counts[a, 0])}" if counts[a, 0] else "")
        where = f'transform="translate({_f(xy[k, 0])} {_f(xy[k, 1])})"'
        attrs = placer.under(xy[k, 0], xy[k, 1], radius[k], text)
        if attrs:
            labels.append(f'<g class="a" {where}><g class="k"><text{attrs}>{_esc(text)}</text></g></g>\n')
        title = [name, label[status[a]], _masked_plural(counts[a, 0], "incident")]
        if show_customers and ar["customers"][a] > 0:
            title.append(f"{_masked(ar['customers'][a])} {words['customers'].lower()}")
        marks.append(
            f'<g class="m a {_STATUS_CSS[status[a]]}" tabindex="0" role="img" {where}>'
            f'<title>{_esc(_DOT.join(title[:2]) + _DOT + ", ".join(title[2:]))}</title><g class="k">'
            f'<circle class="h" r="{_f(max(12.0, radius[k]))}"/><circle class="d" r="{_f(radius[k])}"/></g></g>\n'
        )
    svg = [f'<svg class="map" viewBox="0 0 {_f(WIDTH)} {_f(frame.height)}" role="group" aria-label="Map of areas by status">\n']
    svg += reversed(marks)
    svg += reversed(labels)
    svg.append(scale_bar)
    svg.append("\n</svg>\n")

    head = [("Area", "nw"), ("Status", "nw"), ("Incidents", "num"), ("Confirmed", "num"), ("Being checked", "num"), ("Contradicted", "num")]
    if show_customers:
        head.append((words["customers"], "num"))
    rows = []
    for a in order[:MAX_ROWS]:
        row = [_esc(_clip(names[a], 40)), f"{_area_key(int(status[a]))} {label[status[a]]}"] + [_esc(_masked(v)) for v in counts[a]]
        if show_customers:
            row.append(_esc(_masked(ar["customers"][a])))
        rows.append(row)
    by_status = _bincount(status, len(_STATUS))
    legend = [(_area_key(s), label[s]) for s in range(len(label))]
    legend[1] = (legend[1][0], f"Problem confirmed: damage or a hazard verified; {words['on']}")
    legend.append(("", "Circle size: number of incidents"))
    notes = [f"{_plural(len(drawn), 'area')} drawn"]
    if n_areas - len(drawn):
        notes.append(f"{n_areas - len(drawn):,} not drawn")
    if ar["unplaced"]:
        notes.append(f"{_masked_plural(ar['unplaced'], 'incident')} without a location not shown")
    small_reports = bool(((reports > 0) & (reports < SMALL)).any())
    small_customers = bool(show_customers and ((ar["customers"] >= 0.5) & (ar["customers"] < SMALL - 0.5)).any())
    if small_customers or ((counts > 0) & (counts < SMALL)).any():
        notes.append(f"counts below {SMALL} are shown as <{SMALL}")
    return {
        "small_reports": small_reports, "small_customers": small_customers,
        "svg": "".join(svg), "legend": _legend(legend), "map_title": f"Service area by {ar['kind']}",
        "queue_title": "Areas: most certain problems first", "queue": _table(head, rows[:top_k]),
        "details": _table(head, rows),
        "details_title": f"All areas: table view of the map ({min(n_areas, MAX_ROWS):,} of {n_areas:,})",
        "notes": notes, "drawn": int(len(drawn)), "more": int(n_areas - len(drawn)), "unplaced": ar["unplaced"],
        "by_status": by_status, "areas": n_areas,
    }


@tool
def render_board(
    claims: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Verified claims (verify_claims output): claim_id, text, lat, lon, verdict, p, life_safety, drivers, next_check. Without verdict, drawn as unverified.'),
    ] = None,
    assets: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Asset tree drawn as lines to each parent: asset_id, kind, parent_id, lat, lon, feeder_id, customers.'),
    ] = None,
    outage: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Outage state per asset (infer_outage output): asset_id, state, customers_out.'),
    ] = None,
    tasks: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Ranked tasks (triage output): task_id, rank, tier, score, hazard, lat, lon, why; a task matching a claim reuses its marker.'),
    ] = None,
    plan: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description="Crew assignments (allocate output): adds an ETA column (a task done on another's visit shows 'with <task>')."),
    ] = None,
    crews: Annotated[
        str | list[dict[str, Any]] | None,
        Field(description='Crews on the operator map: crew_id, skill, lat, lon.'),
    ] = None,
    kpis: Annotated[
        dict[str, Any] | list[dict[str, Any]] | None,
        Field(description="Stat tiles instead of the computed ones, e.g. {'Customers out': 1840} or [{'label', 'value', 'note'}]; in the public view counts 1 to 4 show as '<5'."),
    ] = None,
    title: Annotated[str, Field(description="Board title, e.g. 'Storm Delta: verified status'.")] = "Verified status board",
    subtitle: Annotated[str | None, Field(description="One line under the title, e.g. 'Brightwater service area'.")] = None,
    view: Annotated[
        Literal["operator", "public"],
        Field(description="operator: every item with its text. public: areas only (feeders or area_kind, else 1 km cells), no points, report text or coordinates, counts under 5 as '<5', DRAFT badge."),
    ] = "operator",
    area_kind: Annotated[
        str | None,
        Field(description="Asset kind the public view groups by, e.g. 'pressure_zone'. Default: feeder, else the kind leaf assets hang from, else 1 km cells."),
    ] = None,
    as_of: Annotated[
        str | None,
        Field(description="Time shown as 'As of'; a label only, rows are not filtered by it. Default: the latest claim time."),
    ] = None,
    out_path: Annotated[
        str | None,
        Field(description='Where to write the .html: a bare name goes to <workspace>/boards. Default: <workspace>/boards/<title>-<view>.html.'),
    ] = None,
    top_k: Annotated[int, Field(description='Rows in the queue table.', ge=1, le=100)] = 15,
) -> dict[str, Any]:
    """Write a self-contained HTML status board (stat tiles, service-area map, ranked queue with one line of evidence each) from at least one of verified claims, tasks or assets; outage, plan and crews are optional.

    Returns the file path, size, verdict counts and points drawn or left out. The public view is a draft
    showing areas only. Not for writing the words of a public message (use compose_brief).
    """
    if view not in ("operator", "public"):
        raise ToolFail(f"view='{view}' is not a view", hint="Use view='operator' or view='public'.")
    if claims is None and tasks is None and assets is None:
        raise ToolFail(
            "nothing to draw: claims, tasks and assets are all missing",
            hint="Pass at least one of claims (the handle from verify_claims), tasks (from triage) or assets.",
        )
    title = _clip(title or "", 160) or "Verified status board"
    try:
        top_k = max(1, min(int(top_k), 100))
    except (TypeError, ValueError, OverflowError) as exc:
        raise ToolFail(f"top_k={top_k!r} is not a number", hint="Set top_k to a whole number from 1 to 100, e.g. 15.") from exc
    target = _target(out_path, title, view, (claims, assets, outage, tasks, plan, crews))
    own_tiles, kpis_masked = _kpi_tiles(kpis, view == "public") if kpis else (None, 0)
    kind = str(area_kind).strip().lower() if area_kind is not None and str(area_kind).strip() else None
    warnings: list[str] = []
    if kpis_masked:
        warnings.append(f"{kpis_masked} kpi values under {SMALL} shown as <{SMALL} in the public view")
    if kind and view != "public":
        warnings.append("area_kind is used by the public view only; the operator view draws every item")

    tree = _read_assets(resolve(assets, what="assets")) if assets is not None else None
    out = _read_outage(resolve(outage, what="outage"), tree) if outage is not None else None
    it, latest = _read_items(claims, tasks, tree)
    words = _words(tree, it["lexicon"])
    plan_of = _read_plan(resolve(plan, what="plan")) if plan is not None else None
    crew = _read_crews(resolve(crews, what="crews")) if crews is not None else None
    when = parse_time(as_of, "as_of") if as_of else parse_time(latest) if latest is not None else None
    stamp = (iso(when), when.strftime("%Y-%m-%d %H:%M UTC")) if when is not None else ("", "time not stated")

    n = it["n"]
    code = it["code"]
    klass = _CLASS[code]
    by_verdict = _bincount(code, len(VERDICTS))
    by_class = _bincount(klass, 3)
    open_ls = it["ls"] & (code != _REFUTED)
    counts = {
        "supported": int(by_class[SUPPORTED]), "unverified": int(by_class[UNVERIFIED]),
        "contradicted": int(by_class[CONTRADICTED]), "life_safety": int(open_ls.sum()),
    }
    open_unknown = it["lsu"] & (code != _REFUTED)
    guard = np.where(open_ls, 0.0, np.where(open_unknown, 1.0, 2.0))
    order = _order(it["rank"], guard, klass.astype(np.float64), -it["p"], -it["nsrc"])
    customers = out["customers"] if out else None

    if view == "operator":
        body = _operator(it, order, klass, tree, crew, plan_of, top_k, tasks is not None)
        if any(it["action"]):
            review = ("Awaiting review", _compact(sum(a == "human_review" for a in it["action"])), "marked for human review", "")
        else:
            review = ("Awaiting review", _compact(counts["unverified"]), "unverified", _item_key(UNVERIFIED))
        closed_ls = int((it["ls"] & (code == _REFUTED)).sum())
        if n:
            tiles = [
                ("Items", _compact(n), f"{body['unplaced']:,} without a location" if body["unplaced"] else "", ""),
                ("Supported", _compact(counts["supported"]), f"{by_verdict[0]:,} confirmed, {by_verdict[1]:,} probable", _item_key(SUPPORTED)),
                ("Contradicted", _compact(counts["contradicted"]), f"{by_verdict[4]:,} refuted, {by_verdict[3]:,} unlikely", _item_key(CONTRADICTED)),
                review,
                ("Life-safety open", _compact(counts["life_safety"]), f"{closed_ls:,} more refuted" if closed_ls else "", _item_key(UNVERIFIED, True)),
            ]
        else:
            tiles = [("Assets", _compact(tree["n"] if tree else 0), "", "")]
            if out:
                tiles.append(("Assets out", _compact(out["n_out"]), f"{out['n_unknown']:,} state unknown" if out["n_unknown"] else "", ""))
        footer = (
            f"{_plural(n, 'item')}: {counts['supported']:,} supported{_DOT}{counts['unverified']:,} unverified{_DOT}"
            f"{counts['contradicted']:,} contradicted{_DOT}{counts['life_safety']:,} life-safety open. "
        )
        summary = (
            f"Operator board: {_plural(n, 'item')} ({counts['supported']:,} supported, {counts['unverified']:,} unverified, "
            f"{counts['contradicted']:,} contradicted), {counts['life_safety']:,} life-safety open; {body['drawn']:,} drawn"
            + (f", {body['more']:,} left out" if body["more"] else "")
        )
    else:
        body = _public(it, tree, top_k, out is not None, kind, words)
        by_status = body["by_status"]
        first = words["status"][0].lower()
        tiles = [("Areas", _compact(body["areas"]), "", "")]
        tiles += [(words["status"][s], _compact(by_status[s]), "areas", _area_key(s)) for s in range(len(_STATUS))]
        tiles.append(("Incidents reviewed", _public_number(n, body["small_reports"]), "rounded" if body["small_reports"] and n >= SMALL else "", ""))
        total = f"about {_public_number(n, True)[1:]} incidents" if body["small_reports"] and n >= SMALL else _masked_plural(n, "incident")
        footer = (
            f"{_plural(body['areas'], 'area')} from {total}: {by_status[0]:,} {first}{_DOT}{by_status[1]:,} problem confirmed{_DOT}"
            f"{by_status[2]:,} being checked{_DOT}{by_status[3]:,} no verified problem. "
        )
        head = f"Public DRAFT, needs approval: {_plural(body['areas'], 'area')} "
        detail = (
            f"({by_status[0]:,} {first}, {by_status[1]:,} problem confirmed, {by_status[2]:,} being checked, "
            f"{by_status[3]:,} no problem)"
        )
        summary = head + detail + f", {_plural(n, 'item')}"
        if len(summary) > 160:
            summary = head + detail
    if customers is not None and view == "operator":
        tiles.append((words["customers"], _compact(customers), f"{out['n_out']:,} assets out", ""))
    elif customers is not None:
        rounded = body["small_customers"] and customers >= SMALL - 0.5
        tiles.append((words["customers"], _public_number(customers, body["small_customers"]), "rounded" if rounded else "", ""))
    if own_tiles:
        tiles = own_tiles
    footer = _esc(footer + "; ".join(body["notes"]) + ". Positions approximate.")
    if view == "public":
        footer += " DRAFT: requires approval before release."

    page = _page(
        title=title, subtitle=subtitle, view=view, stamp=stamp, tiles=[_tile(*t) for t in tiles],
        map_title=body["map_title"], legend=body["legend"], svg=body["svg"], queue_title=body["queue_title"],
        queue=body["queue"], details_title=body["details_title"], details=body["details"], footer=footer,
    )
    data = page.encode("utf-8")
    _write(target, data)
    named = f"{summary}; {target.name}"
    return ok(
        named if len(named) <= 160 else summary[:160],
        path=str(target),
        bytes=len(data),
        view=view,
        counts=counts,
        drawn=body["drawn"],
        more=body["more"],
        unplaced=body["unplaced"] or None,
        areas=body.get("areas"),
        draft=True if view == "public" else None,
        warnings=warnings or None,
    )
