"""Life safety and public health: one rule for every tool.

Every tool that has to know whether a row concerns a danger to people reads it here, so that
extract_signals, cluster_reports, crosscheck_reports, verify_claims, triage, decide, allocate,
query_data and compose_brief agree on the same row.

The rule
- A row's life-safety state is three-valued: 1 (a person may be in danger now), 0 (explicitly not)
  and -1 (unknown). Unknown is protected exactly like 1: it is never dismissed, dropped or demoted
  automatically. Only an explicit "false" (and nothing else saying otherwise) makes a row 0.
- Flags are read with `flag_state`: true / yes / si / 1 are 1, false / no / 0 are 0, missing,
  'unknown' or '?' are -1, and any other value ('possible', 'maybe', a typo) counts as 1, because the
  cautious reading of an unreadable life-safety flag is the only acceptable one.
- A hazard naming one of `schema.LIFE_SAFETY_HAZARDS`, a crosscheck status of
  'unverified_treat_as_live', or danger words in the text can only RAISE the flag, never lower it:
  an explicit false next to 'injury' or 'a man is trapped under a live wire' is life safety, and the
  caller says so with `override_warning`. (crosscheck's 'unverified_life_safety_unknown' status
  says the report was protected because it was unknown: it maps to -1, never to 1.)
- A tier only raises the flag as well (tier 0 -> 1); tiers 1-3 leave a row unknown.

Public health is a second, separate category (`public_health`): a claimed hazard to many people's
health (contaminated water, sewage). It is always held for human review and kept visible, but unlike
life safety it may be refuted, ranked below verified emergencies and rebutted publicly once an
authoritative source refutes it.

String work on the CPU (regular expressions); results are numpy arrays aligned with the frame's rows.
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from numbers import Number
from typing import Any, Sequence

import numpy as np
import pandas as pd

from . import schema

__all__ = [
    "YES", "NO", "MISSING", "FLAG_COLUMNS", "HAZARD_COLUMNS", "PUBLIC_HEALTH_COLUMNS", "LIVE_STATUS", "UNKNOWN_STATUS",
    "LIFE_CUES", "NOT_DANGER", "LifeSafety", "fold", "flag_state", "text_cue", "hazard_is_life_safety", "life_safety",
    "life_safety_state", "override_warning", "public_health",
]

YES = frozenset({"true", "t", "yes", "y", "1", "1.0", "si", "sí", "verdadero", "oui", "wi"})
NO = frozenset({"false", "f", "no", "n", "0", "0.0", "falso", "non"})
MISSING = frozenset({"", "none", "null", "nan", "<na>", "nat", "unknown", "unk", "?", "n/a", "na"})

FLAG_COLUMNS = ("life_safety", "sig_life_safety", "life_safety_status")
HAZARD_COLUMNS = ("hazard", "sig_hazard")
PUBLIC_HEALTH_COLUMNS = ("public_health", "sig_public_health")
LIVE_STATUS = "unverified_treat_as_live"
UNKNOWN_STATUS = "unverified_life_safety_unknown"
_NOT_HAZARD = frozenset({"", "none", "unknown", "nan", "<na>", "null", "nat"})

_LIFE_WORDS = re.compile(
    r"(?:wire|line|cable|pole)s?\s+(?:is\s+|are\s+)?(?:down|sparking|arcing|on\s+fire|on\s+the\s+ground)"
    r"|down(?:ed)?\s+(?:power\s+|electric\w*\s+)?(?:wire|line|cable)"
    r"|\b(?:fire|flames?|smoke|burning|spark(?:s|ing)?|arcing|explosion|exploded|electrocut\w*|shocked|trapped|entrap\w*|pinned"
    r"|oxygen|ventilator|dialysis|life\s+support|medical\s+(?:device|equipment)|carbon\s+monoxide|gas\s+leak"
    r"|unconscious|not\s+breathing"
    r"|cables?\s+ca[ií]dos?|l[ií]neas?\s+ca[ií]das?|incendio|fuego|en\s+llamas|humo|chispas?|quem[aá]nd\w*|explot\w+|explosi[oó]n"
    r"|atrapad[oa]s?|ox[ií]geno|respirador|di[aá]lisis|fuga\s+de\s+gas"
    r"|dife|fil\s+at[eè]|oksij[eè]n)\b",
    re.I,
)
_EXTRA_CUES = (
    r"\b(?:electrocut\w*|no se mueven?|inconsciente|no respira|le cuesta respirar|no puede respirar|desmay\w*"
    r"|herid[oa]s?|quemad[oa]s?|badly burned|got burned|is burned|was burned|severely burned"
    r"|cables? vivos?|cable energizado"
    r"|huele\w*\s+(?:\w+\s+){0,2}a\s+gas|olor\s+(?:\w+\s+){0,2}a\s+gas"
    r"|incubat\w*|incubadora|nebuliza\w*"
    r"|not moving|isn'?t moving|not responding|unresponsive|can'?t breathe|cannot breathe|struggling to breathe"
    r"|passed out|bleeding)\b"
    r"|\b(?:man|woman|guy|kid|kids|child|children|baby|bebe|worker|trabajador|person|persona|someone|alguien|nin[oa]s?"
    r"|hombre|mujer|senor|senora|abuel[oa]|neighbou?r|vecin[oa])\b[^.!?]{0,60}"
    r"\b(?:hurt|injured|burn\w*|trapped|stuck|dying|not moving|herid\w*|quemad\w*|atrapad\w*)\b"
)
_MORE_CUES = (
    r"\b(?:pass(?:es|ed|ing)? out|heart attack|ataque al corazon|infarto|seizures?|convulsi\w+|in labou?r|de parto"
    r"|sangrando|screaming for help|calling for help|pidiendo ayuda|auxilio|socorro"
    r"|smell(?:s|ed|ing)?\s+(?:\w+\s+){0,2}?gas|gas\s+smell\w*"
    r"|(?:live|energi[sz]ed|hot)\s+(?:wire|line|cable)s?"
    r"|(?:cables?|wires?|lines?)\s+(?:en el agua|in (?:the )?water)"
    r"|(?:kids|children|ninos|ninas)\s+(?:inside|adentro|dentro)"
    r"|(?:with|con)\s+(?:people|someone|gente|personas|alguien)\s+(?:inside|adentro|dentro)"
    r"|ventilador mecanico"
    r"|se\s+(?:esta\s+|estan\s+)?quem(?:a|an|o|aron|ando)|(?:esta|estan|sigue|siguen)\s+ardiendo|ardiendo|incendiad[oa]s?"
    r"|no (?:puede|pueden|puedo|podemos) salir|can'?t get out|cannot get out"
    r"|(?:roof|ceiling|building|house|home|wall|bridge|floor|balcony|techo|casa|edificio|pared|puente)s?\s+"
    r"(?:is\s+|are\s+|has\s+|have\s+|just\s+)?(?:collaps\w*|caving in|caved in|giving way|se\s+(?:esta\s+)?(?:cae|cayo|derrumb\w*))"
    r"|(?:patients|residents|people|families|students|pacientes|residentes|gente|familias)\s+(?:are\s+|were\s+)?(?:being\s+)?evacuat\w*"
    r"|(?:hospital|clinic|clinica|nursing home|care home|asilo)s?\b[^.!?;]{0,40}?\b(?:evacu|desaloj)\w*"
    r"|(?:evacu|desaloj)\w*\s+(?:\w+\s+){0,3}?(?:hospital|clinic|clinica|nursing home|care home|asilo|patients|pacientes)"
    r"|faint(?:s|ed|ing)?|fainting"
    r"|(?:basement|house|home|car|sotano)\s+(?:is\s+)?(?:filling|filled|fills)\s+(?:up\s+)?(?:with\s+)?water"
    r"|(?:transformer|pole|wire|line|meter|panel|outlet|transformador|poste|cable)s?[\s,]+(?:\w+[\s,]+){0,4}?(?:is\s+|are\s+)?smok(?:ing|es)"
    r"|(?:wild|brush|bush|grass|forest|scrub|structure|house|apartment|car|vehicle)\s?-?fires?"
    r"|(?:cables?|lineas?|alambres?)\s+(?:electric[oa]s?\s+|de\s+(?:luz|alta\s+tension|corriente)\s+)?ca[ií]d[oa]s?"
    r"|(?:wires?|lines?|cables?|poles?|lineas?|postes?|alambres?)\b[^.!?;]{0,40}?\b(?:on top of|on|onto|across|over|sobre|encima de)\s+"
    r"(?:a|an|the|my|our|his|her|their|un|una|el|la|mi|su|nuestro)\s+(?:car|truck|van|suv|vehicle|bus|coche|carro|auto|camioneta|vehiculo|guagua)s?"
    r"|(?:with|con)\s+(?:(?:a|an|una?|some|unos|unas|dos|two)\s+)?(?:people|someone|somebody|person|gente|personas?|alguien|nin[oa]s?|kids?|family|familia)\s+(?:still\s+|todavia\s+)?(?:inside|adentro|dentro|in it)"
    r"|(?:tirad[oa]s?|acostad[oa]s?|lying|laying)\b[^.!?;]{0,30}?\b(?:debajo|bajo|under|underneath|beneath)\s+(?:del?|de la|de los|the|a|an)?\s*(?:cables?|lineas?|wires?|lines?|postes?|poles?)"
    r"|generador\w*\s+(?:\w+\s+){0,3}?(?:dentro|adentro)|generators?\s+(?:\w+\s+){0,3}?(?:inside|indoors|in the (?:house|garage|living room|kitchen|basement))"
    r"|fil\s+(?:(?:kouran|elektrik|limye)\s+)?(?:(?:yo|la|a)\s+)?(?:ki\s+)?tonbe"
    r")\b"
    r"|\b(?:son|daughter|wife|husband|mom|mother|dad|father|hijo|hija|esposa|esposo|madre|padre"
    r"|uncle|aunt|grandpa|grandma|grandfather|grandmother|brother|sister|tio|tia|abuelo|abuela|papa|mama|hermano|hermana"
    r"|family|familia|man|woman|guy|person|persona|someone|alguien|worker|trabajador|neighbou?r|vecin[oa])\b[^.!?]{0,60}"
    r"\b(?:hurt|injured|trapped|stuck|dying|not moving|passing out|bleeding|herid\w*|atrapad\w*"
    r"|fell (?:off|from|into)|(?:has|had) fallen (?:off|from|into)|se cayo (?:del?|de la|de una)\s+(?:techo|tejado|escalera|arbol|poste)"
    r"|isn'?t answering|not answering|won'?t answer|no responde|no contesta|slumped"
    r"|unresponsive|mare(?:ad[oa]s?|os?)|dizzy|tirad[oa]s?)\b"
)
LIFE_CUES = re.compile(f"(?:{_LIFE_WORDS.pattern})|(?:{_EXTRA_CUES})|(?:{_MORE_CUES})", re.I)

SUBSTANCE_CUES = re.compile(
    r"\b(?:chlorine|ammonia|chemicals?|propane|toxic|hazmat|cloro|amoniaco|quimic\w*)\s+(?:\w+\s+){0,2}"
    r"(?:leak\w*|spill\w*|release\w*|fuga|derrame)\b"
    r"|\b(?:fuga|derrame|escape|leak|spill|release)\s+(?:de\s+|of\s+)?(?:\w+\s+)?(?:cloro|amoniaco|quimic\w*|chlorine|ammonia|chemicals?)\b"
)
_DRINKING_WATER = re.compile(
    r"\b(?:tap water|drinking water|the water supply|water supply|safe to drink|unsafe to drink|(?:do not|don'?t|dont) drink"
    r"|boil (?:water|notice|advisory|order)|agua (?:potable|del grifo|de la llave)|no (?:tomen|beban))\b"
)
_SUBSTANCE_PEOPLE = re.compile(
    r"\b(?:gas|fumes?|vapou?rs?|cloud|smell\w*|odou?r|cough\w*|breath\w*|chok\w*|eyes|burn\w*|evacu\w*|shelter"
    r"|hospitali[sz]ed|hurt|injur\w*|unconscious|dizzy|vomit\w*|humo|olor|tos|respir\w*|refugi\w*"
    r"|sick|ill|illness|throw(?:s|ing)? up|threw up|nause\w*|rash\w*|hospital\w*|ambulances?|emergency room|er"
    r"|collaps\w*|faint\w*|pass(?:es|ed|ing)? out|seizures?|dead|died|dying|deaths?|indoors|stay inside|windows"
    r"|enferm\w*|ambulancia|desmay\w*|mare(?:ad\w*|os?)|muert\w*|ventanas|adentro|desaloj\w*)\b"
)

_NOT_DANGER_MORE = re.compile(
    r"\bpass(?:es|ed|ing)? out\s+(?:free\s+|the\s+|some\s+|bottled\s+|hot\s+)?(?:water|ice|food|flyers?|fliers?|leaflets"
    r"|supplies|meals|bottles|tarps|bags|masks|blankets|sandbags|info\w*|cards|kits|generators?|fuel|mres|batteries"
    r"|coupons|vouchers|snacks|candy)\b"
    r"|\b(?:can'?t|cannot) get out\s+of\s+(?:the\s+|my\s+|our\s+|this\s+)?(?:neighbou?rhood|subdivision|street|road|driveway"
    r"|area|parking lot|town|community|complex)\b"
    r"|\bno (?:puede|pueden|puedo|podemos) salir\s+(?:del|de la|de)\s+(?:barrio|vecindario|colonia|urbanizacion|zona|calle"
    r"|area|pueblo|comunidad)\b"
    r"|\b(?:live|hot)[- ]?lines?\s+(?:crews?|work\w*|numbers?|phone|tools?)\b|\bhot ?line (?:is|at)\b"
    r"|\blabou?r day\b"
    r"|\b(?:kids|children|ninos|ninas)\s+(?:inside|adentro|dentro)\s+(?:are\s+|is\s+|estan\s+)?(?:bored|fine|safe|ok|okay"
    r"|playing|sleeping|watching|waiting|bien|jugando|durmiendo)\b"
    r"|(?:^|(?<=[.!?;,:])|\b(?:and|but|so|or|that|y|o|pero|que)\b)\s*(?:(?:the|my|our|their|this|that|el|la|los|las|mi"
    r"|nuestra?)\s+)?(?:traffic|cars|line|queue|nothing|app|website|site|page|phones?|hotline|call center|power company"
    r"|company|utility|trafico|carros|autos|fila|cola|nada|pagina|@\w+)\s+(?:(?:is|are|was|were|still|esta|estan|sigue"
    r"|siguen)\s+){0,2}(?:not moving|not responding|unresponsive|no se mueven?|no responde)\b"
    r"|\bcall(?:s|ed|ing)?\s+for\s+help\s+with\s+(?:the\s+|our\s+|my\s+|some\s+|a\s+)?(?:clean\s?-?\s?up|debris|trees?"
    r"|branches|limbs|yard\s*work|yard|tarps?|sandbags|roof|paperwork|claims?|forms?|insurance|the move|moving)\b"
    r"|\bfire\s?(?:tv|stick|extinguishers?)\b"
    r"|\b(?:never|do not|don'?t|dont|nunca|no)\s+(?:\w+\s+){0,3}?(?:generators?|generador\w*)\s+(?:\w+\s+){0,3}?(?:inside|indoors|dentro|adentro)\b"
    r"|\b(?:the\s+|la\s+|el\s+)?(?:company|utility|office|hotline|phone|line|empresa|compania|oficina|linea|telefono|nobody|no one|nadie)"
    r"\s+(?:(?:is|are|still|esta|sigue)\s+){0,2}(?:not answering|isn'?t answering|won'?t answer|no contesta\w*|no responde\w*)\b"
)

NOT_DANGER = re.compile(
    r"\bfire (?:stations?|hydrants?|chief|marshal|drills?|sale|pits?|ants?|dept|depts|department|departments|rescue|crews?"
    r"|trucks?|engines?|fighters?|services?|captain|officials?|units?|company)\b|\bfired up\b|\bunder fire\b|\bestacion de bomberos\b"
    r"|\b(?:zone|zona|feeder|circuit|circuito|route|ruta|unit|suite|apt|room|box|lot|number|no\.?)\s*#?\s*(?:911|9-1-1)\b|#\s?911\b"
    r"|\b911 (?:customers|clientes|homes|households|meters|outages|poles|crews)\b"
)

_HAZARD_RX = re.compile(r"(^|_)(" + "|".join(re.escape(h) for h in schema.LIFE_SAFETY_HAZARDS) + r")($|_)")
_SPACES = re.compile(r"\s+")


def _is_missing(value: Any) -> bool:
    if value is None or value is pd.NA or value is pd.NaT:
        return True
    if isinstance(value, float) and math.isnan(value):
        return True
    if isinstance(value, np.floating) and np.isnan(value):
        return True
    return False


def fold(text: Any) -> str:
    """Text for matching: accents dropped (NFKD, combining marks removed), lower-case, whitespace collapsed."""
    if _is_missing(text):
        return ""
    s = unicodedata.normalize("NFKD", str(text))
    s = "".join(ch for ch in s if not unicodedata.combining(ch)).lower()
    return _SPACES.sub(" ", s).strip()


def _series(values: Any) -> pd.Series:
    if isinstance(values, pd.Series):
        return values
    if isinstance(values, (pd.Index, np.ndarray)):
        return pd.Series(values)
    return pd.Series(list(values), dtype=object)


def _one(value: Any) -> tuple[int, bool]:
    """One flag value as (state, unreadable)."""
    if _is_missing(value):
        return -1, False
    if isinstance(value, (bool, np.bool_)):
        return (1 if value else 0), False
    if isinstance(value, Number):
        try:
            f = float(value)  # type: ignore[arg-type]
        except (TypeError, ValueError):
            return 1, True
        if math.isnan(f):
            return -1, False
        return (0 if f == 0 else 1), False
    key = str(value).strip().lower()
    if key in YES:
        return 1, False
    if key in NO:
        return 0, False
    if key in MISSING:
        return -1, False
    return 1, True


def _by_unique(s: pd.Series, fn) -> tuple[np.ndarray, list]:
    """fn applied once per distinct value: (codes, results); code -1 = missing (fn(None))."""
    try:
        codes, uniques = pd.factorize(s, use_na_sentinel=True)
        results = [fn(u) for u in uniques]
    except TypeError:
        results = [fn(v) for v in s.tolist()]
        codes = np.arange(len(s), dtype=np.int64)
    return np.asarray(codes, dtype=np.int64), results


def flag_state(values: Any) -> tuple[np.ndarray, int]:
    """A flag column as (int8 array of 1 true / 0 false / -1 unknown, number of unreadable values).

    numpy bool -> 1/0; pandas boolean NA -> -1; numbers: NaN -1, 0 -> 0, anything else 1; strings
    (stripped, lower-cased): YES -> 1, NO -> 0, MISSING -> -1, any other string -> 1 and counted as
    unreadable (an odd spelling of a life-safety flag is read as true).
    """
    s = _series(values)
    n = len(s)
    if n == 0:
        return np.zeros(0, dtype=np.int8), 0
    dt = s.dtype
    if dt == np.bool_:
        return s.to_numpy(dtype=bool).astype(np.int8), 0
    if isinstance(dt, pd.BooleanDtype) or (pd.api.types.is_numeric_dtype(dt) and not pd.api.types.is_bool_dtype(dt)):
        try:
            f = pd.to_numeric(s, errors="coerce").astype("Float64").to_numpy(dtype=np.float64, na_value=np.nan)
        except (TypeError, ValueError):
            s = s.astype(object)
        else:
            out = np.where(np.isnan(f), -1, np.where(f == 0, 0, 1)).astype(np.int8)
            return out, 0
    if isinstance(dt, pd.CategoricalDtype):
        s = s.astype(object)
    codes, results = _by_unique(s, _one)
    states = np.array([r[0] for r in results] + [-1], dtype=np.int8)
    odd = np.array([r[1] for r in results] + [False], dtype=bool)
    return states[codes], int(odd[codes].sum())


def _columns(df: pd.DataFrame, name: str) -> list[pd.Series]:
    """Every column of df called name (a frame built by concat can repeat a name); [] when absent."""
    if name not in df.columns:
        return []
    got = df[name]
    if isinstance(got, pd.DataFrame):
        return [got.iloc[:, i] for i in range(got.shape[1])]
    return [got]


def _filled(s: pd.Series) -> np.ndarray:
    """True where a cell holds a non-empty value (not missing, not blank text)."""
    codes, results = _by_unique(s, lambda v: not _is_missing(v) and str(v).strip() != "")
    return np.array(list(results) + [False], dtype=bool)[codes]


def _cue(text: Any) -> bool:
    plain = fold(text)
    if not plain:
        return False
    calm = _NOT_DANGER_MORE.sub(" ", NOT_DANGER.sub(" ", plain))
    if LIFE_CUES.search(calm):
        return True
    if SUBSTANCE_CUES.search(calm):
        return not _DRINKING_WATER.search(calm) or bool(_SUBSTANCE_PEOPLE.search(calm))
    return False


def text_cue(texts: Sequence[Any]) -> np.ndarray:
    """True for each text that reports a danger to life: LIFE_CUES on the folded text after NOT_DANGER spans
    ('fire station', '911 customers') and everyday look-alikes ('passing out water', "can't get out of the
    neighborhood", 'live line crews', 'Labor Day') are blanked."""
    s = _series(texts)
    if len(s) == 0:
        return np.zeros(0, dtype=bool)
    codes, results = _by_unique(s, lambda v: False if _is_missing(v) else _cue(v))
    return np.array(list(results) + [False], dtype=bool)[codes]


def _hazard_one(value: Any) -> bool:
    if _is_missing(value):
        return False
    key = re.sub(r"[\s-]+", "_", str(value).strip().lower())
    if key in _NOT_HAZARD:
        return False
    spaced = NOT_DANGER.sub(" ", key.replace("_", " "))
    if _HAZARD_RX.search(re.sub(r"\s+", "_", spaced.strip())):
        return True
    return _cue(spaced)


def hazard_is_life_safety(values: Sequence[Any]) -> np.ndarray:
    """True for each hazard value naming a life-safety hazard: one of schema.LIFE_SAFETY_HAZARDS as whole
    '_'-separated words of the lower_snake_case value ('Wire Down', 'structure-fire'), or danger words in it.
    '', 'none', 'unknown' and missing values are not hazards."""
    s = _series(values)
    if len(s) == 0:
        return np.zeros(0, dtype=bool)
    codes, results = _by_unique(s, _hazard_one)
    return np.array(list(results) + [False], dtype=bool)[codes]


@dataclass(frozen=True, eq=False)
class LifeSafety:
    """The life-safety reading of a table, one entry per row.

    state: int8 1 (life safety) / 0 (explicitly not) / -1 (unknown, protected like 1).
    informed: some column read holds a non-empty value for the row.
    cols: the columns that were read (flag and hazard columns, 'status' when it raised a row, 'tier' when
    it was consulted, '<text_col> (danger words)' when text was scanned).
    unreadable: flag values that were neither true, false nor missing (read as true).
    overridden: rows explicitly false in a flag column that a hazard, status or the text turned into 1.
    by_text: rows that only the text made 1.
    """

    state: np.ndarray
    informed: np.ndarray
    cols: list[str] = field(default_factory=list)
    unreadable: int = 0
    overridden: int = 0
    by_text: int = 0

    @property
    def life(self) -> np.ndarray:
        return self.state == 1

    @property
    def unknown(self) -> np.ndarray:
        return self.state == -1

    @property
    def guarded(self) -> np.ndarray:
        """Rows that may never be dismissed, dropped or demoted automatically (life safety or unknown)."""
        return self.state != 0


def life_safety(df: pd.DataFrame, *, text_col: str | None = None, use_tier: bool = True) -> LifeSafety:
    """The one life-safety rule, applied to every row of df.

    (1) flag columns among life_safety, sig_life_safety, life_safety_status combined per row: any 1 -> 1,
        else any 0 -> 0, else -1;
    (2) hazard / sig_hazard naming a life-safety hazard -> 1;
    (3) status == 'unverified_treat_as_live' -> 1 ('unverified_life_safety_unknown' changes nothing);
    (4) only when use_tier and the table has none of the flag columns: tier 0 -> 1 (tiers 1-3 leave the
        row as it is: a tier never makes a row safe);
    (5) with text_col: danger words in the text -> 1, scanned on every row, so text can raise an explicit false.
    """
    n = len(df)
    any_one = np.zeros(n, dtype=bool)
    any_zero = np.zeros(n, dtype=bool)
    informed = np.zeros(n, dtype=bool)
    cols: list[str] = []
    unreadable = 0
    flag_cols = [c for c in FLAG_COLUMNS if c in df.columns]
    for col in flag_cols:
        for s in _columns(df, col):
            st, odd = flag_state(s)
            any_one |= st == 1
            any_zero |= st == 0
            informed |= _filled(s)
            unreadable += odd
        cols.append(col)
    state = np.where(any_one, 1, np.where(any_zero, 0, -1)).astype(np.int8)
    explicit_false = state == 0
    for col in HAZARD_COLUMNS:
        for s in _columns(df, col):
            state[hazard_is_life_safety(s)] = 1
            informed |= _filled(s)
        if col in df.columns:
            cols.append(col)
    raised_by_status = False
    for status in _columns(df, "status"):
        codes, results = _by_unique(status, lambda v: (not _is_missing(v)) and str(v).strip().lower() == LIVE_STATUS)
        live = np.array(list(results) + [False], dtype=bool)[codes]
        informed |= _filled(status)
        if live.any():
            state[live] = 1
            raised_by_status = True
    if raised_by_status:
        cols.append("status")
    if use_tier and not flag_cols and "tier" in df.columns:
        for s in _columns(df, "tier"):
            try:
                tier = pd.to_numeric(s, errors="coerce").astype("Float64").to_numpy(dtype=np.float64, na_value=np.nan)
            except (TypeError, ValueError):
                tier = np.full(n, np.nan)
            state[(tier == 0) & (state == -1)] = 1
            informed |= ~np.isnan(tier)
        cols.append("tier")
    by_text = 0
    if text_col and text_col in df.columns:
        before = state.copy()
        hit = np.zeros(n, dtype=bool)
        for s in _columns(df, text_col):
            hit |= text_cue(s)
            informed |= _filled(s)
        state[hit] = 1
        by_text = int((hit & (before != 1)).sum())
        cols.append(f"{text_col} (danger words)")
    overridden = int((explicit_false & (state == 1)).sum())
    return LifeSafety(state=state, informed=informed, cols=cols, unreadable=unreadable, overridden=overridden, by_text=by_text)


def life_safety_state(df: pd.DataFrame) -> tuple[np.ndarray, list[str]]:
    """(state, cols) of `life_safety(df)` without a text scan: a shorthand for callers that need only the state."""
    ls = life_safety(df)
    return ls.state, ls.cols


def override_warning(ls: LifeSafety) -> str | None:
    """The warning every tool adds when a hazard, status or danger words overrode an explicit false flag."""
    if not ls.overridden:
        return None
    return f"{ls.overridden} rows flagged life_safety=false name a life-safety hazard or danger words: treated as life-safety"


def public_health(df: pd.DataFrame) -> np.ndarray:
    """int8 1 / 0 / -1 per row from the public_health and sig_public_health columns (true > false > unknown;
    all -1 when neither column exists).

    Public health means a claimed hazard to many people's health (contaminated water, sewage): always held
    for human review and kept visible, but unlike life safety it may be refuted, ranked below verified
    emergencies and rebutted publicly once an authoritative source refutes it.
    """
    n = len(df)
    any_one = np.zeros(n, dtype=bool)
    any_zero = np.zeros(n, dtype=bool)
    for col in PUBLIC_HEALTH_COLUMNS:
        for s in _columns(df, col):
            st, _ = flag_state(s)
            any_one |= st == 1
            any_zero |= st == 0
    return np.where(any_one, 1, np.where(any_zero, 0, -1)).astype(np.int8)
