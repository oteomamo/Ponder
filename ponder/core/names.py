"""Real utility names, kept out of synthetic data.

Synthetic scenarios must use a fictional utility ('Sunshine Power'). `real_company` recognises the name
of a real power company however it is spelt ('Duk3 Energy', 'D u k e Energy', 'F.P.L.', 'Florida Power and
Light', Cyrillic or full-width look-alike letters), so generate_scenario can refuse it, and
`find_real_names` finds such names inside free text (tool descriptions, pack texts). The list is fixed in
code, not a pack: it is a guard, not a policy. CPU string work.
"""

from __future__ import annotations

import re
import unicodedata

__all__ = ["REAL_UTILITIES", "FICTIONAL_UTILITIES", "real_company", "find_real_names", "fictional_utility"]

FICTIONAL_UTILITIES: tuple[str, ...] = (
    "Sunshine Power", "Brightwater Electric", "Brightwater Utilities", "Bayline Energy", "Heron Point Electric",
    "Mangrove Light and Power", "Seabreeze Electric", "Pinemont Water", "Coral Bay Energy", "Kestrel Grid",
    "Saltmarsh Electric", "Pelican Reach Power", "Driftwood Energy", "Lumen Cove Power", "Cypress Hollow Electric",
    "Marigold Power", "Sunfield Light", "Energía de Brisamar",
)

REAL_UTILITIES: tuple[str, ...] = (
    "Florida Power & Light", "Florida Power and Light", "FPL", "NextEra", "NextEra Energy", "Duke Energy",
    "Duke Energy Florida", "Tampa Electric", "TECO", "JEA", "Con Edison", "ConEd", "Consolidated Edison", "Entergy",
    "Pacific Gas and Electric", "PG&E", "PGE", "Gulf Power", "Lee County Electric Cooperative", "LCEC",
    "City of Tallahassee Utilities", "Southern California Edison", "SCE", "SDG&E", "San Diego Gas & Electric",
    "Southern Company", "Georgia Power", "Alabama Power", "Mississippi Power", "Dominion Energy", "Xcel Energy",
    "Commonwealth Edison", "ComEd", "PSEG", "National Grid", "Eversource", "American Electric Power", "AEP", "Exelon",
    "PECO", "PPL", "FirstEnergy", "Ameren", "Evergy", "CenterPoint", "Oncor", "Pepco", "BGE", "Austin Energy", "LADWP",
    "Orlando Utilities Commission", "OUC", "Seminole Electric", "Clay Electric", "Talquin Electric",
    "Withlacoochee River Electric", "Florida Public Utilities", "Kissimmee Utility Authority", "Hydro-Quebec",
    "Hydro One", "BC Hydro", "Iberdrola", "EDF", "Enel", "E.ON", "RWE", "Vattenfall", "TEPCO", "Eskom",
    "Florida Power", "Florida Power Corporation", "Florida Power Corp", "Progress Energy", "Progress Energy Florida",
    "Duke Power", "Duke", "Tokyo Electric Power", "Tokyo Electric Power Company",
    "Hawaiian Electric", "Puget Sound Energy", "Ontario Hydro", "Avista", "PacifiCorp", "Portland General Electric",
    "Idaho Power", "NV Energy", "Arizona Public Service", "Salt River Project", "Tennessee Valley Authority",
    "Bonneville Power Administration", "CPS Energy", "Sacramento Municipal Utility District", "SMUD",
    "Seattle City Light", "Duquesne Light", "DTE Energy", "Consumers Energy", "WEC Energy", "Alliant Energy",
    "MidAmerican Energy", "Rocky Mountain Power", "El Paso Electric", "Cleco", "Oklahoma Gas and Electric", "OG&E",
    "Tucson Electric Power", "Green Mountain Power", "Central Maine Power", "Avangrid", "Emera", "Nova Scotia Power",
    "Manitoba Hydro", "SaskPower", "Toronto Hydro", "ENMAX", "EPCOR", "Ausgrid", "Origin Energy", "AGL Energy",
    "Endesa", "Engie", "Uniper", "EnBW", "Orsted", "Fortum", "Centrica", "British Gas", "Scottish Power",
    "Octopus Energy", "KEPCO", "Kansai Electric", "Chubu Electric", "CLP Power", "Edison International", "Sempra",
    "NiSource", "Black Hills Energy", "Otter Tail Power", "Lakeland Electric", "Gainesville Regional Utilities",
    "Keys Energy Services", "Florida Municipal Power Agency", "Peace River Electric", "Sumter Electric",
    "Niagara Mohawk", "HECO", "PREPA", "LUMA Energy", "Alectra", "FortisBC", "Fortis", "ATCO", "NB Power",
    "Energie NB", "Maritime Electric", "Ergon Energy", "Energex", "Mercury Energy", "Meralco", "Tenaga Nasional",
    "Naturgy", "Santee Cooper", "Unitil", "Liberty Utilities", "Northern States Power", "Penelec", "Delmarva Power",
    "Pedernales Electric", "Chugach Electric", "Golden Valley Electric", "Big Rivers Electric", "Reedy Creek Energy",
    "Jersey Central Power & Light", "JCP&L", "Appalachian Power", "Monongahela Power", "West Penn Power",
    "Southwestern Public Service", "Public Service Company of Colorado", "Lower Colorado River Authority", "LCRA",
    "Palmetto Electric Cooperative", "Gulf Coast Electric Cooperative", "Glades Electric", "Okefenoke Rural Electric",
    "Choctawhatchee Electric", "Homestead Energy Services", "Ohio Edison", "Toledo Edison", "Atlantic City Electric",
)

_PLACE_TEXT = """
alabama alabamian alaska alaskan arizona arizonan arkansas arkansan california californian colorado coloradan
connecticut delaware florida floridian georgia hawaii hawaiian idaho idahoan illinois indiana hoosier iowa iowan
kansas kansan kentucky kentuckian louisiana louisianan maine maryland massachusetts michigan michigander minnesota
minnesotan mississippi mississippian missouri missourian montana montanan nebraska nebraskan nevada nevadan
new_hampshire new_jersey new_mexico new_york north_carolina north_dakota ohio ohioan oklahoma oklahoman oregon
oregonian pennsylvania pennsylvanian rhode_island south_carolina south_dakota tennessee tennessean texas texan utah
vermont virginia virginian washington washingtonian west_virginia wisconsin wyoming puerto_rico guam
ontario ontarian quebec quebecois british_columbia alberta albertan manitoba saskatchewan nova_scotia new_brunswick
newfoundland labrador prince_edward_island yukon nunavut
puget_sound new_england pacific_northwest tennessee_valley rocky_mountain great_lakes chesapeake bonneville
hudson_valley long_island salt_river peace_river
los_angeles chicago houston phoenix philadelphia san_antonio san_diego dallas san_jose austin jacksonville
fort_worth columbus charlotte san_francisco indianapolis seattle denver boston el_paso nashville detroit portland
memphis louisville baltimore milwaukee albuquerque tucson fresno sacramento kansas_city atlanta miami omaha raleigh
cleveland tulsa oakland minneapolis tampa orlando pittsburgh cincinnati st_louis new_orleans honolulu anchorage
toronto montreal vancouver calgary edmonton ottawa winnipeg tallahassee gainesville lakeland kissimmee pensacola
sarasota fort_myers clearwater st_petersburg daytona ocala key_west vero_beach fort_lauderdale palm_beach
america american mexico mexican canada canadian britain british england english scotland scottish wales welsh
ireland irish france french germany german spain spanish italy italian portugal japan japanese tokyo kansai korea
korean china chinese india indian australia australian brazil chile peru argentina colombia netherlands dutch
belgium sweden swedish norway norwegian denmark danish finland finnish poland russia ukraine egypt nigeria kenya
south_africa israel saudi philippines indonesia vietnam thailand malaysia singapore hong_kong taiwan new_zealand
cuba jamaica bahamas bermuda haiti
jersey appalachia appalachian atlantic_city delmarva niagara rochester penn kauai maui oahu
monongahela pedernales santee suwannee chattahoochee potomac susquehanna shenandoah savannah brazos sabine
okefenokee okefenoke choctawhatchee everglades
alachua baker bradford brevard broward calhoun citrus clay collier columbia desoto dixie duval escambia flagler
franklin gadsden gilchrist glades hamilton hardee hendry hernando highlands hillsborough holmes indian_river jackson
jefferson lafayette lee leon levy liberty madison manatee marion martin miami_dade monroe nassau okaloosa okeechobee
orange osceola pasco pinellas polk putnam st_johns st_lucie santa_rosa seminole sumter taylor volusia wakulla walton
fort_pierce port_st_lucie homestead bartow leesburg winter_park winter_haven new_smyrna new_smyrna_beach naples
bradenton cape_coral hialeah hollywood boca_raton delray jupiter stuart melbourne titusville cocoa deland sanford
panama_city destin apalachicola crestview marianna lake_city st_augustine palm_coast punta_gorda port_charlotte
arlington lexington stockton henderson newark buffalo lincoln plano irvine durham chandler laredo lubbock reno
glendale norfolk scottsdale fremont boise richmond spokane birmingham des_moines modesto fayetteville tacoma
montgomery shreveport yonkers akron toledo huntington little_rock augusta amarillo mobile grand_rapids salt_lake
knoxville worcester providence chattanooga brownsville las_vegas springfield hartford charleston savannah wilmington
"""
_PLACES: frozenset[str] = frozenset(w.replace("_", "") for w in _PLACE_TEXT.split())
_PLACE_WORDS: dict[str, str] = {w.replace("_", ""): w.replace("_", " ").title() for w in _PLACE_TEXT.split()}
_UTILITY_WORDS = frozenset(
    "electric electrical electricity energy power hydro gas light lighting edison utilities utility grid water "
    "cooperative coop publicservice authority".split()
)
_CIVIC_WORDS = frozenset("county parish municipal borough township".split())

_LOOKALIKE = {"0": "o", "1": "l", "3": "e", "4": "a", "5": "s", "7": "t", "$": "s", "@": "a"}
_LOOKALIKE.update({
    "а": "a", "в": "b", "е": "e", "ё": "e", "і": "i", "ј": "j", "к": "k", "м": "m", "н": "h", "о": "o", "р": "p",
    "с": "c", "т": "t", "у": "y", "х": "x", "ѕ": "s", "ԁ": "d", "һ": "h", "ԛ": "q", "ԝ": "w",
})
_LOOKALIKE.update({
    "α": "a", "β": "b", "ε": "e", "η": "n", "ι": "i", "κ": "k", "ν": "v", "ο": "o", "ρ": "p", "τ": "t", "υ": "u", "χ": "x",
})
_SWAPS = str.maketrans(_LOOKALIKE)
_SWAPS_I = str.maketrans({**_LOOKALIKE, "1": "i"})
_SWAPS_PLAIN = str.maketrans({k: v for k, v in _LOOKALIKE.items() if k not in "$@"})
_DROP = frozenset("the inc co corp company llc plc utility utilities cooperative coop".split())
_NON_ALNUM = re.compile(r"[^a-z0-9]+")
_EXACT_ONLY = frozenset({"southern"})


def _fold(name: str) -> str:
    s = unicodedata.normalize("NFKD", str(name))
    return "".join(ch for ch in s if not unicodedata.combining(ch)).casefold().replace("&", " and ")


def _split(folded: str, table: dict, keep_all: bool = False) -> list[str]:
    """Tokens of a folded name after look-alike swaps; a run of single letters is joined ('f p l' -> 'fpl').
    Corporate words (_DROP) are removed unless keep_all."""
    raw = [t for t in _NON_ALNUM.split(folded.translate(table)) if t]
    out: list[str] = []
    run = ""
    for t in raw:
        if len(t) == 1 and t.isalpha():
            run += t
            continue
        if run:
            out.append(run)
            run = ""
        out.append(t)
    if run:
        out.append(run)
    return out if keep_all else [t for t in out if t not in _DROP]


def _tokens(name: str) -> list[str]:
    return _split(_fold(name), _SWAPS)


def _key(name: str) -> str:
    """Accent-free, case-folded, look-alike characters swapped, corporate words and punctuation removed."""
    return "".join(_tokens(name))


_ENTRIES: tuple[tuple[str, str], ...] = tuple((e, _key(e)) for e in REAL_UTILITIES)
_BY_KEY: dict[str, str] = {}
for _entry, _k in _ENTRIES:
    _BY_KEY.setdefault(_k, _entry)
_LONG = tuple(sorted(((k, e) for e, k in _ENTRIES if len(k) >= 6 and k not in _EXACT_ONLY), key=lambda p: (-len(p[0]), p[0])))
_SHORT: dict[str, str] = {}
for _entry, _k in _ENTRIES:
    if 2 <= len(_k) <= 5 and _k.isalpha():
        _SHORT.setdefault(_k, _entry)


def _match(name: str, *, in_text: bool = False, short: bool = True) -> str | None:
    """The entry a name matches. in_text: a long entry must start at a word of the name ('came rental' is
    not 'Ameren'). short=False: short entries (2-5 letters) are not matched at all."""
    folded = _fold(name)
    variants = [_split(folded, _SWAPS)]
    if "1" in folded:
        variants.append(_split(folded, _SWAPS_I))
    if "@" in folded or "$" in folded:
        variants.append(_split(folded, _SWAPS_PLAIN))
    for toks in variants:
        key = "".join(toks)
        if not key:
            continue
        if key in _BY_KEY and (short or key not in _SHORT):
            return _BY_KEY[key]
        starts = {0}
        pos = 0
        for t in toks:
            pos += len(t)
            starts.add(pos)
        for k, entry in _LONG:
            at = key.find(k)
            while at >= 0:
                if not in_text or at in starts:
                    return entry
                at = key.find(k, at + 1)
        if short:
            for t in toks:
                if t in _SHORT:
                    return _SHORT[t]
    return None


_LONG_PLACES = tuple(sorted((p for p in _PLACES if len(p) >= 6), key=lambda p: (-len(p), p)))
_SHORT_PLACES = tuple(sorted((p for p in _PLACES if 4 <= len(p) <= 5), key=lambda p: (-len(p), p)))
_CAMEL = re.compile(r"(?<=[a-z])(?=[A-Z])")


def _place_utility(name: str) -> str | None:
    """'<real place> <utility word>' (in any order, joined or spelt with look-alikes), or a local-government
    utility ('<X> County Electric', 'City of <X> Utilities'): a description of what matched, else None.
    A capital after a small letter starts a word ('OhioEdison' is 'Ohio Edison'), and a short place (4-5
    letters) run together with a utility word counts when the two make up the whole name ('IOWAENERGY')."""
    folded = _fold(_CAMEL.sub(" ", str(name)))
    variants = [_split(folded, _SWAPS, keep_all=True)]
    if "1" in folded:
        variants.append(_split(folded, _SWAPS_I, keep_all=True))
    if "@" in folded or "$" in folded:
        variants.append(_split(folded, _SWAPS_PLAIN, keep_all=True))
    for toks in variants:
        if not toks:
            continue
        key = "".join(toks)
        words = [u for u in _UTILITY_WORDS if u in key]
        if not words:
            continue
        word = max(words, key=lambda u: (len(u), u))
        for i in range(len(toks)):
            for n in (3, 2, 1):
                gram = "".join(toks[i : i + n])
                if len(toks[i : i + n]) == n and gram in _PLACES and gram != word:
                    return f"real place '{_PLACE_WORDS[gram]}' with '{word}'"
        for place in _LONG_PLACES:
            at = key.find(place)
            if at < 0:
                continue
            rest = key[:at] + " " + key[at + len(place):]
            hit = next((u for u in sorted(_UTILITY_WORDS, key=lambda u: (-len(u), u)) if u in rest), None)
            if hit:
                return f"real place '{_PLACE_WORDS[place]}' with '{hit}'"
        for place in _SHORT_PLACES:
            if key.startswith(place):
                rest = key[len(place):]
            elif key.endswith(place):
                rest = key[: len(key) - len(place)]
            else:
                continue
            if rest in _UTILITY_WORDS or any(rest == u + v for u in _UTILITY_WORDS for v in _DROP | _UTILITY_WORDS):
                return f"real place '{_PLACE_WORDS[place]}' with '{rest}'"
        civic = next((t for t in toks if t in _CIVIC_WORDS), None)
        if civic is None and "cityof" in key:
            civic = "city of"
        if civic is not None:
            return f"local-government utility ('{civic}' with '{word}')"
    return None


def real_company(name: str) -> str | None:
    """The real utility a name refers to, or None.

    Matches when the normalised name equals an entry, contains an entry of 6 or more characters
    ('Duke Energy Florida Inc' contains 'Duke Energy'), or one of its words is a short entry (FPL, TECO, JEA).
    Look-alike characters are read as the letters they imitate ('Duk3', 'C0n Ed1son', Cyrillic 'е'), and a
    run of single letters as one word ('F P L', 'F.P.L.'). A name not on the list is still refused when it is
    built the way real utilities are named: a real place and a utility word ('Hawaiian Electric', 'Ontario
    Hydro', 'Puget Sound Energy'), or a county / city-of utility; the result then says what matched.
    """
    if name is None:
        return None
    return _match(str(name)) or _place_utility(str(name))


def find_real_names(text: str, max_words: int = 5) -> list[str]:
    """Every real utility named in text: each run of 1..max_words words is checked like real_company, except
    that a long name must start at a word ('they came rental trucks' is not 'Ameren') and a short entry
    (FPL, PPL, E.ON) is not matched by words written all in lower case ('ppl' is slang, 'an eon' a word).
    Entries are listed once, in the order they first appear. A shorter entry found only inside a longer one
    ('Duke' inside 'Duke Energy') is not listed separately."""
    words = str(text or "").split()
    width = max(1, int(max_words))
    hits: dict[tuple[int, int], str] = {}
    for i in range(len(words)):
        for n in range(1, width + 1):
            if i + n > len(words):
                break
            gram = " ".join(words[i : i + n])
            hit = _match(gram, in_text=True, short=gram != gram.lower())
            if hit is not None:
                hits[(i, n)] = hit
    spans = [
        (i, n, e) for (i, n), e in hits.items()
        if hits.get((i, n - 1)) != e and hits.get((i + 1, n - 1)) != e
    ]
    keys = {e: _key(e) for _, _, e in spans}
    kept = [
        (i, n, e) for i, n, e in spans
        if not any(
            e2 != e and i2 <= i and i + n <= i2 + n2 and keys[e] in keys[e2]
            for i2, n2, e2 in spans
        )
    ]
    found: dict[str, None] = {}
    for _, _, e in sorted(kept, key=lambda s: (s[0], -s[1])):
        found.setdefault(e, None)
    return list(found)


def _plain(name: str) -> str:
    return " ".join(_fold(name).split())


_FICTIONAL: dict[str, str] = {_plain(n): n for n in FICTIONAL_UTILITIES}


def fictional_utility(name: object) -> str | None:
    """The built-in fictional utility a name spells (case, accents kept, extra spaces ignored), or None.

    fictional_utility('brightwater  electric') == 'Brightwater Electric'; fictional_utility('TXU Energy') is None."""
    if not isinstance(name, str):
        return None
    return _FICTIONAL.get(_plain(name))
