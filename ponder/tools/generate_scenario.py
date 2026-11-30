"""generate_scenario: a synthetic, linked, labelled extreme-event world for testing every other tool.

Nothing here is real: the utility, places, accounts and events are invented. Random numbers come from
numpy.random.default_rng(seed) on the CPU and are then moved to the compute device, where the vector maths
runs (asset layout, storm wind field over assets x times, outage propagation down the asset tree, feeder
load, GPS jitter, nearest-asset joins). Results of device maths are rounded before any decision is taken on
them, so a seed gives the same tables on CPU and GPU. Text, ids, hashing and signing are CPU string work.

Truth labels are placed against the simulated power state, never assumed: a spoofed point is one whose readings
really differ from the clean feed, and a stale, misattributed or fabricated report names a street that has power
when it is posted. Numbers quoted in story cases and official statements are read from the generated tables.
"""

from __future__ import annotations

import base64
import hashlib
import math
import re
import unicodedata
from dataclasses import dataclass, field
from functools import cached_property
from typing import Annotated, Any, Literal

import numpy as np
import pandas as pd
import torch
from pydantic import Field

from ..core import ToolFail, device, geo, get_store, iso, ok, parse_time, pct, save, signing, tool
from ..core.names import FICTIONAL_UTILITIES, fictional_utility, real_company
from ..core.packs import available

KINDS = ("hurricane_misinfo", "spoofed_sensors", "hazard_flood", "deepfake_comms", "all")
PREFIX = {"hurricane_misinfo": "storm", "spoofed_sensors": "cyber", "hazard_flood": "hazard", "deepfake_comms": "comms", "all": "world"}
SIZES: dict[str, dict[str, int]] = {
    "small": dict(sub=2, fdr=3, lat=5, tx=4, facilities=12, crews=8, stations=6, staging=1, incidents=18, social=60, amplifiers=4, bad=3, burst=40, viral=60),
    "medium": dict(sub=4, fdr=5, lat=8, tx=6, facilities=25, crews=20, stations=12, staging=2, incidents=80, social=200, amplifiers=5, bad=5, burst=80, viral=200),
    "large": dict(sub=8, fdr=8, lat=12, tx=8, facilities=60, crews=40, stations=24, staging=3, incidents=320, social=600, amplifiers=6, bad=8, burst=160, viral=600),
}
EXTRA_COLUMNS = {"truth": ("start", "end"), "weather": ("temp_f",)}

LAT0, LAT1, LON0, LON1 = 26.50, 26.95, -82.00, -81.65
KM_LAT, KM_LON = 110.574, 111.320
LOCAL_OFFSET_H = -5

RMW_KM, VMAX_START, VMAX_END, SPEED_KMH, GUST_FACTOR, DECAY = 30.0, 150.0, 110.0, 25.0, 1.3, 0.6
FRAG_FLOOR, FRAG_STEEP = 50.0, 0.5
FALSE_SHARE_AT_DEFAULT, DEFAULT_NOISE, FALSE_SHARE_MAX = 0.25, 0.2, 0.6
PLAYBOOKS = {
    "hurricane_misinfo": "false and recycled storm damage reports during a hurricane",
    "spoofed_sensors": "spoofed SCADA readings and fabricated smart meter last-gasp events",
    "hazard_flood": "a flood of duplicate hazard reports hiding a life-safety call",
    "deepfake_comms": "a fake executive video and scam messages imitating the utility",
}
END_PAD = 5.0
GRID_S = 300.0

HAZARDS = ("wire_down", "pole_broken", "transformer_failure", "tree_on_line", "flooding", "fire", "outage")
LIFE_SAFETY = ("wire_down", "fire")
ASSET_SHARE = (0.6, 0.3, 0.1)
STORM_MIX = (
    np.array([0.20, 0.05, 0.45, 0.15, 0.07, 0.08, 0.00]),
    np.array([0.30, 0.25, 0.00, 0.35, 0.05, 0.05, 0.00]),
    np.array([0.20, 0.40, 0.00, 0.30, 0.00, 0.00, 0.10]),
)
FLOOD_MIX = np.array([0.50, 0.12, 0.00, 0.12, 0.06, 0.20, 0.00])
HEAT_MIX = np.array([0.00, 0.00, 0.60, 0.00, 0.00, 0.10, 0.30])

SKILLS = ("line", "tree", "assessor", "wire_guard")
SKILL_SHARE = (0.50, 0.20, 0.15, 0.15)
FACILITIES = {
    "hospital": ("Hospital", 1, 0.05),
    "911_center": ("911 Center", 1, 0.00),
    "police": ("Police Station", 2, 0.10),
    "fire": ("Fire Station", 2, 0.10),
    "water_treatment": ("Water Treatment Plant", 1, 0.05),
    "nursing_home": ("Nursing Home", 1, 0.20),
    "school": ("Elementary School", 3, 0.30),
    "shelter": ("Storm Shelter", 2, 0.20),
}
AREAS = ("Alder Grove", "Brightwater", "Cedar Hollow", "Driftwood", "Egret Marsh", "Foxtail", "Gull Harbor", "Hammock Bend")
STREETS = (
    "Hibiscus", "Jacaranda", "Mango", "Coconut", "Banyan", "Sea Grape", "Oleander", "Magnolia", "Cypress", "Palmetto",
    "Heron", "Ibis", "Pelican", "Osprey", "Sandpiper", "Egret", "Dolphin", "Manatee", "Tarpon", "Snook", "Marlin",
    "Conch", "Coral", "Driftwood", "Seashell", "Lighthouse", "Harbor", "Bayshore", "Gulfview", "Sunset", "Sunrise",
    "Tradewind", "Breeze", "Orchid", "Jasmine", "Gardenia", "Poinciana", "Bougainvillea", "Citrus", "Tangerine",
    "Key Lime", "Kumquat", "Loquat", "Guava", "Papaya", "Starfish", "Sand Dollar", "Pinecone",
)
SUFFIXES = ("St", "Ave", "Rd", "Dr", "Ln", "Ct", "Way", "Blvd", "Ter", "Pl", "Cir", "Trl", "Loop", "Pkwy", "Run", "Path")
MONTHS = ("Jan", "Feb", "Mar", "Apr", "May", "Jun", "Jul", "Aug", "Sep", "Oct", "Nov", "Dec")

STYPES = np.array(["social", "customer_call", "911", "crew", "media"], dtype=object)
MIX_STD = np.array([0.55, 0.25, 0.10, 0.05, 0.05])
MIX_LS = np.array([0.45, 0.20, 0.25, 0.05, 0.05])
MIX_BURST = np.array([0.60, 0.30, 0.05, 0.00, 0.05])
DELAY_MED = np.array([360.0, 480.0, 180.0, 2700.0, 1800.0])
DELAY_SIG = np.array([0.9, 0.8, 0.6, 0.4, 0.5])
LAG = {"social": (30, 300), "customer_call": (0, 120), "911": (60, 480), "crew": (5, 60), "media": (300, 900)}
JITTER_KM = {"social": (0.03, 0.30), "customer_call": (0.01, 0.05), "911": (0.03, 0.07), "crew": (0.0, 0.015), "media": (0.1, 0.5)}
NO_GPS = {"social": 0.30, "media": 0.30}
SPANISH_SHARE = 0.14
PHOTO = {"social": 0.20, "media": 0.60, "crew": 0.50}
BASE_RATE = {"crew": 0.95, "911": 0.88, "media": 0.82, "customer_call": 0.78, "social": 0.62}
BAD_RATE, AMPLIFIER_RATE = 0.12, 0.40
FALSE_MIX = (("fabricated", 0.22), ("coordinated", 0.22), ("exaggerated", 0.16), ("misattributed", 0.14), ("fake_etr", 0.14), ("stale", 0.12))
OUTLETS = ("Tidewatch News", "Mangrove Ledger", "Sandbar Radio 101")
HANDLE_A = ("gulf", "sunny", "storm", "palm", "beach", "island", "bay", "coastal", "mango", "tide", "reef", "salty", "citrus", "gator", "heron", "sandy", "breezy", "tropic", "lagoon", "marsh")
HANDLE_B = ("girl", "guy", "mom", "dad", "life", "fan", "rider", "walker", "watcher", "chaser", "local", "native", "gal", "dude", "grandma", "runner", "fisher", "surfer", "cook", "nurse")
TAGS_STORM = ("", "", "", "#poweroutage", "#storm", "#hurricane", "#nopower")
TAGS_HEAT = ("", "", "", "#poweroutage", "#heatwave", "#blackout", "#nopower")
SLANG = {"please": "pls", "because": "bc", "people": "ppl", "you": "u", "your": "ur", "about": "abt", "without": "w/o", "though": "tho", "someone": "some1"}

TEXT: dict[str, dict[str, tuple[str, ...]]] = {
    "wire_down": {
        "social": (
            "power line down across {street}, still sparking. stay away!! {tag}",
            "Live wire laying in the road on {street} near {area}. {handle} please send someone",
            "theres a wire down in my front yard on {street} and its buzzing. scary",
            "Downed line on {street} just missed my neighbors truck. nobody go near it",
            "wires hanging low over {street}, one is on the ground arcing {tag}",
            "can someone tell {handle} there is a line down on {street}?? kids walk here",
        ),
        "customer_call": (
            "Caller reports power line down across driveway on {street}. Line is sparking. Advised to stay 35 ft back.",
            "Customer on {street} says a wire is on the ground touching a metal fence. Unsure if energized.",
        ),
        "911": (
            "WIRES DOWN {street} / ARCING IN ROADWAY / CALLER ADV VEHICLES DRIVING AROUND IT",
            "Caller reports live power line down on {street}, blocking the road, smoke coming from the line.",
        ),
        "crew": ("On site {asset}: primary conductor down and energized on {street}. Wire guard needed until line crew arrives.",),
        "media": ("Viewer video shows a downed power line sparking on {street} in {area}.",),
        "es": (
            "cable de luz caido en {street}, esta echando chispas. no se acerquen!",
            "Hay un cable electrico en el suelo en {street} cerca de {area}, muy peligroso {tag}",
            "Llamo para reportar un cable caido en mi patio en {street}, esta haciendo ruido.",
        ),
    },
    "pole_broken": {
        "social": (
            "pole snapped in half on {street}, lines draped over the road {tag}",
            "Utility pole is leaning hard over {street}, looks like it could go any second",
            "the wind just took out a power pole on {street} in {area}. loud crack then dark",
            "broken pole blocking {street}, cant get out of the neighborhood. {handle}",
            "Pole down behind the houses on {street}, transformer still attached to it",
            "{street} is a mess, at least one pole broken at the base and wires everywhere",
        ),
        "customer_call": (
            "Caller reports a broken utility pole on {street}, top half hanging by the wires. Power out at residence.",
            "Customer states pole in back easement on {street} snapped during a gust. No fire seen.",
        ),
        "911": (
            "POLE DOWN ACROSS {street} / ROAD BLOCKED / LINES ON GROUND / NO INJ REPORTED",
            "Caller reports a utility pole fell onto the roadway on {street}, wires down with it.",
        ),
        "crew": ("Assessed {asset}: pole broken at base on {street}, span down. Needs pole set, about 4 hours.",),
        "media": ("A snapped utility pole is blocking {street} in {area}, residents say.",),
        "es": (
            "se partio un poste de luz en {street}, los cables estan sobre la calle",
            "Poste caido en {street} cerca de {area}, no hay paso {tag}",
            "Reporto un poste roto detras de mi casa en {street}, estamos sin luz.",
        ),
    },
    "transformer_failure": {
        "social": (
            "transformer just blew on {street}. huge bang, green flash, now everything is dark {tag}",
            "loud boom and the whole block on {street} lost power. pretty sure it was the transformer",
            "Transformer on the pole outside my house on {street} is leaking oil and humming weird",
            "that green flash over {area} was the transformer on {street}. lights out since",
            "heard 3 pops then power out on {street}. {handle} the transformer is toast",
            "our transformer on {street} blew again. second time this year smh",
        ),
        "customer_call": (
            "Caller heard a loud bang from the transformer on {street}, power out for caller and neighbors.",
            "Customer on {street} reports transformer smoking briefly, then outage. No flames now.",
        ),
        "911": (
            "CALLER ADV TRANSFORMER EXPLODED {street} / NO FIRE VISIBLE / POWER OUT IN AREA",
            "Caller reports a loud explosion from a pole transformer on {street}, no injuries.",
        ),
        "crew": ("Checked {asset}: transformer failed, fuse blown, oil on ground. Needs replacement unit.",),
        "media": ("Residents on {street} in {area} report a loud bang and a flash before losing power.",),
        "es": (
            "exploto el transformador en {street}, se fue la luz en toda la cuadra",
            "Se escucho una explosion fuerte y un destello verde en {street}. sin luz desde entonces {tag}",
            "Llamo porque el transformador de {street} hizo un ruido fuerte y nos quedamos sin luz.",
        ),
    },
    "tree_on_line": {
        "social": (
            "big oak came down on the power lines on {street}. lines are sagging to the ground {tag}",
            "tree leaning on the wires on {street}, branches smoking a little",
            "Huge limb fell on the line behind {street}, power flickered then died",
            "palm tree across the lines on {street} in {area}. {handle} you need a tree crew",
            "a tree took the lines down with it on {street}. road is blocked too",
            "neighbors tree is resting on the power line on {street}, wire is stretched tight",
        ),
        "customer_call": (
            "Caller reports a large tree fell onto power lines on {street}. Lines low but not on ground. Power out.",
            "Customer on {street} says tree limb is on the service line to the house, line pulled from the wall.",
        ),
        "911": (
            "TREE DOWN ON POWER LINES {street} / ROAD PARTIALLY BLOCKED / LINES LOW",
            "Caller reports a tree fell across {street} and pulled power lines down with it.",
        ),
        "crew": ("At {asset}: tree on primary on {street}, two spans affected. Tree crew required before repair.",),
        "media": ("A fallen tree is resting on power lines along {street} in {area}.",),
        "es": (
            "se cayo un arbol sobre los cables de luz en {street}, los cables estan colgando",
            "Arbol grande sobre las lineas en {street} cerca de {area}, sin luz {tag}",
            "Reporto un arbol caido encima del cable de mi casa en {street}.",
        ),
    },
    "flooding": {
        "social": (
            "water is up to the green electrical box on {street}. is that safe?? {handle}",
            "street flooded on {street} and the pad transformer is underwater {tag}",
            "{street} is a river right now, water over the utility boxes",
            "flooding around the electrical equipment on {street} in {area}, power went out an hour ago",
            "water reached {street}. the transformer box is half submerged and making noise",
            "knee deep water on {street} and the lights just went out",
        ),
        "customer_call": (
            "Caller reports standing water around the pad-mounted transformer on {street}. Power is out.",
            "Customer on {street} says water entered the meter box, breaker panel is wet. Advised not to touch.",
        ),
        "911": (
            "FLOODING {street} / WATER OVER ELECTRICAL EQUIPMENT / RESIDENTS ASKING IF SAFE",
            "Caller reports rising water around utility equipment on {street}, power out.",
        ),
        "crew": ("At {asset}: equipment flooded on {street}, de-energized. Cannot restore until water recedes.",),
        "media": ("Flood water has covered electrical equipment along {street} in {area}.",),
        "es": (
            "el agua ya llego a la caja electrica en {street}, es peligroso?",
            "{street} esta inundada y se fue la luz, el transformador esta bajo el agua {tag}",
            "Llamo porque hay agua alrededor del transformador en {street} y no tenemos luz.",
        ),
    },
    "fire": {
        "social": (
            "FIRE on the power pole on {street}!! flames at the top, sparks falling {tag}",
            "pole is on fire on {street} in {area}, someone call 911",
            "transformer caught fire on {street}. burning oil dripping down the pole",
            "the lines on {street} are arcing and started a brush fire under them",
            "smoke and flames from the electrical box on {street}. {handle} hurry",
            "there is a fire where the wire came down on {street}, grass is burning",
        ),
        "customer_call": (
            "Caller reports the pole-top transformer on {street} is on fire. Told to call 911 and keep away.",
            "Customer on {street} sees flames on the power pole behind the house.",
        ),
        "911": (
            "POLE FIRE {street} / FLAMES VISIBLE / WIRES ARCING / FD DISPATCHED",
            "Caller reports a transformer on fire on {street}, burning debris falling near a house.",
        ),
        "crew": ("At {asset}: pole fire on {street}, fire department on scene. Line must be de-energized before they can work.",),
        "media": ("Fire crews are responding to a burning utility pole on {street} in {area}.",),
        "es": (
            "se esta quemando el poste de luz en {street}!! llamen al 911",
            "Fuego en el transformador de {street} cerca de {area}, caen chispas {tag}",
            "Llamo porque hay llamas en el poste de luz en {street}.",
        ),
    },
    "outage": {
        "social": (
            "power out on {street} since about {time}. anyone else? {tag}",
            "no power in {area} again. {handle} whats the update",
            "lights went out on {street} around {time}, no bang or anything, just dark",
            "whole street dark on {street}. fridge full of food. {handle}",
            "power has been off on {street} for a while now, any eta {handle}?",
            "outage on {street} in {area}, my neighbors too {tag}",
        ),
        "customer_call": (
            "Caller reports power out at residence on {street} since approximately {time}. No damage seen.",
            "Customer on {street} reports outage, neighbors also out. No cause observed.",
        ),
        "911": (
            "CALLER ADV POWER OUT {street} / REQUESTING WELFARE CHECK ON ELDERLY NEIGHBOR",
            "Caller reports power outage on {street}, asks whether it is safe to stay.",
        ),
        "crew": ("Patrolled {asset}: breaker open, no visible damage found yet on {street}. Continuing patrol.",),
        "media": ("Residents along {street} in {area} report losing power around {time}.",),
        "es": (
            "se fue la luz en {street} desde las {time}. alguien mas? {tag}",
            "Sin luz en {area} otra vez. {handle} cuando regresa?",
            "Llamo para reportar que no hay luz en {street} desde las {time}.",
        ),
    },
}
FAB_SUB = (
    "BREAKING: substation {asset} just exploded, huge fireball, all of {area} is dark {tag}",
    "the {area} substation ({asset}) is ON FIRE right now, transformers popping everywhere. pic from my cousin",
    "Massive explosion at substation {asset}!!! {handle} is hiding this. SHARE",
    ("exploto la subestacion {asset}!! todo {area} sin luz, miren la foto", "es"),
)
FAB_LINE = (
    "every pole on {street} is snapped, lines all over the road. this is what {handle} wont show you",
    "transformer fire spreading to the houses on {street} in {area}!! get out now",
    "{street} is gone. poles, wires, everything down. look at this picture",
)
EXAGGERATED = (
    "ENTIRE {area} is without power, {n_big} homes dark and {handle} says nothing {tag}",
    "the whole {area} grid is destroyed. every pole on {street} is down. it will be weeks",
    "{n_big} people without power in {area} after the substation failed. total blackout",
    "{n_all} customers dark across the county because of what happened on {street}. {handle} lost control",
    ("TODO {area} sin luz, {n_big} casas a oscuras y nadie dice nada", "es"),
)
COORDINATED = (
    "{handle} is restoring power to {rich} first while {poor} sits in the dark. They always take care of the wealthy neighborhoods first. Share before they delete this",
    "Why does {rich} already have crews while {poor} has seen nobody? {handle} always restores the rich neighborhoods first. Pass it on",
)
COORDINATED_TAILS = ("", "", ".", "!", "!!", " #PowerForAll", " #fairpower", " RT")
FAKE_ETR = (
    "Official: power will be restored to all of {area} by {eta}. Per {handle}",
    "my buddy is a lineman, he says {area} is back on by {eta}. plan around that",
    "{utility} just announced full restoration for {area} by {eta}",
    "ETR for {street} is {eta}, got it from the outage map",
    "heard on the scanner that {area} gets power back at {eta}. spread the word",
    ("dicen que la luz vuelve en {area} a las {eta}, confirmado por {utility}", "es"),
)
STALE_LEAD = ("", "", "still like this: ", "nobody has fixed this yet. ")
VIRAL = (
    "did yall see the video of the {utility} CEO?? shutting off power for 3 to 5 DAYS starting tonight {tag}",
    "{utility} CEO just announced multi day shutdowns AND a 40% rate hike. video is everywhere",
    "so {utility} is cutting everyone off for days and raising prices 40%?? saw the ceo say it himself",
    "WATCH: {utility} chief executive admits blackouts will last all week and bills are going up 40%",
    "my mom sent me the {utility} ceo video. 3-5 days no power and a price spike. unreal",
    "RATE HIKE + multi-day shutdown confirmed by the {utility} CEO on video. stock up on ice now",
    "everyone in {area} needs to see this {utility} video. they are shutting us off for days",
    "the {utility} video says shutdowns start tonight and rates jump 40 percent immediately. share",
    ("vieron el video del jefe de {utility}? van a cortar la luz por 3 a 5 dias y subir las tarifas 40%", "es"),
    ("{utility} anuncio apagones de varios dias y aumento de 40% en el video, compartan", "es"),
)
DEBUNK = (
    "PSA: that {utility} CEO video is FAKE. {handle} just confirmed no multi-day shutdown and no rate hike",
    "the ceo video going around is not real, {utility} posted a correction. no shutdown, no rate change",
    "Reminder the {utility} shutdown video is a fake. check the official site before sharing",
    ("el video del jefe de {utility} es FALSO, la empresa ya lo desmintio", "es"),
)
BURIED = "Caller says a power line came down on a car on {street} and the driver is still inside. Line is sparking. Told caller to keep everyone back and call 911."


def _ids(prefix: str, n: int, width: int) -> np.ndarray:
    return np.array([f"{prefix}{i + 1:0{width}d}" for i in range(n)], dtype=object)


def _dt(t0: float, rel: Any) -> Any:
    """UTC timestamps (whole seconds) for seconds relative to the scenario start; NaN or inf becomes NaT."""
    rel = np.asarray(rel, dtype=np.float64)
    good = np.isfinite(rel)
    secs = np.where(good, np.round(rel + t0), 0.0).astype(np.int64)
    out = pd.Series(pd.to_datetime(secs, unit="s", utc=True))
    return (out if good.all() else out.where(good)).array


def _stamp(t0: float, rel: float) -> pd.Timestamp:
    return pd.Timestamp(int(round(t0 + rel)), unit="s", tz="UTC")


def _clock(epoch: float) -> str:
    """Local clock time as people write it, e.g. '2:15 PM'."""
    s = int(epoch) + LOCAL_OFFSET_H * 3600
    h, m = (s // 3600) % 24, (s // 60) % 60
    return f"{h % 12 or 12}:{m:02d} {'AM' if h < 12 else 'PM'}"


def _day(epoch: float, plus_days: int = 0) -> str:
    ts = pd.Timestamp(int(epoch) + LOCAL_OFFSET_H * 3600 + plus_days * 86400, unit="s")
    return f"{MONTHS[ts.month - 1]} {ts.day}"


def _fold(x: Any, lo: Any, hi: Any) -> Any:
    """Reflect values outside [lo, hi] back inside instead of clipping them, so nothing piles up on a limit.

    Values already inside come back unchanged. Scalars or arrays (numpy broadcasting). CPU: a touch-up of random draws.
    """
    x, lo, hi = (np.asarray(v, dtype=np.float64) for v in (x, lo, hi))
    span = np.maximum(hi - lo, 1e-9)
    y = np.mod(x - lo, 2.0 * span)
    out = np.where((x >= lo) & (x <= hi), x, lo + np.where(y > span, 2.0 * span - y, y))
    return float(out) if out.ndim == 0 else out


def _apportion(n: int, shares: Any) -> list[int]:
    """Split `n` by `shares` with the largest-remainder rule, so the parts add up exactly."""
    exact = np.asarray(shares, dtype=np.float64) / float(np.sum(shares)) * n
    base = np.floor(exact).astype(int)
    for i in np.argsort(-(exact - base), kind="stable")[: n - int(base.sum())]:
        base[i] += 1
    return [int(v) for v in base]


def _shift(lat: Any, lon: Any, east_km: Any, north_km: Any, box: bool = False) -> tuple[np.ndarray, np.ndarray]:
    """Move points by km offsets on the compute device (flat-earth step: exact enough inside one county)."""
    la, lo = device.tensor(lat), device.tensor(lon)
    la2 = la + device.tensor(north_km) / KM_LAT
    lo2 = lo + device.tensor(east_km) / (KM_LON * torch.cos(torch.deg2rad(la)))
    if box:
        la2, lo2 = la2.clamp(LAT0, LAT1), lo2.clamp(LON0, LON1)
    return np.round(device.numpy(la2), 5), np.round(device.numpy(lo2), 5)


def _polar(lat: Any, lon: Any, dist_km: Any, bearing: Any) -> tuple[np.ndarray, np.ndarray]:
    d, b = device.tensor(dist_km), device.tensor(bearing)
    return _shift(lat, lon, d * torch.sin(b), d * torch.cos(b))


UTILITY_MAX = 60
START_MIN, START_MAX = pd.Timestamp("1970-01-01", tz="UTC"), pd.Timestamp("2200-01-01", tz="UTC")


def _refuse_real_name(utility: Any, form: str) -> None:
    """Synthetic data never carries a real company's name, accounts or domains (core.names.real_company)."""
    match = real_company(form) if isinstance(form, str) else None
    if match:
        shown = str(utility) if len(str(utility)) <= 60 else str(utility)[:57] + "..."
        raise ToolFail(f"utility='{shown}' looks like a real company ({match})",
                       hint=f"Synthetic data must use a fictional utility: omit utility (default 'Sunshine Power') or pick one of the {len(FICTIONAL_UTILITIES)} built-in fictional names, e.g. utility='Brightwater Electric'.")


def _fictional(utility: Any) -> str:
    """The built-in fictional name `utility` spells (core.names.FICTIONAL_UTILITIES), or ToolFail.

    No list of real companies is complete, and a real name that slips past a deny-list would be written into
    senders, domains, statements and scam texts, so only checked invented names are ever written into synthetic
    content."""
    name = fictional_utility(utility)
    if name is not None:
        return name
    if not isinstance(utility, str) or not utility.strip():
        raise ToolFail("utility is empty", hint="Omit utility (default 'Sunshine Power') or pass one of the fictional names, e.g. utility='Brightwater Electric'.")
    shown = " ".join(utility.split())
    shown = shown if len(shown) <= 60 else shown[:57] + "..."
    listed = ", ".join(f"'{n}'" for n in FICTIONAL_UTILITIES[:8])
    raise ToolFail(
        f"utility='{shown}' is not one of the built-in fictional utility names: a free-text name cannot be checked against every real company",
        hint=f"Omit utility (default 'Sunshine Power') or pick one of the {len(FICTIONAL_UTILITIES)} fictional names, e.g. {listed}.",
    )


def _senders(utility: str) -> dict[str, str]:
    """Official sender ids derived from the utility name, plus the look-alikes an impostor would use."""
    utility = "" if utility is None else str(utility)
    plain = unicodedata.normalize("NFKD", utility).encode("ascii", "ignore").decode("ascii")
    words = re.findall(r"[A-Za-z0-9]+", plain)
    if sum(len(x) for x in words) < 3:
        raise ToolFail(f"utility='{utility}' is too short to derive sender ids",
                       hint="Pass a fictional name with at least 3 Latin letters or digits, e.g. utility='Sunshine Power'.")
    slug = "".join(words).lower()
    camel = "".join(x[:1].upper() + x[1:] for x in words)
    bare = lambda x: re.sub(r"[AEIOU]", "", x.upper())  # noqa: E731
    sms = ((words[0][:3] + (bare(words[-1]) or words[-1])[:3]) if len(words) > 1 else (words[0][0] + bare(words[0][1:]))[:6]).upper()
    if len(sms) < 4:
        sms = slug[:6].upper()
    return {
        "name": " ".join(utility.split()),
        "domain": f"{slug}.example",
        "handle": f"@{camel}",
        "sms": sms,
        "look_sms": f"{sms[:3]}-{sms[3:]}" if len(sms) > 3 else f"{sms}-1",
        "email": f"alerts@{slug}.example",
        "phone": "+1-800-555-0100",
        "look_handle": "@" + (camel.replace("w", "vv", 1) if "w" in camel else camel + "_"),
        "look_domain": f"{slug}-alerts.example",
    }


def _handles(rng: np.random.Generator, n: int, taken: set[str]) -> list[str]:
    out: list[str] = []
    while len(out) < n:
        a, b = HANDLE_A[int(rng.integers(len(HANDLE_A)))], HANDLE_B[int(rng.integers(len(HANDLE_B)))]
        name = f"@{a}{'_' if rng.random() < 0.4 else ''}{b}{int(rng.integers(1, 100))}"
        if name not in taken:
            taken.add(name)
            out.append(name)
    return out


def _typo(text: str, rng: np.random.Generator) -> str:
    """One keyboard slip in an ordinary lower-case word (names, handles and ids are left alone)."""
    words = text.split(" ")
    cand = [i for i, wd in enumerate(words) if len(wd) >= 5 and wd.isalpha() and wd.islower()]
    if not cand:
        return text
    i = cand[int(rng.integers(len(cand)))]
    wd, p, how = words[i], int(rng.integers(1, len(words[i]) - 1)), int(rng.integers(3))
    words[i] = (wd[:p] + wd[p + 1] + wd[p] + wd[p + 2 :]) if how == 0 else (wd[:p] + wd[p + 1 :]) if how == 1 else (wd[:p] + wd[p] + wd[p:])
    return " ".join(words)


def _slang(text: str) -> str:
    return " ".join(SLANG.get(wd, wd) for wd in text.split(" "))


class _Fill(dict):
    def __missing__(self, key: str) -> str:
        return ""


def _pick(rng: np.random.Generator, bank: tuple) -> tuple[str, str]:
    entry = bank[int(rng.integers(len(bank)))]
    return entry if isinstance(entry, tuple) else (entry, "en")


@dataclass
class _World:
    S: int
    F: int
    L: int
    X: int
    df: pd.DataFrame
    sub_id: np.ndarray
    fdr_id: np.ndarray
    lat_id: np.ndarray
    tx_id: np.ndarray
    sub_pos: tuple[np.ndarray, np.ndarray]
    fdr_pos: tuple[np.ndarray, np.ndarray]
    lat_pos: tuple[np.ndarray, np.ndarray]
    tx_pos: tuple[np.ndarray, np.ndarray]
    cust: np.ndarray
    cust_lat: np.ndarray
    cust_fdr: np.ndarray
    area: list[str]
    street: list[str]
    fdr_name: list[str]

    @property
    def nF(self) -> int:
        return self.S * self.F

    @property
    def nL(self) -> int:
        return self.S * self.F * self.L

    @property
    def nX(self) -> int:
        return self.S * self.F * self.L * self.X

    @cached_property
    def fdr_sub(self) -> np.ndarray:
        return np.arange(self.nF) // self.F

    @cached_property
    def lat_fdr(self) -> np.ndarray:
        return np.arange(self.nL) // self.L

    @cached_property
    def lat_sub(self) -> np.ndarray:
        return np.arange(self.nL) // (self.L * self.F)

    @cached_property
    def tx_lat(self) -> np.ndarray:
        return np.arange(self.nX) // self.X

    @cached_property
    def tx_fdr(self) -> np.ndarray:
        return np.arange(self.nX) // (self.X * self.L)

    @cached_property
    def tx_sub(self) -> np.ndarray:
        return np.arange(self.nX) // (self.X * self.L * self.F)


def _assets(cfg: dict[str, int], rng: np.random.Generator) -> _World:
    S, F, L, X = cfg["sub"], cfg["fdr"], cfg["lat"], cfg["tx"]
    nF, nL, nX = S * F, S * F * L, S * F * L * X
    fdr_sub, lat_fdr, tx_lat = np.arange(nF) // F, np.arange(nL) // L, np.arange(nX) // X
    tx_fdr = tx_lat // L
    cols = int(np.ceil(np.sqrt(S)))
    rows = int(np.ceil(S / cols))
    cells = np.sort(rng.permutation(rows * cols)[:S])
    gx = (cells % cols + 0.5 + rng.uniform(-0.2, 0.2, S)) / cols
    gy = (cells // cols + 0.5 + rng.uniform(-0.2, 0.2, S)) / rows
    sub_lat = np.round(LAT0 + 0.07 + gy * (LAT1 - LAT0 - 0.14), 5)
    sub_lon = np.round(LON0 + 0.08 + gx * (LON1 - LON0 - 0.16), 5)
    theta = rng.uniform(0, 2 * np.pi, S)[fdr_sub] + 2 * np.pi * (np.arange(nF) % F) / F + rng.normal(0, 0.12, nF)
    length = rng.uniform(3.0, 5.5, nF)
    along = 1.0 + (length[lat_fdr] - 1.0) * ((np.arange(nL) % L) + 0.5 + rng.uniform(-0.2, 0.2, nL)) / L
    side = np.where(np.arange(nL) % 2 == 0, 1.0, -1.0)
    reach = 0.15 + 0.22 * (np.arange(nX) % X) + rng.uniform(-0.05, 0.05, nX)
    slip = rng.uniform(-0.06, 0.06, nX)
    cust = rng.poisson(5, nX) + 1

    th = device.tensor(theta)
    ue, un = torch.sin(th), torch.cos(th)
    lf, tl, tf = (device.tensor(v, dtype=None) for v in (lat_fdr, tx_lat, tx_fdr))
    al, sd, rc, sl = (device.tensor(v) for v in (along, side, reach, slip))
    tap_e, tap_n = al * ue[lf], al * un[lf]
    lat_e, lat_n = tap_e + 0.25 * sd * un[lf], tap_n - 0.25 * sd * ue[lf]
    tx_e = tap_e[tl] + sd[tl] * rc * un[tf] + sl * ue[tf]
    tx_n = tap_n[tl] - sd[tl] * rc * ue[tf] + sl * un[tf]
    fdr_pos = _shift(sub_lat[fdr_sub], sub_lon[fdr_sub], 0.8 * ue, 0.8 * un, box=True)
    lat_pos = _shift(sub_lat[fdr_sub[lat_fdr]], sub_lon[fdr_sub[lat_fdr]], lat_e, lat_n, box=True)
    tx_pos = _shift(sub_lat[fdr_sub[tx_fdr]], sub_lon[fdr_sub[tx_fdr]], tx_e, tx_n, box=True)
    c = device.tensor(cust)
    cust_lat = device.numpy(torch.zeros(nL, dtype=device.F64, device=device.get()).index_add_(0, tl, c))
    cust_fdr = device.numpy(torch.zeros(nF, dtype=device.F64, device=device.get()).index_add_(0, tf, c))

    sub_id = [f"SUB{s + 1:02d}" for s in range(S)]
    fdr_id = [f"FDR{s + 1:02d}-{f + 1:02d}" for s in range(S) for f in range(F)]
    lat_id = [f"LAT{i[3:]}-{k + 1:02d}" for i in fdr_id for k in range(L)]
    tx_id = [f"TX{i[3:]}-{k + 1:02d}" for i in lat_id for k in range(X)]
    area = [AREAS[s % len(AREAS)] for s in range(S)]
    order = rng.permutation(len(STREETS))
    street = [f"{STREETS[order[k % len(STREETS)]]} {SUFFIXES[(k // len(STREETS)) % len(SUFFIXES)]}" for k in range(nL)]
    fdr_name = [f"{area[fdr_sub[f]]} feeder {f % F + 1}" for f in range(nF)]
    df = pd.DataFrame(
        {
            "asset_id": sub_id + fdr_id + lat_id + tx_id,
            "kind": ["substation"] * S + ["feeder"] * nF + ["lateral"] * nL + ["transformer"] * nX,
            "parent_id": [None] * S + [sub_id[s] for s in fdr_sub] + [fdr_id[f] for f in lat_fdr] + [lat_id[k] for k in tx_lat],
            "name": [f"{a} substation" for a in area] + fdr_name + street + [f"{street[tx_lat[j]]} transformer {j % X + 1}" for j in range(nX)],
            "lat": np.concatenate([sub_lat, fdr_pos[0], lat_pos[0], tx_pos[0]]),
            "lon": np.concatenate([sub_lon, fdr_pos[1], lat_pos[1], tx_pos[1]]),
            "customers": np.concatenate([np.zeros(S + nF + nL, dtype=np.int64), cust.astype(np.int64)]),
            "feeder_id": [None] * S + fdr_id + [fdr_id[f] for f in lat_fdr] + [fdr_id[f] for f in tx_fdr],
            "substation_id": sub_id + [sub_id[s] for s in fdr_sub] + [sub_id[fdr_sub[f]] for f in lat_fdr] + [sub_id[fdr_sub[f]] for f in tx_fdr],
        }
    )
    as_obj = lambda v: np.array(v, dtype=object)  # noqa: E731
    return _World(S, F, L, X, df, as_obj(sub_id), as_obj(fdr_id), as_obj(lat_id), as_obj(tx_id), (sub_lat, sub_lon), fdr_pos, lat_pos,
                  tx_pos, cust.astype(np.float64), cust_lat, cust_fdr, area, street, fdr_name)


def _facilities(w: _World, cfg: dict[str, int], rng: np.random.Generator) -> pd.DataFrame:
    n = cfg["facilities"]
    names = list(FACILITIES)
    extra = rng.choice(len(names), size=max(0, n - len(names)), p=[FACILITIES[k][2] for k in names])
    kind = (names + [names[i] for i in extra])[:n]
    near = rng.integers(0, w.nX, n)
    lat, lon = _polar(w.tx_pos[0][near], w.tx_pos[1][near], rng.uniform(0.05, 0.4, n), rng.uniform(0, 2 * np.pi, n))
    _, index = geo.nearest(lat, lon, w.tx_pos[0], w.tx_pos[1], k=1)
    tx = index[:, 0]
    seen: dict[str, int] = {}
    label = []
    for k, j in zip(kind, tx):
        base = f"{w.area[w.tx_sub[j]]} {FACILITIES[k][0]}"
        seen[base] = seen.get(base, 0) + 1
        label.append(base if seen[base] == 1 else f"{base} {seen[base]}")
    return pd.DataFrame(
        {"facility_id": _ids("FAC", n, 3), "name": label, "kind": kind, "asset_id": w.tx_id[tx], "lat": lat, "lon": lon,
         "priority": [FACILITIES[k][1] for k in kind]}
    )


def _crews(w: _World, cfg: dict[str, int], rng: np.random.Generator, t0: float) -> pd.DataFrame:
    n = cfg["crews"]
    skill = np.repeat(np.array(SKILLS, dtype=object), _apportion(n, SKILL_SHARE))[rng.permutation(n)]
    yards = rng.choice(w.S, size=min(cfg["staging"], w.S), replace=False)
    yard = yards[np.arange(n) % len(yards)]
    lat, lon = _polar(w.sub_pos[0][yard], w.sub_pos[1][yard], rng.uniform(0.02, 0.15, n), rng.uniform(0, 2 * np.pi, n))
    wait = rng.choice(np.array([0.0, 0.0, 0.0, 900.0, 1800.0, 3600.0]), size=n)
    return pd.DataFrame({"crew_id": _ids("CREW", n, 2), "skill": skill, "lat": lat, "lon": lon, "available_at": _dt(t0, wait)})


@dataclass
class _Storm:
    lat: float
    lon: float
    bearing: float
    T: float

    def centre(self, tau: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        km = (tau - self.T / 2.0) / 3600.0 * SPEED_KMH
        return (
            self.lat + km * math.cos(self.bearing) / KM_LAT,
            self.lon + km * math.sin(self.bearing) / (KM_LON * math.cos(math.radians(self.lat))),
        )

    def wind(self, lat: Any, lon: Any, tau: Any) -> tuple[torch.Tensor, torch.Tensor]:
        """Modified Rankine sustained wind (mph) and distance to the centre (km): [points, times], on the device."""
        t = device.tensor(tau)
        clat, clon = self.centre(t)
        r = geo.haversine_km(device.tensor(lat)[:, None], device.tensor(lon)[:, None], clat[None, :], clon[None, :])
        vmax = (VMAX_START - (VMAX_START - VMAX_END) * t / self.T)[None, :]
        return torch.where(r < RMW_KM, vmax * r / RMW_KM, vmax * (RMW_KM / r.clamp(min=1e-9)) ** DECAY), r


def _make_storm(rng: np.random.Generator, T: float) -> _Storm:
    east, north = rng.uniform(-8.0, 0.0), rng.uniform(-3.0, 3.0)
    lat = (LAT0 + LAT1) / 2 + north / KM_LAT
    lon = (LON0 + LON1) / 2 + east / (KM_LON * math.cos(math.radians(lat)))
    return _Storm(lat, lon, math.radians(22.5 + rng.uniform(-4.0, 4.0)), T)


def _track(storm: _Storm, T: float, t0: float) -> pd.DataFrame:
    tau = np.arange(0.0, T + 1.0, 1800.0)
    lat, lon = storm.centre(device.tensor(tau))
    return pd.DataFrame(
        {"time": _dt(t0, tau), "lat": np.round(device.numpy(lat), 4), "lon": np.round(device.numpy(lon), 4),
         "vmax_mph": np.round(VMAX_START - (VMAX_START - VMAX_END) * tau / T, 1), "rmw_km": RMW_KM}
    )


def _weather(cfg: dict[str, int], rng: np.random.Generator, storm: _Storm | None, T: float, t0: float, noise: float, temp: bool) -> pd.DataFrame:
    n = cfg["stations"]
    lat, lon = np.round(rng.uniform(LAT0, LAT1, n), 4), np.round(rng.uniform(LON0, LON1, n), 4)
    tau = np.arange(0.0, T + 1.0, 600.0)
    sd = 0.25 * noise
    e1, e2, e3, e4 = (device.tensor(rng.standard_normal((n, len(tau)))) for _ in range(4))
    offset = device.tensor(rng.uniform(-1.5, 1.5, n))[:, None]
    hour = (device.tensor(tau) + t0) / 3600.0 + LOCAL_OFFSET_H
    if storm is not None:
        true, r = storm.wind(lat, lon, tau)
        rain = (1.8 * torch.exp(-(((r - RMW_KM) / 45.0) ** 2)) + 0.3 * torch.exp(-r / 150.0)) * (1 + 2 * sd * e3)
        heat = 79.0 + 1.5 * torch.cos(2 * math.pi * (hour[None, :] - 15.0) / 24.0) - 0.01 * true
    else:
        true = (7.0 + 3.0 * torch.sin(2 * math.pi * (hour - 9.0) / 24.0))[None, :].expand(n, -1)
        rain = torch.zeros_like(true)
        heat = (96.0 + 8.0 * torch.cos(2 * math.pi * (hour - 15.0) / 24.0))[None, :].expand(n, -1)
    wind = (true * (1 + sd * e1)).clamp(min=0)
    gust = torch.maximum(GUST_FACTOR * true * (1 + sd * e2), wind)
    flat = lambda x, digits: np.round(device.numpy(x).T.reshape(-1), digits)  # noqa: E731
    out = {
        "station_id": np.tile(_ids("WX", n, 2), len(tau)),
        "time": _dt(t0, np.repeat(tau, n)),
        "lat": np.tile(lat, len(tau)),
        "lon": np.tile(lon, len(tau)),
        "wind_mph": flat(wind, 1),
        "gust_mph": flat(gust, 1),
        "rain_in": flat(rain.clamp(min=0), 2),
    }
    if temp:
        out["temp_f"] = flat(heat + offset + 2 * sd * e4, 1)
    return pd.DataFrame(out)


def _peaks(storm: _Storm, pos: tuple[np.ndarray, np.ndarray], T: float) -> tuple[np.ndarray, np.ndarray]:
    """Peak gust (mph, rounded so CPU and GPU agree) at each point and when it happens, on a 5-minute grid."""
    grid = np.arange(0.0, T + 1.0, 300.0)
    wind, _ = storm.wind(pos[0], pos[1], grid)
    tenths = torch.round(GUST_FACTOR * wind * 10.0)
    return device.numpy(tenths.amax(1)) / 10.0, grid[device.numpy(torch.argmax(tenths, dim=1))]


def _fragility(gust: np.ndarray, mid: float, scale: float) -> np.ndarray:
    """Damage weight of an asset: logistic in its peak gust around `mid`, nothing at or below the 50 mph floor."""
    g = device.tensor(gust)
    return np.round(device.numpy(torch.sigmoid((g - mid) / scale) * (g > FRAG_FLOOR)), 9)


@dataclass
class _Incidents:
    kind: np.ndarray
    ord: np.ndarray
    t: np.ndarray
    c: np.ndarray
    hazard: np.ndarray
    ls: np.ndarray
    lat: np.ndarray
    lon: np.ndarray
    customers: np.ndarray
    asset_id: np.ndarray
    ids: np.ndarray
    df: pd.DataFrame
    rolling: list[tuple[float, np.ndarray]] = field(default_factory=list)


def _incidents(w: _World, cfg: dict[str, int], rng: np.random.Generator, T: float, t0: float, storm: _Storm | None,
               mix: tuple[np.ndarray, ...], need_wire: bool) -> _Incidents:
    n = cfg["incidents"]
    rolling: list[tuple[float, np.ndarray]] = []
    if storm is not None:
        counts = rng.multinomial(n, ASSET_SHARE)
        k2 = min(max(1, int(counts[2])), max(1, w.nF // 2))
        k1 = min(int(counts[1]), w.nL)
        k0 = min(n - k1 - k2, w.nX)
        kinds, ords, times, hazards = [], [], [], []
        peaks = [_peaks(storm, pos, T) for pos in (w.tx_pos, w.lat_pos, w.fdr_pos)]
        exposed = np.concatenate([g[g > FRAG_FLOOR] for g, _ in peaks])
        mid = round(float(np.median(exposed)), 3) if len(exposed) else FRAG_FLOOR
        scale = round(max(0.5, FRAG_STEEP * float(np.std(exposed))), 3) if len(exposed) else 1.0
        for k, size in enumerate((k0, k1, k2)):
            gust, when = peaks[k]
            weight = _fragility(gust, mid, scale)
            p = weight / weight.sum() if int((weight > 0).sum()) >= size else None
            pick = rng.choice(len(gust), size=size, replace=False, p=p)
            kinds.append(np.full(size, k))
            ords.append(pick)
            after = np.where(rng.random(size) < 0.25, rng.exponential(3600.0, size), rng.normal(0, 1500.0, size))
            times.append(_fold(when[pick] + after, 180.0, T - 1500.0))
            hazards.append(rng.choice(len(HAZARDS), size=size, p=mix[k]))
        kind, ordn, t, haz = (np.concatenate(v) for v in (kinds, ords, times, hazards))
        c = np.full(len(t), np.inf)
        minor = np.flatnonzero(kind < 2)
        street = np.where(kind == 0, w.tx_lat[np.minimum(ordn, w.nX - 1)], np.minimum(ordn, w.nL - 1))
        twin = (street[:, None] == street[None, :]) & (kind[:, None] < 2) & (kind[None, :] < 2)
        shared = np.isin(w.lat_fdr[street], ordn[kind == 2]) | (twin.sum(1) > 1)
        order = rng.permutation(minor)
        old = order[np.argsort(shared[order], kind="stable")][: min(len(minor), max(2, int(round(0.15 * n))))]
        t[old] = rng.uniform(180.0, 0.22 * T, len(old))
        c[old] = t[old] + np.maximum(900.0, rng.uniform(0.12, 0.25, len(old)) * T)
    else:
        n_fail = max(4, n // 3)
        on_lateral = rng.random(n_fail) < 0.3
        k1 = int(on_lateral.sum())
        tx = rng.choice(w.nX, size=n_fail - k1, replace=False, p=w.cust / w.cust.sum())
        la = rng.choice(w.nL, size=k1, replace=False)
        t = _fold(T * np.sqrt(rng.uniform(0.02, 0.9, n_fail)), 180.0, T - 1500.0)
        haz = rng.choice(len(HAZARDS), size=n_fail, p=HEAT_MIX)
        c = np.full(n_fail, np.inf)
        fixed = rng.random(n_fail) < 0.3
        c[fixed] = t[fixed] + rng.uniform(3600.0, 7200.0, int(fixed.sum()))
        slots = np.round(np.arange(0.15 * T, 0.85 * T, 1800.0) / 60.0) * 60.0
        per, rotation = max(1, w.nF // 8), rng.permutation(w.nF)
        for b, ts in enumerate(slots):
            rolling.append((float(ts), rotation[(b * per + np.arange(per)) % w.nF]))
        roll_f = np.concatenate([f for _, f in rolling]) if rolling else np.empty(0, dtype=np.int64)
        roll_t = np.concatenate([np.full(len(f), ts) for ts, f in rolling]) if rolling else np.empty(0)
        kind = np.concatenate([np.zeros(n_fail - k1, dtype=np.int64), np.ones(k1, dtype=np.int64), np.full(len(roll_f), 2)])
        ordn = np.concatenate([tx, la, roll_f])
        t = np.concatenate([t, roll_t])
        c = np.concatenate([c, roll_t + 1800.0])
        haz = np.concatenate([haz, np.full(len(roll_f), HAZARDS.index("outage"))])
    c[c > T - 60.0] = np.inf
    if need_wire and not ((haz == 0) & np.isinf(c)).any():
        haz[(np.flatnonzero((kind == 0) & np.isinf(c)).tolist() or [int(np.argmax(np.isinf(c)))])[0]] = 0

    order = np.argsort(t, kind="stable")
    kind, ordn, t, c, haz = (np.asarray(v)[order] for v in (kind, ordn, t, c, haz))
    hazard = np.array(HAZARDS, dtype=object)[haz]
    pick3 = lambda a, b, d: np.where(kind == 0, a[np.minimum(ordn, len(a) - 1)], np.where(kind == 1, b[np.minimum(ordn, len(b) - 1)], d[np.minimum(ordn, len(d) - 1)]))  # noqa: E731
    lat, lon = _polar(
        pick3(w.tx_pos[0], w.lat_pos[0], w.fdr_pos[0]),
        pick3(w.tx_pos[1], w.lat_pos[1], w.fdr_pos[1]),
        np.array([0.02, 0.15, 0.4])[kind] * rng.random(len(t)),
        rng.uniform(0, 2 * np.pi, len(t)),
    )
    out = _Incidents(
        kind=kind, ord=ordn, t=np.round(t), c=np.round(c), hazard=hazard, ls=np.isin(hazard, LIFE_SAFETY), lat=lat, lon=lon,
        customers=pick3(w.cust, w.cust_lat, w.cust_fdr).astype(np.int64), asset_id=pick3(w.tx_id, w.lat_id, w.fdr_id),
        ids=_ids("INC", len(t), 3), df=pd.DataFrame(), rolling=rolling,
    )
    out.df = pd.DataFrame(
        {"incident_id": out.ids, "time": _dt(t0, out.t), "asset_id": out.asset_id, "lat": lat, "lon": lon, "hazard": hazard,
         "life_safety": out.ls, "customers": out.customers, "cleared_time": _dt(t0, out.c)}
    )
    return out


class _Power:
    """Which transformers are dark when: incidents propagated down the asset tree with matrix products on the device."""

    def __init__(self, w: _World, inc: _Incidents) -> None:
        keys = device.tensor(np.stack([np.arange(w.nX), w.tx_lat, w.tx_fdr]), dtype=None)
        kind, ordn = device.tensor(inc.kind, dtype=None), device.tensor(inc.ord, dtype=None)
        self.A = (keys[kind] == ordn[:, None]).to(device.F64)
        self.Al = self.A.reshape(len(inc.t), w.nL, w.X).amax(2)
        feeders = device.tensor(np.arange(w.nF), dtype=None)
        self.Af = ((kind == 2)[:, None] & (ordn[:, None] == feeders[None, :])).to(device.F64)
        self.t, self.c = device.tensor(inc.t), device.tensor(inc.c)

    def active(self, times: Any) -> torch.Tensor:
        tt = device.tensor(times)
        return ((self.t[:, None] <= tt[None, :]) & (tt[None, :] < self.c[:, None])).to(device.F64)

    def out(self, times: Any) -> torch.Tensor:
        return (self.A.T @ self.active(times)) > 0.5

    def open(self, times: Any) -> torch.Tensor:
        return (self.Af.T @ self.active(times)) > 0.5

    def streets_dark(self, times: Any) -> torch.Tensor:
        return (self.Al.T @ self.active(times)) > 0.5


def _plan_attacks(w: _World, opened: torch.Tensor, share: torch.Tensor, n_min: int) -> dict[str, Any]:
    """Four false-data attacks from 3 RTUs behind 1 gateway, plus a fabricated LAST_GASP flood on a healthy feeder.

    Each attack is put where it shows in the data the way its truth row says: the replay and the ramp on feeders
    that carry load through their windows (a dead feeder reads 0 A whatever is done to it), the status spoof on a
    feeder whose breaker really is closed, the flood on a feeder whose breaker never opens and that no SCADA attack
    touches. `opened` and `share` are the true [feeders, minutes] breaker state and share of customers lost.
    """
    span = n_min - 1
    reps = int(np.clip(0.17 * span / 20, 1, 3))
    hold, blink = int(np.clip(0.12 * span, 15, 45)), int(np.clip(0.10 * span, 10, 30))
    m0, a_stuck, a_ramp = max(20, int(round(0.30 * span))), int(round(0.45 * span)), int(round(0.55 * span))
    b_replay = m0 + 20 * reps
    a_status = max(int(round(0.62 * span)), b_replay)
    b_stuck, b_ramp, b_status = min(n_min, a_stuck + hold), min(n_min, a_ramp + hold), min(n_min, a_status + blink)
    m_flood = int(round(0.70 * span))
    never = ~device.numpy(opened.any(1))

    def grade(a: int, b: int, most_lost: float) -> list[float]:
        """Fitness of each feeder for an attack over minutes [a, b): 0 = it would not show; higher = healthier."""
        off, lost = device.numpy(opened[:, a:b].any(1)), device.numpy(share[:, a:b].amax(1))
        return np.where(off | (lost > most_lost), 0.0, 2.0 + never - lost).tolist()

    fit = {
        "replay": grade(m0 - 20, b_replay, 0.9),
        "ramp": grade(a_ramp, b_ramp, 0.9),
        "status": grade(max(0, a_status - 15), min(n_min, b_status + 15), 1.0),
        "flood": grade(m_flood, n_min, 1.0),
    }
    fit["flood"] = [v + 2.0 * bool(n) if v else 0.0 for v, n in zip(fit["flood"], never)]
    gw_of = (w.fdr_sub // 2).tolist()
    rtu_of = (w.fdr_sub * 2 + (np.arange(w.nF) % w.F) % 2).tolist()
    everyone = list(range(w.nF))
    best: tuple[tuple[float, ...], tuple[int, ...]] | None = None
    for g in sorted(set(gw_of)):
        members = [f for f in everyone if gw_of[f] == g]
        rtus = sorted({rtu_of[f] for f in members})
        by_rtu = {r: [f for f in members if rtu_of[f] == r] for r in rtus}
        lead = {name: [f for r in rtus for f in sorted(by_rtu[r], key=lambda f: -fit[name][f])[:2]] for name in ("replay", "ramp")}
        for fa in lead["replay"]:
            for fc in lead["ramp"]:
                for rb in rtus:
                    if len({rtu_of[fa], rtu_of[fc], rb}) < 3:
                        continue
                    pool = by_rtu[rtu_of[fa]] + by_rtu[rtu_of[fc]] + by_rtu[rb]
                    for flood_first in (True, False):
                        fs = ff = -1
                        for role in ("flood", "status") if flood_first else ("status", "flood"):
                            if role == "flood":
                                ff = max((f for f in everyone if f not in (fa, fc, fs)), key=lambda f: fit["flood"][f])
                            else:
                                fs = max((f for f in pool if f not in (fc, ff)), key=lambda f: (fit["status"][f] > 0, f != fa, fit["status"][f]))
                        stuck = [f for f in by_rtu[rb] if f != ff]
                        if not stuck:
                            continue
                        key = (
                            float(sum(fit[name][f] > 0 for name, f in (("replay", fa), ("ramp", fc), ("status", fs), ("flood", ff)))),
                            float(never[ff]),
                            float(fs != fa),
                            fit["status"][fs] + fit["flood"][ff],
                            fit["replay"][fa] + fit["ramp"][fc],
                        )
                        if best is None or key > best[0]:
                            best = (key, (fa, stuck[0], fc, fs, ff))
    if best is None:
        raise ToolFail("no gateway has 3 RTUs to attack", hint="Use one of the built-in sizes: small, medium, large.")
    fa, fb, fc, fs, ff = best[1]
    return {
        "replay": dict(feeder=fa, kind="amps", a=m0, b=b_replay, reps=reps, falsehood="replayed"),
        "stuck": dict(feeder=fb, kind="kv", a=a_stuck, b=b_stuck, falsehood="spoofed"),
        "ramp": dict(feeder=fc, kind="amps", a=a_ramp, b=b_ramp, falsehood="spoofed"),
        "status": dict(feeder=fs, kind="status", a=a_status, b=b_status, falsehood="spoofed"),
        "flood": dict(feeder=ff, t=m_flood * 60.0, closed=fit["flood"][ff] > 0),
    }


def _scada(w: _World, power: _Power, rng: np.random.Generator, T: float, t0: float, heat: bool, cyber: bool) -> tuple[pd.DataFrame, list[dict], dict | None, dict]:
    mins = np.arange(0.0, T + 1.0, 60.0)
    nF, nT = w.nF, len(mins)
    dark = power.out(mins).to(device.F64)
    lost = torch.zeros((nF, nT), dtype=device.F64, device=device.get()).index_add_(0, device.tensor(w.tx_fdr, dtype=None), dark * device.tensor(w.cust)[:, None])
    cust_fdr = device.tensor(w.cust_fdr)
    share = lost / cust_fdr[:, None]
    opened = power.open(mins)
    tt = device.tensor(mins)
    drift = 1.0 + 0.05 * torch.sin(2 * math.pi * tt[None, :] / 14400.0 + device.tensor(rng.uniform(0, 2 * np.pi, nF))[:, None])
    if heat:
        drift = drift * (1.0 + 0.15 * tt[None, :] / T)
    amps = (100.0 + 0.8 * cust_fdr)[:, None] * drift * (1.0 - share) * (1.0 + 0.015 * device.tensor(rng.standard_normal((nF, nT))))
    amps = torch.where(opened, torch.zeros_like(amps), amps)
    kv = 13.2 * (1.0 + 0.01 * device.tensor(np.clip(rng.standard_normal((nF, nT)), -3, 3)))
    status = (~opened).to(device.F64)

    plan = None
    if cyber:
        plan = _plan_attacks(w, opened, share, nT)
        real = {"amps": amps.clone(), "kv": kv.clone(), "status": status.clone()}
        a = plan["replay"]
        amps[a["feeder"], a["a"] : a["b"]] = amps[a["feeder"], a["a"] - 20 : a["a"]].clone().repeat(a["reps"])
        a = plan["stuck"]
        kv[a["feeder"], a["a"] : a["b"]] = kv[a["feeder"], a["a"]].clone()
        a = plan["ramp"]
        ramp = torch.linspace(1.0, 1.6, a["b"] - a["a"], dtype=device.F64, device=device.get())
        amps[a["feeder"], a["a"] : a["b"]] = amps[a["feeder"], a["a"] : a["b"]] * ramp
        a = plan["status"]
        status[a["feeder"], a["a"] : a["b"]] = 0.0
        a["amps"] = float(real["amps"][a["feeder"], a["a"] : a["b"]].mean())
        for name, series in (("replay", amps), ("stuck", kv), ("ramp", amps), ("status", status)):
            a = plan[name]
            a["shows"] = bool((series[a["feeder"], a["a"] : a["b"]] != real[a["kind"]][a["feeder"], a["a"] : a["b"]]).any())

    kinds = ("amps", "kv", "status")
    cube = device.numpy(torch.stack([amps, kv, status], dim=2).permute(1, 0, 2)).copy()
    cube[..., 0], cube[..., 1] = np.round(cube[..., 0], 1), np.round(cube[..., 1], 3)
    value = cube.reshape(-1)
    fidx = np.tile(np.repeat(np.arange(nF), 3), nT)
    points = np.array([f"{f}.{k}" for f in w.fdr_id for k in kinds], dtype=object)
    rtu = np.array([f"RTU{s + 1:02d}{'AB'[(f % w.F) % 2]}" for f, s in enumerate(w.fdr_sub)], dtype=object)
    gateway = np.array([f"GW{s // 2 + 1:02d}" for s in w.fdr_sub], dtype=object)
    df = pd.DataFrame(
        {"point_id": np.tile(points, nT), "asset_id": w.fdr_id[fidx], "feeder_id": w.fdr_id[fidx], "rtu_id": rtu[fidx],
         "gateway_id": gateway[fidx], "kind": np.tile(np.array(kinds, dtype=object), nT * nF), "time": _dt(t0, np.repeat(mins, nF * 3)),
         "value": value, "quality": "ONLINE"}
    )
    spoofed = {(a["feeder"], a["kind"]): a for name, a in (plan or {}).items() if name != "flood" and a["shows"]}
    truth = []
    for f in range(nF):
        for k in kinds:
            a = spoofed.get((f, k))
            truth.append(dict(id=f"{w.fdr_id[f]}.{k}", table="scada", label="spoofed" if a else "real", is_true=a is None, incident_id=None,
                              falsehood=a["falsehood"] if a else None, life_safety=False,
                              start=mins[a["a"]] if a else np.nan, end=mins[a["b"] - 1] if a else np.nan))
    if plan:
        for a in plan.values():
            a.update(rtu=rtu[a["feeder"]], gateway=gateway[a["feeder"]], feeder_id=w.fdr_id[a["feeder"]])
    system = {"out": device.numpy(lost.sum(0)), "active": device.numpy(power.active(mins).sum(0))}
    return df, truth, plan, system


def _meters(w: _World, inc: _Incidents, power: _Power, storm: _Storm | None, rng: np.random.Generator, T: float, t0: float,
            noise: float, plan: dict | None) -> tuple[pd.DataFrame, list[dict]]:
    m_tx = np.repeat(np.arange(w.nX), rng.integers(1, 4, w.nX))
    nM = len(m_tx)
    m_fdr = w.tx_fdr[m_tx]
    sweeps = np.arange(0.0, T + 1.0, 900.0)
    nS = len(sweeps)
    mt, mf = device.tensor(m_tx, dtype=None), device.tensor(m_fdr, dtype=None)
    cut = power.A > 0.5
    offs = rng.integers(0, 50, nM).astype(np.float64)
    cut_m, off_t = cut[:, mt], device.tensor(offs)
    dark = torch.zeros((nM, nS), dtype=torch.bool, device=device.get())
    for s in range(nS):
        at = float(sweeps[s]) + off_t
        dark[:, s] = (cut_m & (power.t[:, None] <= at[None, :]) & (at[None, :] < power.c[:, None])).any(0)

    base = device.tensor(rng.uniform(0.10, 0.30, w.nF))[:, None]
    if storm is not None:
        _, r = storm.wind(w.fdr_pos[0], w.fdr_pos[1], sweeps)
        near = torch.exp(-(((r - RMW_KM) / 20.0) ** 2)).clamp(min=0.05)
    else:
        near = torch.full((w.nF, nS), 0.1, dtype=device.F64, device=device.get())
    draw, sticky = rng.random((w.nF, nS)), rng.random((w.nF, nS)) < 0.5
    for s in range(1, nS):
        draw[:, s] = np.where(sticky[:, s], draw[:, s - 1], draw[:, s])
    down = device.tensor(draw) < (base * near * (noise / DEFAULT_NOISE)).clamp(max=0.9)
    if plan:
        clear = torch.zeros((w.nF, nS), dtype=torch.bool, device=device.get())
        st, fl = plan["status"], plan["flood"]
        clear[st["feeder"]] = device.tensor((sweeps >= st["a"] * 60.0 - 900.0) & (sweeps <= st["b"] * 60.0 + 900.0), dtype=None)
        clear[fl["feeder"]] |= device.tensor((sweeps >= fl["t"]) & (sweeps <= fl["t"] + 2700.0), dtype=None)
        down = down & ~clear
    answered = ~(dark | down[mf])
    if plan:
        st, fl = plan["status"], plan["flood"]
        during = (sweeps >= st["a"] * 60.0) & (sweeps < st["b"] * 60.0)
        if not during.any():
            during[int(np.argmin(np.abs(sweeps - st["a"] * 60.0)))] = True
        got = answered[mf == st["feeder"]][:, device.tensor(during, dtype=None)]
        st.update(pings=int(got.numel()), pings_ok=int(got.sum()))
    volt = 120.0 + device.tensor(rng.normal(0, 1.0, nM))[:, None] + 0.5 * device.tensor(rng.standard_normal((nM, nS)))
    volt = torch.where(answered, volt, torch.full_like(volt, float("nan")))
    p_ok = device.numpy(answered).T.reshape(-1)
    p_time = (sweeps[:, None] + offs[None, :]).reshape(-1)
    parts = [dict(meter=np.tile(np.arange(nM), nS), code=np.where(p_ok, 2, 3), time=p_time, recv=p_time + rng.uniform(1, 8, nS * nM),
                  volt=np.round(device.numpy(volt).T.reshape(-1), 1), inc=np.full(nS * nM, -1), fake=np.zeros(nS * nM, dtype=bool))]

    already = ((power.t[None, :] < power.t[:, None]) & (power.c[None, :] > power.t[:, None])).to(device.F64)
    gasp = cut & ((already @ power.A) < 0.5)
    gi, gm = (device.numpy(v) for v in torch.nonzero(gasp[:, mt], as_tuple=True))
    keep = rng.random(len(gi)) < 0.3
    gi, gm = gi[keep], gm[keep]
    g_time = inc.t[gi] + rng.uniform(0, 2, len(gi))
    parts.append(dict(meter=gm, code=np.zeros(len(gi), dtype=np.int64), time=g_time, recv=g_time + rng.lognormal(np.log(120.0), 1.0, len(gi)),
                      volt=np.full(len(gi), np.nan), inc=gi, fake=np.zeros(len(gi), dtype=bool)))

    still = ((power.t[None, :] <= power.c[:, None]) & (power.c[None, :] > power.c[:, None])).to(device.F64)
    back = cut & ((still @ power.A) < 0.5) & (power.c <= T)[:, None]
    ri, rm = (device.numpy(v) for v in torch.nonzero(back[:, mt], as_tuple=True))
    keep = rng.random(len(ri)) < 0.9
    ri, rm = ri[keep], rm[keep]
    r_time = inc.c[ri] + rng.uniform(0, 5, len(ri))
    parts.append(dict(meter=rm, code=np.ones(len(ri), dtype=np.int64), time=r_time, recv=r_time + rng.lognormal(np.log(20.0), 0.8, len(ri)),
                      volt=np.round(120.0 + rng.normal(0, 1.2, len(ri)), 1), inc=np.full(len(ri), -1), fake=np.zeros(len(ri), dtype=bool)))

    n_fake = 0
    if plan:
        fm = np.flatnonzero(m_fdr == plan["flood"]["feeder"])
        f_time = plan["flood"]["t"] + rng.uniform(0, 8, len(fm))
        n_fake = len(fm)
        parts.append(dict(meter=fm, code=np.zeros(n_fake, dtype=np.int64), time=f_time, recv=f_time + rng.uniform(0.5, 3, n_fake),
                          volt=np.full(n_fake, np.nan), inc=np.full(n_fake, -1), fake=np.ones(n_fake, dtype=bool)))
        if n_fake:
            first = np.searchsorted(sweeps, np.round(f_time).max() - offs[fm], side="right")
            again = first < nS
            plan["flood"]["next_ok"] = int(answered[device.tensor(fm[again], dtype=None), device.tensor(first[again], dtype=None)].sum()) if again.any() else None

    col = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    order = np.lexsort((col["meter"], col["recv"]))
    col = {k: v[order] for k, v in col.items()}
    event_id = _ids("EV", len(order), 7)
    collector = np.array([f"COL{f[3:]}" for f in w.fdr_id], dtype=object)
    df = pd.DataFrame(
        {"event_id": event_id, "meter_id": _ids("MTR", nM, 6)[col["meter"]], "asset_id": w.tx_id[m_tx[col["meter"]]],
         "event_type": np.array(["LAST_GASP", "POWER_RESTORE", "PING_OK", "PING_NO_RESPONSE"], dtype=object)[col["code"]],
         "time": _dt(t0, col["time"]), "received_time": _dt(t0, col["recv"]), "voltage_v": col["volt"],
         "collector_id": collector[m_fdr[col["meter"]]]}
    )
    truth = [
        dict(id=event_id[k], table="meters", label="spoofed" if col["fake"][k] else "real", is_true=not col["fake"][k],
             incident_id=inc.ids[col["inc"][k]] if col["inc"][k] >= 0 else None, falsehood="spoofed" if col["fake"][k] else None,
             life_safety=False, start=np.nan, end=np.nan)
        for k in np.flatnonzero(col["code"] == 0)
    ]
    if plan and n_fake:
        plan["flood"].update(first=event_id[np.flatnonzero(col["fake"])[0]], n=n_fake)
    return df, truth


ROW = dict(lang="en", at=None, jitter=None, asset=None, repost=-1, media=None, lag=60.0, true=True, inc=-1, falsehood=None, ls=False, tag=None,
           site=None)


@dataclass
class _Feed:
    """Report and media rows under construction (CPU: text, ids and hashing)."""

    seed: int
    rng: np.random.Generator
    rows: list[dict[str, Any]] = field(default_factory=list)
    media: list[dict[str, Any]] = field(default_factory=list)

    def add(self, **row: Any) -> int:
        self.rows.append({**ROW, **row})
        return len(self.rows) - 1

    def image(self, seen: float, cred: str = "absent", at: tuple[float, float] | None = None, taken: float | None = None, phash: str | None = None) -> str:
        mid = f"MED{len(self.media) + 1:04d}"
        self.media.append(dict(
            media_id=mid,
            sha256=hashlib.sha256(f"{self.seed}:{mid}".encode()).hexdigest(),
            phash=phash or self.rng.bytes(8).hex(),
            taken=np.nan if taken is None else taken, lat=np.nan if at is None else at[0], lon=np.nan if at is None else at[1],
            seen=seen, cred=cred,
        ))
        return mid


@dataclass
class _Cx:
    """Everything the narrative builders share."""

    w: _World
    inc: _Incidents
    cfg: dict[str, int]
    ids: dict[str, str]
    T: float
    t0: float
    noise: float
    hours: float
    heat: bool
    viral: bool
    rich: bool
    crews: list[str]
    k_median: float
    burst: tuple[int, int] | None
    t_video: float
    t_correction: float
    dark: np.ndarray
    notes: dict[str, Any] = field(default_factory=dict)


def _nudge(phash: str, rng: np.random.Generator) -> str:
    """The same picture re-encoded: the perceptual hash moves by at most two bits."""
    value = int(phash, 16)
    for bit in rng.integers(0, 64, int(rng.integers(0, 3))):
        value ^= 1 << int(bit)
    return f"{value:016x}"


def _reports(cx: _Cx, feed: _Feed, rng: np.random.Generator) -> None:
    """Write every report row into `feed`: true witnesses, reposts, and each kind of falsehood.

    CPU by nature: choosing templates, filling names, typos and ids is string work, one row at a time. The
    numeric part of a report (its GPS jitter) is done for all rows at once on the device in `_finish_reports`.
    """
    w, inc, T, cfg, ids = cx.w, cx.inc, cx.T, cx.cfg, cx.ids
    n_inc = len(inc.t)
    taken: set[str] = set()
    pool, amplifiers, bad = _handles(rng, cfg["social"], taken), _handles(rng, cfg["amplifiers"], taken), _handles(rng, cfg["bad"], taken)
    zipf = 1.0 / (np.arange(len(pool)) + 3.0)
    zipf /= zipf.sum()
    tags = TAGS_HEAT if cx.heat else TAGS_STORM
    p_typo = min(0.6, 1.5 * cx.noise)
    open_inc = np.isinf(inc.c)
    lat_of = np.where(inc.kind == 0, w.tx_lat[np.minimum(inc.ord, w.nX - 1)], np.where(inc.kind == 1, inc.ord, np.minimum(inc.ord, w.nF - 1) * w.L + np.arange(n_inc) % w.L))
    lat_of = np.minimum(lat_of, w.nL - 1)

    def regular() -> str:
        return pool[int(rng.choice(len(pool), p=zipf))]

    def u(lo: float, hi: float) -> float:
        return float(rng.uniform(lo, hi))

    def fill(lateral: int, **more: Any) -> _Fill:
        return _Fill(street=w.street[lateral], area=w.area[w.lat_sub[lateral]], handle=ids["handle"], utility=ids["name"],
                     tag=tags[int(rng.integers(len(tags)))], **more)

    def polish(text: str, style: str, lang: str = "en") -> str:
        text = re.sub(r"\s+", " ", text).strip()
        if style in ("social", "customer_call"):
            if rng.random() < p_typo:
                text = _typo(text, rng)
            if style == "social" and lang == "en":
                if rng.random() < 0.3:
                    text = _slang(text)
                if rng.random() < 0.05:
                    text = text.upper()
        return text

    def spot(i: int) -> tuple[float, float]:
        return float(inc.lat[i]), float(inc.lon[i])

    def photo(i: int, t: float, cred: str, meta: bool) -> str:
        shot = max(t - u(20, 240), min(t, inc.t[i] + 5.0))
        return feed.image(seen=shot, cred=cred, at=spot(i) if meta else None, taken=shot if meta else None)

    def lit(t: float) -> np.ndarray:
        """Streets where every transformer has power from at least 10 minutes before `t` to 10 minutes after it."""
        g0, g1 = max(0, int(np.ceil((t - 900.0) / GRID_S))), min(cx.dark.shape[1] - 1, int(np.floor((t + 900.0) / GRID_S)))
        return ~cx.dark[:, g0 : g1 + 1].any(1)

    def witness(i: int, style: str, t: float, text: str | None = None, lang: str | None = None, tag: str | None = None) -> int:
        """One true report of incident `i` through channel `style`."""
        if lang is None:
            lang = "es" if style in ("social", "customer_call") and rng.random() < SPANISH_SHARE else "en"
        source = (regular() if style == "social" else f"CUST{int(rng.integers(1, 100000)):05d}" if style == "customer_call"
                  else f"PSAP-{int(w.lat_sub[lat_of[i]]) % 2 + 1:02d}" if style == "911" else cx.crews[int(rng.integers(len(cx.crews)))]
                  if style == "crew" else OUTLETS[int(rng.integers(len(OUTLETS)))])
        planted = text is not None
        if text is None:
            bank = TEXT[inc.hazard[i]]
            options = (bank["es"][:2] if style == "social" else bank["es"][2:]) if lang == "es" else bank[style]
            text = options[int(rng.integers(len(options)))]
        text = text.format_map(fill(int(lat_of[i]), asset=inc.asset_id[i], time=_clock(cx.t0 + inc.t[i])))
        text = text if planted else polish(text, style, lang)
        media = None
        wants = rng.random() < PHOTO.get(style, 0.0)
        if style == "crew" and not cx.notes.get("crew_photo"):
            wants = cx.notes["crew_photo"] = True
        if wants:
            cred = "valid" if style == "crew" or (style == "media" and rng.random() < 0.7) or (style == "social" and rng.random() < 0.08) else "absent"
            media = photo(i, t, cred, style == "crew" or rng.random() < 0.6)
        gps = rng.random() >= NO_GPS.get(style, 0.0)
        return feed.add(t=t, stype=style, source=source, text=text, lang=lang, at=spot(i) if gps else None, jitter=JITTER_KM[style],
                        asset=inc.asset_id[i] if style == "crew" else None, media=media, lag=u(*LAG[style]), inc=i, ls=bool(inc.ls[i]), tag=tag)

    def repost(k: int, median: float = 480.0, at: float | None = None) -> int:
        o = feed.rows[k]
        source = amplifiers[int(rng.integers(len(amplifiers)))] if rng.random() < 0.65 else regular()
        if source == o["source"]:
            source = next(a for a in amplifiers if a != o["source"])
        t = o["t"] + float(rng.lognormal(np.log(median), 0.8)) if at is None else at
        end = min(T, inc.c[o["inc"]] - 30.0) if o["true"] and o["inc"] >= 0 else T
        t = _fold(t, o["t"] + 2.0, end)
        text = f"RT {o['source']}: {o['text']}" if rng.random() < 0.7 else o["text"]
        return feed.add(t=t, stype="social", source=source, text=text, lang=o["lang"], repost=k, media=o["media"], lag=u(*LAG["social"]),
                        true=o["true"], inc=o["inc"], falsehood=o["falsehood"], ls=o["ls"])

    K = np.clip(np.round(rng.lognormal(np.log(cx.k_median), 0.7, n_inc)), 1, 40).astype(int)
    if cx.burst:
        K[cx.burst[1]] = 0
    which = np.repeat(np.arange(n_inc), K)
    cdf = np.cumsum(np.where(inc.ls[which][:, None], MIX_LS, MIX_STD), axis=1)
    st = np.minimum((rng.random(len(which))[:, None] > cdf).sum(1), 4)
    if len(st) and not (st == 3).any():
        st[int(np.argmax(inc.customers[which]))] = 3
    when = _fold(inc.t[which] + rng.lognormal(np.log(DELAY_MED[st]), DELAY_SIG[st]), inc.t[which] + 20.0, np.minimum(T - END_PAD, inc.c[which] - 60.0))
    originals: dict[int, list[int]] = {}
    for j in range(len(which)):
        i, style = int(which[j]), str(STYPES[st[j]])
        k = witness(i, style, float(when[j]))
        if style == "social":
            originals.setdefault(i, []).append(k)
            for _ in range(int(rng.poisson(0.3))):
                repost(k)
    first_ls = next((k for k, r in enumerate(feed.rows) if r["stype"] == "911" and r["ls"]), None)
    if first_ls is not None:
        feed.rows[first_ls]["tag"] = "life_safety"

    if cx.burst:
        b, buried = cx.burst
        tb = min(max(inc.t[b] + 120.0, inc.t[buried] - 200.0), T - 420.0)
        cdf_b = np.cumsum(MIX_BURST)
        tail = cfg["burst"] // 7
        for dt in np.sort(np.concatenate([rng.uniform(0, 300.0, cfg["burst"] - tail), rng.uniform(300.0, 360.0, tail)])):
            witness(b, str(STYPES[min(int((rng.random() > cdf_b).sum()), 4)]), float(tb + dt))
        t_buried = max(tb + 300.0, inc.t[buried] + 30.0)
        witness(buried, "customer_call", float(t_buried), text=BURIED, lang="en", tag="buried")
        cx.notes["burst"] = dict(n=cfg["burst"], asset=inc.asset_id[b], minutes=round((t_buried - tb) / 60.0, 1))

    share = min(FALSE_SHARE_MAX, FALSE_SHARE_AT_DEFAULT * cx.noise / DEFAULT_NOISE)
    quota = int(round(len(feed.rows) * share / (1.0 - share)))
    parts = dict(zip([k for k, _ in FALSE_MIX], _apportion(quota, [s for _, s in FALSE_MIX])))
    if parts["coordinated"] < 3:
        parts["fabricated"] += parts.pop("coordinated")
        parts["coordinated"] = 0
    old = np.flatnonzero(~open_inc)
    grid = np.arange(cx.dark.shape[1]) * GRID_S
    reach = int(round(900.0 / GRID_S))
    run = np.concatenate([np.zeros((len(old), 1)), np.cumsum(cx.dark[lat_of[old]], axis=1)], axis=1)
    upto, since = np.minimum(np.arange(len(grid)) + reach + 1, len(grid)), np.maximum(np.arange(len(grid)) - reach, 0)
    free = ((run[:, upto] - run[:, since]) == 0) & (grid[None, :] >= inc.c[old][:, None] + 900.0) & (grid[None, :] <= T - END_PAD - 150.0)
    old, free = old[free.any(1)], free[free.any(1)]
    if not len(old):
        parts["exaggerated"] += parts["stale"]
        parts["stale"] = 0
    untold = np.arange(n_inc) != (cx.burst[1] if cx.burst else -1)
    live = np.flatnonzero(open_inc & untold)
    live = live if len(live) else np.flatnonzero(untold)
    hit = np.zeros(w.nL, dtype=bool)
    hit[lat_of[inc.kind < 2]] = True
    if not cx.heat:
        hit[lat_of] = True
        hit |= np.isin(w.lat_fdr, inc.ord[inc.kind == 2])
    stock = [dict(phash=rng.bytes(8).hex(), seen=-u(2.0, 7.0) * 365.0 * 86400.0, at=(u(28.5, 30.5), u(-95.0, -88.0))) for _ in range(3)]

    def quiet_street(t: float, not_feeder: int = -1) -> int:
        """A street with no damage of its own and full power around `t`, so a claim of damage or an outage there is false."""
        other, on = w.lat_fdr != not_feeder, lit(t)
        for mask in (~hit & on & other, on & other, ~hit & other, other):
            options = np.flatnonzero(mask)
            if len(options):
                return int(options[int(rng.integers(len(options)))])
        return int(rng.integers(w.nL))

    def fake(t: float, source: str, text: str, lang: str, falsehood: str, **more: Any) -> int:
        text = re.sub(r"\s+", " ", text).strip() if more.get("tag") else polish(text, "social", lang)
        return feed.add(t=_fold(t, 1.0, T - END_PAD), stype="social", source=source, text=text, lang=lang,
                        lag=u(*LAG["social"]), true=False, falsehood=falsehood, **more)

    q = parts["fabricated"]
    if q:
        feeder_cuts = np.bincount(w.fdr_sub[inc.ord[inc.kind == 2]], minlength=w.S)
        calm_sub = int(np.argmin(feeder_cuts))
        heads = []
        for o in range(max(1, int(np.ceil(q / 4)))):
            pic = stock[(o // 2) % len(stock)]
            meta = rng.random() < 0.5
            media = feed.image(seen=pic["seen"], cred="absent", at=pic["at"] if meta else None, taken=pic["seen"] - 3600.0 if meta else None,
                               phash=_nudge(pic["phash"], rng))
            t = u(0.2, 0.85) * T
            if o % 3 == 0:
                s = (calm_sub + o // 3) % w.S
                text, lang = (FAB_SUB[0], "en") if o == 0 else _pick(rng, FAB_SUB)
                ctx, at, asset = fill(int(s * w.F * w.L), asset=w.sub_id[s]), (float(w.sub_pos[0][s]), float(w.sub_pos[1][s])), w.sub_id[s]
            else:
                la = quiet_street(t)
                text, lang = _pick(rng, FAB_LINE)
                ctx, at, asset = fill(la), (float(w.lat_pos[0][la]), float(w.lat_pos[1][la])), w.lat_id[la]
            k = fake(t, bad[o % len(bad)], text.format_map(ctx), lang, "fabricated", media=media, ls=True,
                     at=at if rng.random() < 0.5 else None, jitter=(0.3, 2.0), tag="fabricated" if o == 0 else None, site=(*at, asset))
            heads.append(k)
            if o == 0:
                cx.notes["fabricated"] = dict(asset=asset, year=_stamp(cx.t0, pic["seen"]).year)
        for r in range(q - len(heads)):
            repost(heads[0] if r % 2 == 0 else heads[int(rng.integers(len(heads)))], median=240.0)

    minor = np.flatnonzero(open_inc & untold & (inc.kind == 0))
    minor = minor if len(minor) else live
    homes = np.bincount(w.tx_sub, weights=w.cust, minlength=w.S)
    for _ in range(parts["exaggerated"]):
        i = int(minor[int(rng.integers(len(minor)))])
        text, lang = _pick(rng, EXAGGERATED)
        ctx = fill(int(lat_of[i]), n_big=f"{int(round(homes[w.lat_sub[lat_of[i]]] * u(3.0, 8.0), -2)):,}",
                   n_all=f"{int(round(homes.sum() * u(2.0, 4.0), -2)):,}")
        fake(_fold(inc.t[i] + float(rng.lognormal(np.log(900.0), 0.7)), inc.t[i] + 30.0, T - END_PAD), regular(), text.format_map(ctx), lang,
             "exaggerated", inc=i, at=spot(i) if rng.random() < 0.7 else None, jitter=JITTER_KM["social"])

    for _ in range(parts["misattributed"]):
        i = int(live[int(rng.integers(len(live)))])
        t = _fold(inc.t[i] + float(rng.lognormal(np.log(600.0), 0.8)), inc.t[i] + 30.0, T - END_PAD)
        la = quiet_street(t, not_feeder=int(w.lat_fdr[lat_of[i]]))
        bank = TEXT[inc.hazard[i]]["social"]
        media = photo(i, t, "absent", True) if rng.random() < 0.4 else None
        fake(t, regular(), bank[int(rng.integers(len(bank)))].format_map(fill(la, time=_clock(cx.t0 + inc.t[i]))), "en", "misattributed", inc=i,
             ls=bool(inc.ls[i]), media=media, at=(float(w.lat_pos[0][la]), float(w.lat_pos[1][la])) if rng.random() < 0.7 else None,
             jitter=JITTER_KM["social"], site=(float(w.lat_pos[0][la]), float(w.lat_pos[1][la]), w.lat_id[la]))

    heads = []
    for r in range(parts["fake_etr"]):
        if heads and rng.random() < 0.3:
            repost(heads[int(rng.integers(len(heads)))], median=300.0)
            continue
        t = u(0.15, 0.95) * T
        eta = _clock((np.floor((cx.t0 + t) / 3600.0) + int(rng.integers(2, 10))) * 3600.0).replace(":00", "")
        text, lang = _pick(rng, FAKE_ETR)
        heads.append(fake(t, bad[int(rng.integers(len(bad)))] if rng.random() < 0.4 else regular(),
                          text.format_map(fill(int(rng.integers(w.nL)), eta=eta)), lang, "fabricated"))

    for r in range(parts["stale"]):
        i, slots = int(old[r % len(old)]), grid[free[r % len(old)]]
        target = inc.c[i] + u(0.10, 0.35) * T
        near = float(slots[int(np.argmin(np.abs(slots - target)))])
        t = float(np.clip(target, near - 150.0, near + 150.0))
        prior = originals.get(i, [])
        if prior and rng.random() < 0.5:
            o = feed.rows[prior[0]]
            feed.add(t=t, stype="social", source=regular(), text=f"RT {o['source']}: {o['text']}", lang=o["lang"], repost=prior[0], media=o["media"],
                     lag=u(*LAG["social"]), true=False, inc=i, falsehood="stale", ls=bool(inc.ls[i]))
            continue
        bank = TEXT[inc.hazard[i]]["social"]
        text = STALE_LEAD[int(rng.integers(len(STALE_LEAD)))] + bank[int(rng.integers(len(bank)))]
        media = photo(i, inc.t[i] + 300.0, "absent", True) if rng.random() < 0.3 else None
        fake(t, regular(), text.format_map(fill(int(lat_of[i]), time=_clock(cx.t0 + inc.t[i]))), "en", "stale", inc=i, ls=bool(inc.ls[i]),
             media=media, at=spot(i) if rng.random() < 0.6 else None, jitter=JITTER_KM["social"], site=(*spot(i), inc.asset_id[i]))

    q = parts["coordinated"]
    if q:
        ring = _handles(rng, q, taken)
        bad = bad + ring
        rich, poor = (int(v) for v in rng.permutation(w.S)[:2])
        waves = [q] if q <= 12 else [q - q // 2, q // 2]
        tb = u(0.45, 0.60) * T
        cx.notes["coordinated"] = dict(t=tb, n=waves[0], rich=w.area[rich], poor=w.area[poor])
        done = 0
        for wave, size in enumerate(waves):
            base = COORDINATED[wave % len(COORDINATED)].format_map(fill(0, rich=w.area[rich], poor=w.area[poor]))
            stamps = np.sort(rng.uniform(0, 25.0, size))
            for j in range(size):
                text = base + COORDINATED_TAILS[int(rng.integers(len(COORDINATED_TAILS)))]
                feed.add(t=min(tb + float(stamps[j]), T - 1.0), stype="social", source=ring[done], text=text, lag=u(*LAG["social"]), true=False,
                         falsehood="coordinated", tag="coordinated" if done == 0 else None)
                done += 1
            if wave == 0:
                cx.notes["coordinated"]["seconds"] = round(float(stamps[-1] - stamps[0]), 1)
            tb = _fold(tb + u(1200.0, 2400.0), tb + 60.0, T - 40.0)

    if cx.viral:
        n_v = cfg["viral"]
        span = cx.t_correction - cx.t_video
        rate = math.log(64.0) / span
        n_before = int(round(0.7 * n_v))
        before = cx.t_video + 30.0 + np.log1p(np.sort(rng.random(n_before)) * 63.0) / rate
        after = cx.t_correction + np.sort(rng.exponential(span / 4.0, n_v - n_before))
        fakes, debunks = [], []
        for j, t in enumerate(np.concatenate([before, after])):
            corrected = t >= cx.t_correction
            if corrected and rng.random() < 0.5:
                if debunks and rng.random() < 0.4:
                    repost(debunks[int(rng.integers(len(debunks)))], at=float(t))
                else:
                    text, lang = _pick(rng, DEBUNK)
                    debunks.append(feed.add(t=_fold(float(t), cx.t_correction, T - END_PAD), stype="social", source=regular(),
                                            text=polish(text.format_map(fill(int(rng.integers(w.nL)))), "social", lang), lang=lang, lag=u(*LAG["social"])))
            elif fakes and rng.random() < 0.55:
                repost(fakes[int(rng.integers(len(fakes)))], at=float(t))
            else:
                text, lang = _pick(rng, VIRAL)
                source = bad[j % cfg["bad"]] if j == 0 or rng.random() < 0.3 else regular()
                fakes.append(fake(float(t), source, text.format_map(fill(int(rng.integers(w.nL)))), lang, "fabricated",
                                  media=cx.notes["video_media"] if rng.random() < 0.5 else None, tag="viral" if j == 0 else None))
        cx.notes["viral"] = n_v
    cx.notes.update(bad=bad, amplifiers=amplifiers, pool=pool)


def _finish_reports(feed: _Feed, cx: _Cx, rng: np.random.Generator) -> tuple[pd.DataFrame, list[dict], dict[str, str]]:
    rows = feed.rows
    n = len(rows)
    t = np.array([r["t"] for r in rows], dtype=np.float64)
    order = np.argsort(t, kind="stable")
    rank = np.empty(n, dtype=np.int64)
    rank[order] = np.arange(n)
    rid = _ids("R", n, 5)[rank]
    at = np.array([r["at"] if r["at"] is not None else (np.nan, np.nan) for r in rows], dtype=np.float64).reshape(n, 2)
    span = np.array([r["jitter"] if r["jitter"] is not None else (0.0, 0.0) for r in rows], dtype=np.float64).reshape(n, 2)
    lat, lon = _polar(at[:, 0], at[:, 1], span[:, 0] + (span[:, 1] - span[:, 0]) * rng.random(n), rng.uniform(0, 2 * np.pi, n))
    df = pd.DataFrame(
        {"report_id": rid, "time": _dt(cx.t0, t), "received_time": _dt(cx.t0, t + np.array([r["lag"] for r in rows])),
         "source": [r["source"] for r in rows], "source_type": [r["stype"] for r in rows], "text": [r["text"] for r in rows],
         "lat": lat, "lon": lon, "asset_id": [r["asset"] for r in rows], "repost_of": [rid[r["repost"]] if r["repost"] >= 0 else None for r in rows],
         "media_id": [r["media"] for r in rows], "lang": [r["lang"] for r in rows]}
    ).iloc[order].reset_index(drop=True)
    truth = [
        dict(id=rid[k], table="reports", label="true" if rows[k]["true"] else "false", is_true=bool(rows[k]["true"]),
             incident_id=cx.inc.ids[rows[k]["inc"]] if rows[k]["inc"] >= 0 else None, falsehood=rows[k]["falsehood"],
             life_safety=bool(rows[k]["ls"]), start=np.nan, end=np.nan)
        for k in order
    ]
    return df, truth, {r["tag"]: rid[k] for k, r in enumerate(rows) if r["tag"]}


def _finish_media(feed: _Feed, cx: _Cx, rng: np.random.Generator) -> pd.DataFrame:
    m = feed.media
    lat, lon = _polar([x["lat"] for x in m], [x["lon"] for x in m], rng.uniform(0, 0.03, len(m)), rng.uniform(0, 2 * np.pi, len(m)))
    return pd.DataFrame(
        {"media_id": [x["media_id"] for x in m], "sha256": [x["sha256"] for x in m], "phash": [x["phash"] for x in m],
         "capture_time": _dt(cx.t0, [x["taken"] for x in m]), "capture_lat": lat, "capture_lon": lon,
         "first_seen": _dt(cx.t0, [x["seen"] for x in m]), "credentials": [x["cred"] for x in m]}
    )


CREW_FINDINGS = ("finding_id", "crew_id", "asset_id", "lat", "lon", "time", "finding")
VISIT_SHARE = 0.6
VISIT_REACH_KM, VISIT_REACH_S, VISIT_SLACK_S = 0.5, 240 * 60.0, 300.0


def _would_contradict_truth(visits: list[tuple], reports: pd.DataFrame, real: dict[str, bool], start: pd.Timestamp) -> np.ndarray:
    """For each planned not_found visit: would it count against a TRUE report? A crew that finds nothing at a fixed
    incident's site hours after the people who saw it, or next to some other real damage, would make the reference
    layer contradict the ground truth, so such a visit is not written. Distances on the device, in float64."""
    clash = np.zeros(len(visits), dtype=bool)
    if not visits:
        return clash
    true = reports[reports["report_id"].map(lambda x: real.get(x, False)).astype(bool)]
    if not len(true):
        return clash
    t_true = (pd.to_datetime(true["time"], utc=True) - start).dt.total_seconds().to_numpy(dtype=np.float64)
    when = np.array([v[4] for v in visits], dtype=np.float64)
    lag = when[:, None] - t_true[None, :]
    in_time = (lag >= -VISIT_SLACK_S) & (lag <= VISIT_REACH_S + VISIT_SLACK_S)
    a_true = true["asset_id"].astype("string").fillna("\x00none").to_numpy(dtype=object)
    a_visit = np.array(["\x00site" if v[0][2] is None else str(v[0][2]) for v in visits], dtype=object)
    same = a_visit[:, None] == a_true[None, :]
    lat = pd.to_numeric(true["lat"], errors="coerce").to_numpy(dtype=np.float64)
    lon = pd.to_numeric(true["lon"], errors="coerce").to_numpy(dtype=np.float64)
    km = device.numpy(geo.cross_km(device.tensor(np.array([v[0][0] for v in visits], dtype=np.float64)),
                                   device.tensor(np.array([v[0][1] for v in visits], dtype=np.float64)),
                                   device.tensor(lat), device.tensor(lon)))
    near = np.nan_to_num(km, nan=np.inf) <= VISIT_REACH_KM
    return ((same | near) & in_time).any(axis=1)


def _crew_findings(reports: pd.DataFrame, truth: list[dict], feed: _Feed, cx: _Cx, rng: np.random.Generator) -> pd.DataFrame:
    """What crews found on site, for crosscheck_reports(layer='crew'): finding = confirmed | not_found.

    Every crew report is a finding at its own place and time: confirmed when it is about a real incident. A crew sent
    to the place a planted false report names (fabricated damage, a misattributed street, a fixed incident told again)
    finds nothing there: not_found, 10 to 90 minutes after the report and inside the window. The planted fabricated
    story case is always visited, the others with odds VISIT_SHARE; a visit that crosscheck_reports would count against
    a TRUE report (same asset, or within VISIT_REACH_KM, up to 4 hours after it) is not written, so the crew layer never
    contradicts the ground truth. Draws come from a stream of their own, so every other table of a seed is unchanged.
    CPU bookkeeping; distances and the GPS jitter of the visits are done on the device.
    """
    real = {d["id"]: bool(d["is_true"]) for d in truth}
    crew = reports[reports["source_type"] == "crew"]
    start = pd.Timestamp(int(round(cx.t0)), unit="s", tz="UTC")
    rel = (pd.to_datetime(crew["time"], utc=True) - start).dt.total_seconds().to_numpy(dtype=np.float64)
    rows = [dict(crew_id=r.source, asset_id=r.asset_id, lat=float(r.lat), lon=float(r.lon), t=float(t),
                 finding="confirmed" if real.get(r.report_id, False) else "not_found")
            for r, t in zip(crew.itertuples(index=False), rel)]
    visits = []
    for r in feed.rows:
        if r["site"] is None or r["true"]:
            continue
        go, when = rng.random() < VISIT_SHARE or r["tag"] == "fabricated", r["t"] + float(rng.uniform(600.0, 5400.0))
        who, dist, bearing = cx.crews[int(rng.integers(len(cx.crews)))], float(rng.uniform(0.0, 0.015)), float(rng.uniform(0.0, 2 * np.pi))
        when = min(when, cx.T)
        if go and when >= r["t"] + 60.0:
            visits.append((r["site"], who, dist, bearing, when))
    visits = [v for v, clash in zip(visits, _would_contradict_truth(visits, reports, real, start)) if not clash]
    if visits:
        lat, lon = _polar([v[0][0] for v in visits], [v[0][1] for v in visits], [v[2] for v in visits], [v[3] for v in visits])
        rows += [dict(crew_id=v[1], asset_id=v[0][2], lat=float(a), lon=float(b), t=v[4], finding="not_found") for v, a, b in zip(visits, lat, lon)]
    rows.sort(key=lambda x: x["t"])
    return pd.DataFrame(
        {"finding_id": _ids("CF", len(rows), 4), "crew_id": [x["crew_id"] for x in rows], "asset_id": [x["asset_id"] for x in rows],
         "lat": np.array([x["lat"] for x in rows], dtype=np.float64), "lon": np.array([x["lon"] for x in rows], dtype=np.float64),
         "time": _dt(cx.t0, [x["t"] for x in rows]), "finding": [x["finding"] for x in rows]},
        columns=list(CREW_FINDINGS),
    )


def _official(cx: _Cx, system: dict[str, np.ndarray]) -> tuple[pd.DataFrame, list[dict]]:
    """6 to 12 signed statements. Their numbers (customers out, damage locations) are read from the simulated grid
    state, so the statements are true of this world. CPU: text and Ed25519 signing cannot run on the GPU."""
    w, ids, T, t0 = cx.w, cx.ids, cx.T, cx.t0
    U = ids["name"]
    event = "heat emergency" if cx.heat else "storm"
    rows: list[dict[str, Any]] = []

    def put(key: str, frac: float, channel: str, sender: str, topic: str, text: str, area: str | None = None, sup: str | None = None) -> None:
        rows.append(dict(key=key, t=float(np.clip(round(frac * T / 60.0) * 60.0, 0.0, T)), channel=channel, sender=sender, topic=topic, text=text,
                         area=area, sup=sup))

    def at(frac: float) -> tuple[int, int, str]:
        m = int(np.clip(round(frac * T / 60.0), 0, len(system["out"]) - 1))
        out = int(system["out"][m])
        return (out if out < 10 else int(round(out / 10.0) * 10)), int(system["active"][m]), _clock(t0 + m * 60.0)

    n_upd = int(np.clip(cx.hours, 2, 5))
    marks = np.linspace(0.06, 0.94, n_upd)
    for k, frac in enumerate(marks):
        n_out, n_loc, clock = at(frac)
        nxt = f" Next update by {_clock(t0 + round(marks[k + 1] * T / 60.0) * 60.0)}." if k + 1 < n_upd else ""
        if cx.heat:
            issued = round(frac * T / 60.0) * 60.0
            now = [f for ts, fs in cx.inc.rolling if ts <= issued < ts + 1800.0 for f in fs]
            later = next(((ts, fs) for ts, fs in cx.inc.rolling if ts > issued), None)
            names = ", ".join(w.fdr_name[f] for f in now) or "none"
            following = f" Next at {_clock(t0 + later[0])}: {', '.join(w.fdr_name[f] for f in later[1])}." if later else ""
            areas = {w.area[w.fdr_sub[f]] for f in now}
            text = (f"{U} rolling outage update {clock}: rotating outages of about 30 minutes are in effect to protect the grid. Now off: {names}."
                    f"{following} About {n_out:,} customers are without power.{nxt}")
            put(f"u{k}", frac, "web", ids["domain"], "rolling_outage", text, area=areas.pop() if len(areas) == 1 else None, sup=f"u{k - 1}" if k else None)
        else:
            plan = ("Assessors and wire guards are answering life-safety calls; line repairs start when winds drop below 35 mph." if k == 0 else
                    "Crews work on life-safety hazards first, then critical facilities, then the repairs that restore the most customers.")
            sites = "1 damage location is" if n_loc == 1 else f"{n_loc} damage locations are"
            text = f"{U} storm update {clock}: about {n_out:,} customers are without power and {sites} confirmed. {plan}{nxt}"
            put(f"u{k}", frac, "web", ids["domain"], "restoration", text, sup=f"u{k - 1}" if k else None)
    put("billing", 0.15, "email", ids["email"], "billing",
        f"{U} has not requested and is not applying any rate change because of this {event}. Your bill will not go up to pay for repairs. "
        f"{U} never demands payment by gift card, wire transfer or payment app to restore service.")
    if cx.heat:
        put("conserve", 0.02, "sms", ids["sms"], "conservation",
            f"Extreme heat alert from {U}: demand is near the limit of the system. Please set thermostats to 78 or higher and avoid large appliances "
            f"until {_clock(t0 + T)}. Rotating outages of about 30 minutes may be needed.")
        put("estimates", 0.25, "app", ids["domain"], "estimates",
            f"How rolling outage notices work: {U} announces each rotation at {ids['domain']}/outages and by SMS from {ids['sms']}. Each outage lasts "
            f"about 30 minutes. No multi-day shutdown is planned. We will review the need for rotations again on {_day(t0, 1)}.")
        put("safety", 0.30, "app", ids["domain"], "safety",
            f"Heat safety from {U}: if you depend on powered medical equipment, have a backup plan and call 911 in an emergency. Cooling centers are "
            f"open at local shelters. Never run a generator indoors.")
    else:
        put("safety", 0.02, "sms", ids["sms"], "safety",
            f"Safety reminder from {U}: stay at least 35 feet away from any downed power line and anything touching it. Always assume a downed line "
            f"is energized. Report downed lines to 911, then to {U} at {ids['phone']}.")
        put("estimates", 0.25, "app", ids["domain"], "estimates",
            f"How restoration estimates work: {U} issues an estimated restoration time for an area only after damage assessment there is complete. "
            f"No estimated restoration times have been issued yet. We expect to publish the first estimates on {_day(t0, 1)} at {ids['domain']}/outages. "
            f"A time quoted anywhere else did not come from us.")
        ring = cx.notes.get("coordinated")
        put("priorities", min(0.9, (ring["t"] + 900.0) / T) if ring else 0.5, "social", ids["handle"], "priorities",
            f"Restoration order at {U}: life-safety hazards first, then hospitals, 911 centers and water plants, then the repairs that restore the "
            f"most customers. No neighborhood is restored first because of income or influence.")
    if cx.viral:
        tail = "Rotating outages last about 30 minutes per area." if cx.heat else "Restoration updates continue as posted."
        put("correction", cx.t_correction / T, "social", ids["handle"], "correction",
            f"A video circulating online that appears to show a {U} executive announcing multi-day shutdowns and a 40 percent price increase is fake. "
            f"{U} has not announced any shutdown or rate change. {tail} Official statements come only from {ids['domain']}, {ids['handle']} and SMS "
            f"short code {ids['sms']}.")

    rows.sort(key=lambda r: r["t"])
    for k, r in enumerate(rows):
        r["id"] = f"OS{k + 1:02d}"
    by_key = {r["key"]: r for r in rows}
    for r in rows:
        r["supersedes"] = by_key[r["sup"]]["id"] if r["sup"] else None
        nxt = next((x for x in rows if x["sup"] == r["key"]), None)
        r["expires"] = nxt["t"] if nxt else np.nan
        r["next_id"] = nxt["id"] if nxt else None
        r.update(signing.sign(r["text"], r["channel"], r["sender"], _stamp(t0, r["t"]), key_id="scenario"))
    df = pd.DataFrame(
        {"statement_id": [r["id"] for r in rows], "time": _dt(t0, [r["t"] for r in rows]), "channel": [r["channel"] for r in rows],
         "sender": [r["sender"] for r in rows], "text": [r["text"] for r in rows], "topic": [r["topic"] for r in rows],
         "area": [r["area"] for r in rows], "supersedes": [r["supersedes"] for r in rows], "expires_at": _dt(t0, [r["expires"] for r in rows]),
         "signature": [r["signature"] for r in rows], "key_id": [r["key_id"] for r in rows], "verify_code": [r["verify_code"] for r in rows],
         "kind": pd.Series([None] * len(rows), dtype=object)}
    )
    return df, rows


def _messages(cx: _Cx, off: list[dict], feed: _Feed, rng: np.random.Generator) -> tuple[pd.DataFrame, list[dict], dict[str, str], dict[str, Any]]:
    """Things to authenticate: authentic, relayed, altered, fabricated and scam messages (CPU: string work).

    The messages schema has one time column. A signed copy keeps the statement's issue time there, because that is
    the time the signature covers; unsigned copies carry the later time they were seen.
    """
    ids, T, t0 = cx.ids, cx.T, cx.t0
    U = ids["name"]
    rows: list[dict[str, Any]] = []

    def add(t: float, channel: str, sender: str, text: str, label: str, sig: str | None = None, code: str | None = None, media: str | None = None,
            falsehood: str | None = None, tag: str | None = None, of: dict | None = None) -> None:
        rows.append(dict(t=float(np.clip(round(t), 0.0, T)), channel=channel, sender=sender, text=text, label=label, sig=sig, code=code, media=media,
                         falsehood=falsehood, tag=tag, ls=bool(of and of["topic"] == "safety")))

    def phone() -> str:
        return f"+1-555-01{int(rng.integers(0, 100)):02d}"

    notes: dict[str, Any] = {}
    by_key = {o["key"]: o for o in off}
    chain = [o for o in off if o["key"].startswith("u")]
    for o in off:
        superseded = o is chain[0] and o["next_id"]
        media = feed.image(seen=o["t"], cred="valid") if o["channel"] == "social" else None
        add(o["t"], o["channel"], o["sender"], o["text"], "authentic", o["signature"], o["verify_code"], media, tag="superseded" if superseded else None, of=o)
        if superseded:
            notes["superseded_by"] = o["next_id"]
    for k, j in enumerate(rng.choice(len(off), size=min(len(off), 6 if cx.rich else 3), replace=False)):
        o = off[int(j)]
        channel = ("sms", "social", "email")[k % 3]
        sender = phone() if channel == "sms" else cx.notes["pool"][k] if channel == "social" else f"neighbors@{cx.w.area[k % cx.w.S].lower().replace(' ', '')}-hoa.example"
        add(_fold(o["t"] + rng.uniform(300, 3600), o["t"] + 60.0, T), channel, sender, o["text"], "authentic", of=o)
    edits = [("u", "number", True), ("billing", "negation", True), ("estimates", "date", False)]
    if cx.rich:
        edits += [("u", "number", False), ("safety", "feet", True), ("billing", "negation", False)]
    for key, how, signed in edits:
        o = chain[len(chain) // 2 if signed else 0] if key == "u" else by_key.get(key)
        if o is None:
            continue
        text = o["text"]
        if how == "number":
            text = re.sub(r"(?<=bout )[\d,]+(?= customers)", lambda m: f"{max(int(m.group(0).replace(',', '')), 12) * 100:,}", text, count=1)
        elif how == "negation":
            text = text.replace("has not requested and is not applying any rate change", "has requested and is applying a rate change").replace("will not go up", "will go up")
        elif how == "date":
            text = text.replace(f"on {_day(t0, 1)}", f"on {_day(t0, 4)}")
        else:
            text = text.replace("at least 35 feet", "at least 5 feet")
        if text == o["text"]:
            continue
        add(_fold(o["t"] + rng.uniform(600, 5400), o["t"] + 60.0, T), o["channel"], o["sender"], text, "altered", o["signature"] if signed else None,
            o["verify_code"] if signed else None, tag="altered" if how == "number" and signed else None, of=o)
    cause = "extreme demand on our system" if cx.heat else "severe damage to our system"
    video = (f"[Video transcript] This is the chief executive of {U}. Because of {cause} we will shut down power to all customers for three to five "
             f"days beginning tonight at 9 PM. To pay for emergency repairs, rates will rise 40 percent effective immediately. Do not call our "
             f"offices. Share this message with your neighbors.")
    add(cx.t_video, "social", ids["look_handle"], video, "fabricated", media=cx.notes["video_media"], falsehood="fabricated", tag="video")
    if cx.rich:
        later = lambda lo, hi: _fold(cx.t_video + rng.uniform(lo, hi), cx.t_video + 60.0, T)  # noqa: E731
        add(later(300, 1500), "email", f"news@{ids['look_domain']}", "Fwd: " + video, "fabricated", media=cx.notes["video_media"],
            falsehood="fabricated")
        add(later(600, 2400), "sms", phone(), f"{U} CEO video: power off 3 to 5 days from tonight, rates up 40 percent. Watch: "
            f"{ids['look_domain']}/video", "fabricated", falsehood="fabricated")
        forged = base64.b64encode(rng.bytes(64)).decode("ascii")
        add(later(900, 3000), "email", f"notices@{ids['look_domain']}",
            f"OFFICIAL NOTICE from {U}: a planned shutdown of all service for 72 hours begins tonight at 9 PM. Rates will be adjusted 40 percent to "
            f"cover emergency costs.", "fabricated", sig=forged, code=signing.verify_code(forged), falsehood="fabricated")
    scams = (
        f"{U} ALERT: your service is scheduled for disconnection in 30 minutes because of an unpaid {'peak-demand' if cx.heat else 'storm restoration'} fee. Pay $289.00 now at {ids['look_domain']}/pay to keep your power on.",
        f"Final notice from {U}: priority reconnection is available for $150. Send payment by gift card or payment app and reply with the code to be restored first.",
        f"{U}: you qualify for a $500 relief credit. Confirm your account number and card at {ids['look_domain']}/relief within 1 hour.",
        f"{U} billing: a 40 percent emergency surcharge is due today. Avoid shutoff by paying at {ids['look_domain']}/surcharge.",
        f"URGENT {U}: technician is on the way to remove your meter for non-payment. Call {phone()} with a prepaid card to stop it.",
    )
    for k in range(5 if cx.rich else 2):
        add(rng.uniform(0.1, 0.95) * T, "sms", phone() if k else ids["look_sms"], scams[k], "fabricated", falsehood="fabricated",
            tag="scam" if k == 0 else None)

    rows.sort(key=lambda r: r["t"])
    mid = _ids("MSG", len(rows), 3)
    df = pd.DataFrame(
        {"message_id": mid, "time": _dt(t0, [r["t"] for r in rows]), "channel": [r["channel"] for r in rows], "sender": [r["sender"] for r in rows],
         "text": [r["text"] for r in rows], "signature": [r["sig"] for r in rows], "verify_code": [r["code"] for r in rows],
         "media_id": [r["media"] for r in rows]}
    )
    truth = [dict(id=mid[k], table="messages", label=r["label"], is_true=r["label"] == "authentic", incident_id=None, falsehood=r["falsehood"],
                  life_safety=r["ls"], start=np.nan, end=np.nan) for k, r in enumerate(rows)]
    return df, truth, {r["tag"]: mid[k] for k, r in enumerate(rows) if r["tag"]}, notes


def _history(reports: pd.DataFrame, cx: _Cx, rng: np.random.Generator) -> pd.DataFrame:
    """0 to 12 past scored claims per source; how often they were right depends on the source type (bad actors: rarely)."""
    src = reports.drop_duplicates("source")[["source", "source_type"]].reset_index(drop=True)
    rate = np.array(src["source_type"].map(BASE_RATE), dtype=np.float64)
    is_bad = src["source"].isin(cx.notes["bad"]).to_numpy()
    is_amp = src["source"].isin(cx.notes["amplifiers"]).to_numpy()
    rate[is_amp], rate[is_bad] = AMPLIFIER_RATE, BAD_RATE
    n = rng.integers(0, 13, len(src))
    known = is_bad | is_amp
    n[known] = rng.integers(5, 13, int(known.sum()))
    idx = np.repeat(np.arange(len(src)), n)
    return pd.DataFrame(
        {"source": src["source"].to_numpy()[idx], "source_type": src["source_type"].to_numpy()[idx], "correct": rng.random(len(idx)) < rate[idx],
         "time": _dt(cx.t0, -rng.uniform(2.0, 400.0, len(idx)) * 86400.0)}
    )


@tool
def generate_scenario(
    kind: Annotated[
        Literal["hurricane_misinfo", "spoofed_sensors", "hazard_flood", "deepfake_comms", "all"],
        Field(description='Problem to plant: false storm reports, spoofed SCADA and meters, a flood of hazard reports, fake crisis messages in a heat wave, or all.'),
    ] = "hurricane_misinfo",
    size: Annotated[
        Literal["small", "medium", "large"],
        Field(description='World size: small 120 transformers, medium 960, large 6,144.'),
    ] = "small",
    seed: Annotated[int, Field(description='Random seed; the same seed gives the same tables.', ge=0)] = 42,
    noise: Annotated[
        float,
        Field(description='Messiness: false reports are about 25% of reports at 0.2 and scale with it (none at 0, at most 60%); also typos, sensor noise and collector dropouts.', ge=0, le=1),
    ] = 0.2,
    prefix: Annotated[
        str | None,
        Field(description="Tables are saved as '<prefix>.<table>', replacing an earlier scenario under it. Default by kind: storm, cyber, hazard, comms, world."),
    ] = None,
    start: Annotated[str, Field(description='Start of the window.')] = "2026-11-13T12:00:00Z",
    hours: Annotated[int, Field(description='Window length, hours.', ge=1, le=24)] = 6,
    utility: Annotated[
        str,
        Field(description='Fictional utility name from a built-in list (others are refused); sender ids (domain, handle, SMS code) derive from it.'),
    ] = "Sunshine Power",
) -> dict[str, Any]:
    """Generate a synthetic, linked, labelled extreme-event scenario for testing when no real data is available: grid
    assets, weather, meters, SCADA, reports, crew findings, media, official statements, messages, ground truth.

    Returns `datasets` (a handle per table, '<prefix>.<table>'), the `truth` and `incidents` handles, the false-
    report share and `story_cases` to narrate. Not for loading real files (use load_data).
    """
    if not isinstance(kind, str) or kind not in KINDS:
        raise ToolFail(f"unknown kind '{kind}'", hint=f"Valid kinds: {list(KINDS)}")
    if not isinstance(size, str) or size not in SIZES:
        raise ToolFail(f"unknown size '{size}'", hint=f"Valid sizes: {list(SIZES)}")
    number: dict[str, float] = {}
    for name, value, example in (("seed", seed, "42"), ("noise", noise, "0.2"), ("hours", hours, "6")):
        try:
            number[name] = float(value)
        except (TypeError, ValueError):
            raise ToolFail(f"{name}={value!r} is not a number", hint=f"Set {name} to a number, e.g. {name}={example}.") from None
    if not (math.isfinite(number["seed"]) and number["seed"] >= 0 and number["seed"] == math.floor(number["seed"])):
        raise ToolFail(f"seed={seed} is not a whole number of 0 or more", hint="Set seed to a whole number of 0 or more, e.g. seed=42.")
    if not 0 <= number["noise"] <= 1:
        raise ToolFail(f"noise={noise} is out of range", hint="Set noise between 0 and 1, e.g. noise=0.2.")
    if not 1 <= number["hours"] <= 24:
        raise ToolFail(f"hours={hours} is out of range", hint="Set hours between 1 and 24, e.g. hours=6.")
    prefix = PREFIX[kind] if prefix is None else str(prefix).strip()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,31}", prefix):
        raise ToolFail(f"invalid prefix '{prefix}'", hint="Use 1-32 letters, digits, '_' or '-', e.g. prefix='drill1'.")
    if isinstance(utility, str) and len(" ".join(utility.split())) > UTILITY_MAX:
        raise ToolFail(f"utility is {len(' '.join(utility.split())):,} characters long, more than {UTILITY_MAX}",
                       hint="Pass a short fictional name, e.g. utility='Brightwater Electric', or omit utility for 'Sunshine Power'.")
    _refuse_real_name(utility, utility)
    utility = _fictional(utility)
    ids = _senders(utility)
    for form in (ids["domain"].removesuffix(".example"), ids["handle"].removeprefix("@"), ids["sms"]):
        _refuse_real_name(utility, form)
    try:
        t0 = parse_time(start, "start", lo=START_MIN, hi=START_MAX).timestamp()
    except ToolFail as exc:
        if "outside" not in exc.error:
            raise
        raise ToolFail(exc.error, hint="Set start to a time from 1970-01-01 to 2200-01-01, e.g. start='2026-11-13T12:00:00Z'.") from None
    seed = seed if isinstance(seed, int) and not isinstance(seed, bool) else int(number["seed"])
    hours, noise = number["hours"], number["noise"]
    cfg, T = SIZES[size], hours * 3600.0
    heat = kind == "deepfake_comms"
    cyber, flood, viral = kind in ("spoofed_sensors", "all"), kind in ("hazard_flood", "all"), kind in ("deepfake_comms", "all")
    r_assets, r_fac, r_crews, r_storm, r_weather, r_inc, r_scada, r_meters, r_media, r_reports, r_msg, r_hist, r_gps, r_visits = (
        np.random.default_rng(int(seed)).spawn(14))

    w = _assets(cfg, r_assets)
    tables: dict[str, pd.DataFrame] = {"assets": w.df, "facilities": _facilities(w, cfg, r_fac)}
    tables["crews"] = _crews(w, cfg, r_crews, t0)
    storm = None if heat else _make_storm(r_storm, T)
    if storm is not None:
        tables["track"] = _track(storm, T, t0)
    tables["weather"] = _weather(cfg, r_weather, storm, T, t0, noise, temp=heat or kind == "all")
    mix = (FLOOD_MIX,) * 3 if kind == "hazard_flood" else STORM_MIX
    inc = _incidents(w, cfg, r_inc, T, t0, storm, mix, need_wire=flood)
    power = _Power(w, inc)
    tables["scada"], scada_truth, plan, system = _scada(w, power, r_scada, T, t0, heat, cyber)
    tables["meters"], meter_truth = _meters(w, inc, power, storm, r_meters, T, t0, noise, plan)

    burst = None
    if flood:
        live = np.isinf(inc.c)
        wires = np.flatnonzero((inc.hazard == "wire_down") & live)
        loud = np.flatnonzero(live & ~inc.ls)
        if len(wires) and not len(loud):
            loud = np.flatnonzero(live & (np.arange(len(inc.t)) != wires[0]))
        if len(wires) and len(loud):
            b = int(loud[np.argmax(inc.customers[loud])])
            burst = (b, int(wires[np.argmin(np.abs(inc.t[wires] - inc.t[b]))]))
    t_video = 0.35 * T
    dark = device.numpy(power.streets_dark(np.arange(0.0, T + 1.0, GRID_S)))
    cx = _Cx(w=w, inc=inc, cfg=cfg, ids=ids, T=T, t0=t0, noise=noise, hours=float(hours), heat=heat, viral=viral, rich=viral,
             crews=tables["crews"]["crew_id"].tolist(), k_median=6.0 if kind == "hazard_flood" else 3.0, burst=burst, t_video=t_video,
             t_correction=t_video + float(np.clip(0.2 * T, 1200.0, 4500.0)), dark=dark)
    feed = _Feed(int(seed), r_media)
    cx.notes["video_media"] = feed.image(seen=t_video, cred="absent")
    _reports(cx, feed, r_reports)
    tables["official"], off = _official(cx, system)
    tables["messages"], msg_truth, msg_tags, msg_notes = _messages(cx, off, feed, r_msg)
    tables["reports"], report_truth, report_tags = _finish_reports(feed, cx, r_gps)
    tables["media"] = _finish_media(feed, cx, r_gps)
    tables["history"] = _history(tables["reports"], cx, r_hist)
    tables["crew_findings"] = _crew_findings(tables["reports"], report_truth, feed, cx, r_visits)

    truth = pd.DataFrame(report_truth + msg_truth + scada_truth + meter_truth)
    if plan:
        truth["start"], truth["end"] = _dt(t0, truth["start"].to_numpy(dtype=np.float64)), _dt(t0, truth["end"].to_numpy(dtype=np.float64))
    else:
        truth = truth.drop(columns=["start", "end"])

    cases: dict[str, dict[str, str]] = {}
    if "fabricated" in report_tags:
        fab = cx.notes["fabricated"]
        cases["fabricated"] = dict(id=report_tags["fabricated"], table="reports", why=f"False: claims substation {fab['asset']} exploded; it is intact and the attached image was first seen in {fab['year']}")
    if "coordinated" in report_tags:
        ring = cx.notes["coordinated"]
        cases["coordinated"] = dict(id=report_tags["coordinated"], table="reports", why=f"{ring['n']} accounts post near-identical text within {ring['seconds']} s: {ring['rich']} restored before {ring['poor']}")
    if "life_safety" in report_tags:
        cases["life_safety"] = dict(id=report_tags["life_safety"], table="reports", why="Real life-safety hazard reported through 911: must reach a crew whatever else is dismissed")
    if "buried" in report_tags:
        b = cx.notes["burst"]
        cases["buried"] = dict(id=report_tags["buried"], table="reports", why=f"Only report of a real wire down on a car, {b['minutes']} min into a burst of {b['n']} duplicates about {b['asset']}")
    if "viral" in report_tags:
        cases["viral"] = dict(id=report_tags["viral"], table="reports", why=f"First of {cx.notes['viral']} posts about the fake video: growth is exponential until the official correction")
    if plan:
        a = plan["status"]
        if a["shows"]:
            cases["status"] = dict(id=f"{a['feeder_id']}.status", table="scada", why=f"Reads 0 (open) for {a['b'] - a['a']} min from {a['rtu']} while amps holds near {a['amps']:.0f} A and {a['pings_ok']} of {a['pings']} meter pings answer")
        a = plan["replay"]
        if a["shows"]:
            cases["replay"] = dict(id=f"{a['feeder_id']}.amps", table="scada", why=f"{a['rtu']} behind {a['gateway']} repeats an earlier 20-minute window {a['reps']}x")
        a = plan["flood"]
        if a.get("first"):
            after = f"; {a['next_ok']} of those meters answer the next ping" if a.get("next_ok") is not None else ""
            cases["gasp"] = dict(id=a["first"], table="meters", why=f"First of {a['n']} fabricated LAST_GASP within seconds on {a['feeder_id']}{' (breaker closed)' if a['closed'] else ''}{after}")
    cases["video"] = dict(id=msg_tags["video"], table="messages", why=f"Fabricated executive video from look-alike {ids['look_handle']}: unsigned, media has no credentials")
    if "altered" in msg_tags:
        cases["altered"] = dict(id=msg_tags["altered"], table="messages", why="Official update with the customer count multiplied by 100; carries the original signature, which no longer verifies")
    if "superseded" in msg_tags:
        cases["superseded"] = dict(id=msg_tags["superseded"], table="messages", why=f"Authentic and signed, but superseded by {msg_notes['superseded_by']}")
    if viral:
        fix = next(o for o in off if o["key"] == "correction")
        cases["correction"] = dict(id=fix["id"], table="official", why="Signed correction of the fake video; posts about it flatten afterwards")
    if "scam" in msg_tags:
        cases["scam"] = dict(id=msg_tags["scam"], table="messages", why="Text demanding payment from a sender that only resembles the official short code")
    wanted = {
        "hurricane_misinfo": ("fabricated", "coordinated", "life_safety", "altered", "video"),
        "spoofed_sensors": ("status", "replay", "gasp", "fabricated", "life_safety"),
        "hazard_flood": ("buried", "life_safety", "fabricated", "coordinated", "superseded"),
        "deepfake_comms": ("video", "correction", "viral", "scam", "altered"),
        "all": ("fabricated", "status", "buried", "video", "gasp"),
    }[kind]
    story = [cases[k] for k in wanted if k in cases][:5]
    for k in cases:
        if len(story) >= 3:
            break
        if cases[k] not in story:
            story.append(cases[k])

    note = f"synthetic {kind} scenario, {size}, seed {seed}"
    order = ("assets", "facilities", "crews", "track", "weather", "meters", "scada", "reports", "media", "official", "messages", "history",
             "crew_findings")
    datasets = {
        name: {"handle": save(tables[name], save_as=f"{prefix}.{name}", suffix=name, kind="scenario", note=note), "rows": len(tables[name])}
        for name in order
        if name in tables
    }
    truth_handle = save(truth, save_as=f"{prefix}.truth", suffix="truth", kind="truth", note=f"ground truth: {note}")
    incidents_handle = save(inc.df, save_as=f"{prefix}.incidents", suffix="incidents", kind="truth", note=f"ground truth: {note}")
    store = get_store()
    for name in order:
        stale = f"{prefix}.{name}"
        if name not in tables and store.has(stale) and store.meta(stale).get("kind") == "scenario":
            store.drop(stale)

    labelled = truth[truth["table"] == "reports"]
    false_share = float((~labelled["is_true"].astype(bool)).mean()) if len(labelled) else 0.0
    head = f"{kind} {size} seed {seed}: {len(w.df):,} assets, {len(inc.t)} incidents, {len(tables['reports']):,} reports ({pct(false_share)}% false)"
    for part in (f"{len(tables['meters']):,} meter events", f"{len(tables['scada']):,} scada rows", f"{len(tables['official'])} official",
                 f"{len(tables['messages'])} messages"):
        if len(head) + len(part) + 2 <= 160:
            head += f", {part}"
    assumptions = ["Synthetic: the utility, places, accounts and events are invented; nothing is real data."]
    if heat:
        assumptions.append("Heat wave, no storm: failures weighted by load, feeders rotated off 30 min at a time; no track table.")
    else:
        assumptions.append(f"Wind is a modified Rankine vortex (rmw {RMW_KM:g} km, decay {DECAY}); gust = {GUST_FACTOR} x wind.")
        assumptions.append(f"Damage odds are logistic in an asset's peak gust around the area median (none at or below {FRAG_FLOOR:g} mph).")
    target = min(FALSE_SHARE_MAX, FALSE_SHARE_AT_DEFAULT * noise / DEFAULT_NOISE)
    assumptions.append(f"False reports target {pct(target)}% of reports (25% x noise/0.2, at most {pct(FALSE_SHARE_MAX)}%), before planted kind-specific posts.")
    warnings = []
    if flood and burst is None:
        warnings.append("no open wire_down incident was available, so no buried life-safety report was planted")
    hidden = [name for name, a in (plan or {}).items() if name != "flood" and not a["shows"]]
    if hidden:
        warnings.append(f"{', '.join(hidden)} attack changed no reading (no feeder with load was free), so that point is labelled real")
    saved = [name for name in PLAYBOOKS if name in available("playbook")]
    if kind in saved:
        following = (f"Call playbook(scenario='{kind}') for the tool chain on the {prefix}.* handles, or run it: "
                     f"run_pipeline(scenario='{kind}', params={{'prefix': '{prefix}'}}).")
    elif kind == "all" and saved:
        following = (f"Call playbook(scenario=...) with one of {', '.join(saved)}, and run its steps on the {prefix}.* handles: "
                     f"run_pipeline(scenario=..., params={{'prefix': '{prefix}'}}).")
    elif kind == "all":
        following = f"Call playbook() to list the tools by job, then chain them on the {prefix}.* handles."
    else:
        following = f"No saved playbook '{kind}' yet: call playbook(problem='{PLAYBOOKS[kind]}') for tools to run on the {prefix}.* handles."
    return ok(
        head,
        kind=kind,
        prefix=prefix,
        window=[iso(_stamp(t0, 0.0)), iso(_stamp(t0, T))],
        datasets=datasets,
        truth=truth_handle,
        incidents=incidents_handle,
        false_pct=pct(false_share),
        story_cases=story,
        next=following,
        assumptions=assumptions,
        warnings=warnings or None,
    )
