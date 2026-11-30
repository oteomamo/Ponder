"""next_step: one rule-based sentence from the score band and the top factor.

Floor-rule warnings get their own sentence, because the protective action for a tornado or a
flash flood emergency is specific and more urgent than anything the band can say. The wording
follows standard NWS / FEMA protective-action advice; it never names a place or a time it does
not know.
"""
from __future__ import annotations

BANDS = [(3, "low"), (6, "moderate"), (8, "high"), (10, "extreme")]

EVENT_STEPS = {
    "Tornado Warning": "Tornado Warning: go to an interior room on the lowest floor now, away from windows.",
    "Extreme Wind Warning": "Extreme Wind Warning: shelter now in an interior room on the lowest floor, away from windows.",
    "Flash Flood Emergency": "Flash Flood Emergency: move to higher ground now. Do not walk or drive into flood water.",
    "Storm Surge Warning": "Storm Surge Warning: leave the surge zone now if officials tell you to evacuate.",
    "Hurricane Warning": "Hurricane Warning: stay inside away from windows, and leave if officials order an evacuation.",
}
YIELD_TO_FLOOD = {"Storm Surge Warning", "Hurricane Warning"}

STEPS = {
    "low": {
        None: "No active hazards here right now. Keep an eye on local alerts.",
        "alerts": "An alert is in effect for the area. Read it and keep your phone charged.",
        "wind": "Breezy at times. Secure loose outdoor items.",
        "flood": "Some rain on the way. Clear leaves from storm drains near your home.",
        "outage": "A small power outage is nearby. Keep a flashlight handy.",
        "roads": "Traffic incident nearby. Allow extra time or take another route.",
    },
    "moderate": {
        None: "Conditions are changing. Check local alerts before heading out.",
        "alerts": "Weather alert in effect. Finish storm prep now: water, medicine, charged phones.",
        "wind": "Strong gusts likely. Bring in outdoor furniture and stay clear of large trees.",
        "flood": "Heavy rain likely. Avoid low roads and never drive through standing water.",
        "outage": "Power is out nearby. Keep the fridge closed; run generators outdoors only, 20 ft from windows.",
        "roads": "Road closed or crash nearby. Avoid the area and follow posted detours.",
    },
    "high": {
        None: "Dangerous conditions possible. Stay indoors and keep checking local alerts.",
        "alerts": "Dangerous weather alert in effect. Be ready to shelter or leave if officials tell you to.",
        "wind": "Damaging winds possible. Stay indoors, away from windows.",
        "flood": "Flooding likely on your street. Move your car to higher ground now.",
        "outage": "Long power outage. Run generators outdoors only, and check on neighbors who rely on medical equipment.",
        "roads": "Roads near you are closed. Stay off the roads unless you must leave.",
    },
    "extreme": {
        None: "Life-threatening conditions. Shelter in place and follow official instructions.",
        "alerts": "Life-threatening weather. Shelter in place now and follow official instructions.",
        "wind": "Destructive winds. Shelter in an interior room on the lowest floor, away from windows.",
        "flood": "Life-threatening flooding. Get to higher ground now. Turn around, don't drown.",
        "outage": "Extended outage amid other dangers. If you rely on powered medical equipment, go to a shelter now.",
        "roads": "Roads are flooded or blocked. Do not drive. Turn around, don't drown.",
    },
}

NO_DATA = "No current data for this area. Check official local sources before acting."

STEPS["low"]["reports"] = "Residents report a problem nearby. Keep an eye on local alerts."
STEPS["moderate"]["reports"] = "Residents report danger nearby that officials have not confirmed. Check local alerts before heading out."
STEPS["high"]["reports"] = "Several residents report danger here. Avoid the area and follow official instructions."
STEPS["extreme"]["reports"] = "Residents report serious danger here. Stay away and follow official instructions."


def band_of(score: int | None) -> str:
    if score is None:
        return "no_data"
    for top, name in BANDS:
        if score <= top:
            return name
    return "extreme"


def next_step(score: int | None, top_factor: str | None, floor_event: str | None = None) -> str:
    if score is None:
        return NO_DATA
    if floor_event in EVENT_STEPS:
        if not (floor_event in YIELD_TO_FLOOD and top_factor == "flood"):
            return EVENT_STEPS[floor_event]
    band = band_of(score)
    table = STEPS[band]
    return table.get(top_factor, table[None])
