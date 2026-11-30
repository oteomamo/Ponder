# Ponder danger map

A web app that scores every H3 hexagon (about 0.1 km²) of a 3 × 3 km box over downtown
Tallahassee, the Capitol, FSU and the Lake Bradford Rd floodplain on a 1-10 danger scale. Scores are
recomputed every 5 minutes from public feeds. Each cell shows its sub-scores, its sources with "last
verified" times, a confidence level and one plain next step. Visitors can type a post and see how
it is tagged against the official data.

## Run

```bash
cd map
python -m danger_map                              # live feeds, http://127.0.0.1:8000/
SCENARIO=demo python -m danger_map                # replay demo, no network
SCENARIO=landfall python -m danger_map            # one scenario: calm | approach | landfall | aftermath
python -m uvicorn deploy.site:app --port 8000     # full site: /ponder/ (live) and /ponder/demo/
python scripts/build_static_demo.py               # static copy of the demo in map/build/pages
```

Settings: `HOST`, `PORT`, `RECOMPUTE_SECONDS` (300), `USER_AGENT` (put your own contact here if you
deploy it; NWS asks clients to identify themselves), `DANGER_MAP_DATA` (runtime folder, default
`map/data/`), `PONDER_LLM` (judge model id, or `off` for rules only), `PONDER_ADMIN_TOKEN`.

## Scoring

| sub-score | weight | from |
|---|---|---|
| alerts | 0.30 | NWS active alerts by severity |
| wind | 0.25 | Open-Meteo maximum gust over the next 6 hours |
| flood | 0.25 | Open-Meteo rain rate, FEMA flood zones and NWPS river gauges |
| outage | 0.10 | City of Tallahassee outage points by age |
| roads | 0.10 | FL511 closures and crashes within 500 m |

`hazard = 0.6 × max + 0.4 × weighted mean` over the sub-scores with fresh data, and
`score = clamp(round(hazard × vulnerability), 1, 10)`, where vulnerability comes from the CDC Social
Vulnerability Index of the cell's tract. A tornado, hurricane, storm-surge or extreme-wind warning,
or a flash-flood emergency, over a cell gives a score of at least 9. Stale data is never used, and a
cell with no fresh data shows "no data", never 1.

## Replay demo

`fixtures/scenarios/` holds each source's payload for a fictional storm, Hurricane Kestrel; every
alert is marked as an exercise and all text as SIMULATED. The demo plays three scenes: a real outage
with help routed, an AI-generated dam-failure rumour that gets limited, and a bot evacuation
campaign. Every post goes through the `detect/` filter against the map's own official data. Posts
never change a danger score.
