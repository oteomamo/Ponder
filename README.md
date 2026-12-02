<div align="center">

# Ponder
# NextEra x IBM Hackathon @FSU - 2nd Place Winners 
## Working out what is true during an extreme event

[![][docs-shield]][docs-link]
[![][license-shield]][license-link]

</div>

During a hurricane, a flood or a cyberattack, thousands of posts, reports, sensor readings, and
official statements arrive at once, and some of them are wrong. Ponder checks each claim against
official data and physical evidence, says how far it can be trusted, and turns the result into
action: who to send, what to tell the public, and what to ignore.

Ponder has three parts:

- **A live danger map** of downtown Tallahassee that scores every hexagon from 1 to 10 from public
  feeds (weather alerts, river gauges, road closures, power outages, storm reports) and lets anyone
  type a post and have it checked against that data.
- **A post filter** that tags each post (DANGER, VERIFIED, LIKELY, UNVERIFIED, MISLEADING or SCAM)
  with the reasons behind the tag and a next step.
- **An MCP server** with 31 single-purpose tools that a model or agent chains to verify claims,
  triage reports, and draft public messages. It runs locally on the GPU, with no API keys.

Life-safety reports are never dismissed automatically, and anything meant for the public is a
draft that a person approves.

## 📑 Table of contents

- [Architecture](#-architecture)
- [Installation](#-installation)
- [Quick start](#-quick-start)
- [MCP server](#-mcp-server)
- [Run in a Codespace](#%EF%B8%8F-run-in-a-codespace)
- [License](#-license)

## 🧩 Architecture

```text
┌──────────────────────────────────────────────────────────────────────────┐
│                                  PONDER                                  │
├──────────────────────────────────────────────────────────────────────────┤
│ 1 SOURCES        official data, refreshed every 5 minutes                │
│   weather        NWS alerts · NHC storms · Open-Meteo                    │
│   water          USGS gauges · NWPS river stages · FEMA flood zones      │
│   roads, power   FL511 closures · city outage map · storm reports        │
├──────────────────────────────────────────────────────────────────────────┤
│ 2 MAP            danger_map                                              │
│   cells          H3 hexagons over the city, each scored 1-10             │
│   per cell       sub-scores · sources with last-verified times ·         │
│                  confidence · one next step                              │
├──────────────────────────────────────────────────────────────────────────┤
│ 3 CHECK A POST   detect + validate                                       │
│   media          AI-generation markers in the image metadata             │
│   text           hazard, place and topic · scam patterns                 │
│   sources        copy-paste campaigns · posts from outside the area      │
│   official       compared with the official data for that place          │
│   tag            DANGER · VERIFIED · LIKELY · UNVERIFIED ·               │
│                  MISLEADING · SCAM, with reasons and a next step         │
├──────────────────────────────────────────────────────────────────────────┤
│ 4 VERIFY AT SCALE   the MCP server, 31 tools                             │
│   data           load · query · generate scenarios                       │
│   analyse        cluster · correlate · anomalies · trends · timelines    │
│   decide         cross-check · stance · source scores · verify claims    │
│   act            triage · allocate crews · draft and sign messages ·     │
│                  status board                                            │
│   measure        efficiency · prediction quality                         │
│   orchestrate    playbooks · run a whole chain in one call               │
└──────────────────────────────────────────────────────────────────────────┘
```

## 📦 Installation

Requires Python 3.12. An NVIDIA GPU is used when present; everything also runs on the CPU.

**1. Clone the repository**

```bash
git clone https://github.com/oteomamo/Ponder.git
cd Ponder
```

**2. Create the environment**

```bash
conda env create -f environment.yml
conda activate ponder
```

**3. Install Ponder**

```bash
pip install --no-deps -e .
ponder setup
```

`ponder setup` reports the GPU and downloads the three small local models once (about 300 MB).

## 🚀 Quick start

Run the danger map with the replay demo (no network needed):

```bash
cd map
SCENARIO=demo python -m danger_map
```

Open http://127.0.0.1:8000/. Without `SCENARIO` it uses live data. To run the full site with both
pages:

```bash
cd map
python -m uvicorn deploy.site:app --port 8000
```

The live map is at `/ponder/`, where you can type a post and have it checked, and the replay demo
is at `/ponder/demo/`. The demo is also online at
[oteomamo.github.io/Ponder](https://oteomamo.github.io/Ponder/).

## 🤖 MCP server

```bash
ponder tools
ponder demo --scenario hurricane_misinfo --board /tmp/board.html
```

`ponder demo` generates a synthetic event, runs a whole verification chain on it and writes a
status board. Four playbooks are included: `hurricane_misinfo`, `spoofed_sensors`, `hazard_flood`
and `deepfake_comms`.

To use the tools from Claude Code:

```bash
claude mcp add ponder -- "$(command -v ponder)"
```

Any other MCP client launches `ponder` over stdio. Settings are environment variables:
`PONDER_HOME` (workspace, default `~/.ponder`) and `PONDER_DEVICE` (`auto`, `cuda` or `cpu`).

## ☁️ Run in a Codespace

Choose **Code > Codespaces > Create codespace on main**, then:

```bash
bash .devcontainer/start.sh
```

Details are in [.devcontainer/README.md](.devcontainer/README.md).

## 📄 License

Ponder is released under the [Creative Commons Attribution 4.0 International License](LICENSE).
The bundled Leaflet (BSD-2-Clause) and h3-js (Apache-2.0) keep their own licenses.

[docs-shield]: https://img.shields.io/badge/demo-oteomamo.github.io%2FPonder-blue
[docs-link]: https://oteomamo.github.io/Ponder/
[license-shield]: https://img.shields.io/badge/license-CC%20BY%204.0-green
[license-link]: LICENSE
