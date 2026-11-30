# Ponder in a GitHub Codespace

The container installs the map app (`map/`) and the post filter (`detect/`) on creation. Codespaces have no GPU, so the local judge model is off (`PONDER_LLM=off`) and posts are checked by the rules.

## Start

| Command | What it serves |
|---|---|
| `bash .devcontainer/start.sh` | live map at `/ponder/`, replay demo at `/ponder/demo/` (port 8000) |
| `bash .devcontainer/start.sh demo` | replay demo only, at `/` |
| `bash .devcontainer/start.sh live` | live feeds only, at `/` |
| `bash .devcontainer/start.sh detect` | post filter on port 8100 |

Open the **PORTS** tab, click the globe next to port 8000 and add `/ponder/` or `/ponder/demo/` to the address. Runtime files go to `map/data/` (set `DANGER_MAP_DATA` to change it).

## Sharing

Forwarded ports are private: only you can open them, signed in to GitHub. To share the app, start the default mode, then set port 8000 to **Public** (right-click > Port Visibility, or `gh codespace ports visibility 8000:public -c $CODESPACE_NAME`). Set it back to Private when you are done. Do not make the `demo` or `live` modes public: they accept requests that change the map.

A Codespace stops after its idle timeout (30 minutes by default).

## Admin token

Admin review needs a token, sent as the `X-Ponder-Admin` header. Add a Codespaces secret `PONDER_ADMIN_TOKEN`, or the app creates `map/data/admin_token` on first start.

## Judge model

The judge needs torch, transformers and `Qwen/Qwen3-4B-Instruct-2507` in the local Hugging Face cache. On a CPU it is slow (seconds per post):

```bash
PONDER_LLM=Qwen/Qwen3-4B-Instruct-2507 PONDER_LLM_CPU=1 bash .devcontainer/start.sh
```

## MCP server

```bash
bash .devcontainer/install-ponder.sh
```

Installs CPU torch and the `ponder` package, downloads its three small models and lists the tools. A download of a few GB.
