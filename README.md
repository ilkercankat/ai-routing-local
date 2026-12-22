# AI Routing

AI Routing is a local Python service for programs that share AI quotas. It combines pool readings, reservations and usage receipts in SQLite, then ranks eligible model and effort choices for a task. It returns a decision. Your client controls execution and reports the outcome.

The runtime uses Python 3.13+ and its standard library. The Turkish dashboard ships in the package. The example needs no account, provider CLI, keys, Node.js or network connection beyond loopback.

## Try it from a clone

Use Git and Python 3.13 with venv and pip. Check your Python version before creating the environment. The examples target Windows and Linux.

```sh
git clone https://github.com/ilkercankat/ai-routing-local.git
cd ai-routing-local
```

Start in the checkout root. Use a new, private directory outside the clone for `AI_ROUTING_HOME`. The commands below run directly from source.

**PowerShell**

```powershell
python -m venv .venv
$env:PYTHONPATH = (Resolve-Path src).Path
$env:AI_ROUTING_HOME = Join-Path $HOME ".ai-routing-demo"
.\.venv\Scripts\python.exe -m ai_routing seed
.\.venv\Scripts\python.exe -m ai_routing serve --port 8765
```

**Linux**

```sh
python3.13 -m venv .venv
export PYTHONPATH="$PWD/src"
export AI_ROUTING_HOME="$HOME/.ai-routing-demo"
.venv/bin/python -m ai_routing seed
.venv/bin/python -m ai_routing serve --port 8765
```

Open [the dashboard](http://127.0.0.1:8765/pano). The [synthetic catalog](src/ai_routing/fixtures/v1_snapshot.example.json) has two pools and no real capability proofs. Missing-proof warnings and empty capacity readings are expected. Seeding discards fixture readings, allocations and holds.

In a second terminal in the same checkout, set the same two environment variables. Run the matching command. If port 8765 is busy, change it in both commands and the dashboard URL. If seed refuses an existing catalog, choose a new directory or restart your existing demo with serve alone.

```powershell
.\.venv\Scripts\python.exe examples/demo.py --port 8765
```

```sh
.venv/bin/python examples/demo.py --port 8765
```

The demo checks the catalog, sends two synthetic readings and asks for one routing decision. Expect `selected demo-lt` on a fresh demo. Refresh the dashboard to see capacity. Readings expire after 15 minutes. Rerun the demo to refresh them. Stop the server with Ctrl+C and restart with `serve` alone.

## Use the service

- The CLI binds to loopback. The dashboard and [its data](http://127.0.0.1:8765/pano/data) are read-only and visible to local users without a token. Keep the service on a trusted machine. Avoid public proxies and port forwarding.
- Every `/v1/*` request requires the bearer from the private `token` file. [The demo](examples/demo.py) shows how to authenticate with `LedgerClient`. Use opaque IDs and structured metadata. Keep prompts, source code, media, transcripts, private profiles and provider secrets out of requests and catalogs.
- `serve` starts with all collectors off. Each optional `--feed` explicitly enables a specific data source. The [operations guide](docs/operations.md) covers permissions, real catalogs, installation, logon startup, diagnostics, backup, upgrades, recovery and removal.
- The [v1 contract](src/ai_routing/contracts/v1.py) defines the wire format. A decision can select, wait, decline or ask for clarification. It creates no reservation. The service does not run inference, purchase credits or verify provider access.

## Development

The optional development tools are mypy and pytest. With the source path set as above and those tools installed in a development environment, run the following focused checks.

```sh
python -m mypy --strict src/ai_routing
python -m pytest -q tests/test_contract_v1.py tests/test_g06_token_report.py -k "breakdown or normalization or unknown or frozen_example"
python -m pytest -q tests/test_http_route_evidence.py -k default_http_decisions
python -m pytest -q tests/test_local_defaults.py
```

The [dashboard source](web/) uses TypeScript, React and Vite. Run `npm ci` and `npm run build` in `web/` with Node.js 22.12 or later and npm. The reference build used Node.js 26.7.0 and npm 11.19.0. This optional step fetches locked dependencies and replaces the packaged assets. Tailwind scans application sources in `web/src`. The build copies [third-party notices](web/public/THIRD_PARTY_NOTICES.txt) into the package.

## Prepare an update

Review changes to the v1 contract, accounting, default feeds, data access and synthetic catalog. Check the notices against the lockfile and component sources. Run the focused checks above. Rebuild the dashboard in a clean clone. Use `git status --short` to check for missing, changed or untracked assets.

Build a wheel using the [operations guide](docs/operations.md). Inspect its files with `python -m zipfile -l dist/ai_routing-0.1.0-py3-none-any.whl`. Run the installed demo outside the checkout with PYTHONPATH unset. Check that restart preserves readings and that uninstall keeps the data. Include only reviewed source, examples, tests, documentation and matching dashboard files. Exclude service homes and development history.

## License

The original AI Routing code is available under the [MIT License](LICENSE). The bundled dashboard includes third-party components under their own terms. See the [third-party notices](web/public/THIRD_PARTY_NOTICES.txt). The installed package carries a copy in `ai_routing/web_dist/THIRD_PARTY_NOTICES.txt`.
