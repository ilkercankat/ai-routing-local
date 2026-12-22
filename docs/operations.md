# Running AI Routing

## Installation and startup

The [quick start](../README.md) runs without pip or provider credentials. To install a wheel instead, use a new Python 3.13 virtual environment. Run these commands from the clone using its activated environment, with `PYTHONPATH` unset.

```sh
python -m pip install .
python -m ai_routing --help
```

Pip may fetch setuptools and wheel to build the package. For offline installation, build once on a machine with setuptools 68+ and wheel already installed. Transfer the resulting wheel and install it in the target virtual environment.

```sh
python -m pip wheel --no-index --no-deps --no-build-isolation --wheel-dir dist .
python -m pip install --no-index --no-deps dist/ai_routing-0.1.0-py3-none-any.whl
```

Set `AI_ROUTING_HOME` to a new private directory before running the demo. Leave `PYTHONPATH` unset for an installed copy. In the activated environment run `python -m ai_routing seed` once and then `python -m ai_routing serve --port 8765`. In another terminal use the same environment and home to run `python /path/to/clone/examples/demo.py --port 8765`. The demo script stays in the Git checkout. The wheel includes the synthetic catalog and dashboard.

The default service home is `~/.ai-routing`. Keep real use separate from the example. The foreground service listens on `127.0.0.1:8765`. Use `--port` for a different port. Use `--log-file` to append output to a private file. Logs may contain paths and opaque IDs.

No background service is registered automatically. On Windows, optional startup at sign-in can use a new Task Scheduler task under your own account. Set the program to the installed environment's absolute `python.exe` path and the arguments to `-m ai_routing serve --port 8765`. Choose a non-elevated, interactive logon trigger. Use the same user environment and data directory as the initialized ledger. A variable set only in a terminal will not reach the task. Before enabling it, stop the foreground process. Disable and stop that specific task before removing it.

## Catalog and input permissions

Copy the [v1 example](../src/ai_routing/fixtures/v1_snapshot.example.json) outside the checkout. Replace all demo values with opaque pool, account, candidate, release, project and entitlement IDs. Aliases sharing capacity must share an entitlement. Keep paid fallback and auto top-up disabled unless explicitly authorized. The demo has a zero cash limit. Client programs enforce actual spending and provider access.

Use `python -m ai_routing seed --catalog PATH` once on an empty ledger. `seed --force` replaces the ledger contents, including receipts, reservations, readings, evidence and history. Never use it for an upgrade. Use `python -m ai_routing sync --catalog PATH` to upsert catalog entries. Omitted entries remain, so explicitly set `enabled` to false for retired candidates. The CLI discards sample windows, holds, allocations and live counters in catalog files. Record actual capacity through `/v1/readings` or a selected feed.

With no `--feed`, serving never invokes a provider CLI or scans local session files. Use `collect --feed NAME` for one pass or `serve --feed NAME --collect-seconds 300` for periodic reads. Repeat `--feed` to select more than one. An interval of zero disables polling. Only enable sources you trust. A selected feed may run before a missing destination pool is detected.

| Feed | Explicit access | Destination pool |
| --- | --- | --- |
| `codex` | Runs the signed-in Codex CLI from PATH and requests account rate limits through its app server. The CLI can contact its provider. | `codex` |
| `codex-sessions` | Scans local JSONL session files under `$CODEX_HOME/sessions` or `~/.codex/sessions`. Files can contain private text. Only rate-limit windows and timestamps are used. | `codex` |
| `agy` | Runs the signed-in Antigravity CLI from PATH with `agy usage --json`. The CLI can contact its provider. | `agy-gemini`, `agy-claude-gpt` |
| `claude-cache` | Reads the local cache written by `python -m ai_routing claude-statusline` from status-line JSON on stdin. This caches rate-limit windows and their observation time. | `claude` |

Provider commands are optional and depend on CLI versions, authentication and response formats. They do not dispatch model work through this service. No harness settings are changed. For another source, submit structured `windows` readings as shown in the [example](../examples/demo.py).

## API and accounting

Use the private bearer with [LedgerClient](../src/ai_routing/ledger/client.py). It supports in-process use and authenticated HTTP. Follow the [v1 types](../src/ai_routing/contracts/v1.py) when constructing requests. Keep the token out of URLs, command lines, logs and catalogs.

| Request | Purpose |
| --- | --- |
| `GET /v1/snapshot` | Inspect the current revision, candidates, limits and pools. |
| `POST /v1/readings` | Record structured quota readings. |
| `POST /v1/route/decide` | Rank eligible routes. Comparable work outcomes can adjust baseline estimates. |
| `POST /v1/reserve` | Request a separate capacity hold before dispatch. |
| `POST /v1/holds/{id}/start`, `settle`, `release` or `reconcile` | Track work, settlement, cancellation or uncertain completion. |
| `POST /v1/receipts` and `GET /v1/usage/report` | Record attributed usage and inspect aggregates. |

Use stable idempotency keys for retries. A provider timeout can mean a call ran. Reconcile uncertain holds before retrying. `TokenBreakdown.computed_total()` keeps reported totals including zero. Missing input or output leaves the computed total unknown. Cache writes count once. Nested reasoning and cache reads count only if their parents exclude them. Preserve integer micro-units, currency, tariff revision and funding class. Keep estimated API equivalents separate from actual cash spend.

## Diagnostics and recovery

- Check `GET /pano/data` for `dashboard-v1` and an authenticated `GET /v1/snapshot` for `v1`. Use these as health checks. The dashboard includes local project activity and usage.
- HTTP 401 points to a missing or mismatched bearer. Confirm that the client and server use the same home. HTTP 403 on the dashboard requires a loopback peer and Host. For a busy port, choose another port for both server and client.
- If capacity is empty or stale, check pool IDs, feed selection, source timestamps and CLI sign-in. A missing capability warning means the catalog has no current matching proof. A model listing alone does not establish a capability.
- Stop all writers before backup. Copy the entire private home, including `ledger.sqlite3`, any SQLite WAL sidecars, the generated `token` and optional status-line cache, to a new protected folder. Keep a separate copy of the input catalog. Do not publish either copy.
- For upgrades, retain the previous virtual environment and install the new wheel into a fresh one. Start it against a copy of the stopped home with feeds disabled. Verify snapshot, readings and receipts before switching clients. Reinstalling does not require another seed.
- To recover, stop the server, copy the backup into a new empty private directory and point `AI_ROUTING_HOME` there. Use the matching application version. Check the snapshot and reconcile outstanding holds before resuming. Preserve the failed directory until recovery is verified.
- To remove the service, stop it, remove only its optional logon task, and run `python -m pip uninstall ai-routing` inside the installed environment. For source-only use, unset `PYTHONPATH` and retire the dedicated environment. The data directory remains intact. Keep or retire backups and data separately according to your retention policy.
