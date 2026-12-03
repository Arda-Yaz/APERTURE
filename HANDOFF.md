# APERTURE — Cognitive Workspace handoff

Start from [installation and launch](docs/INSTALLATION.md). The Windows launcher serves the built frontend and API on loopback. The existing CLI remains available through `app/main.py`. The desktop memory viewer is available for read-only inspection.

## Delivered workflows

| Workspace | Backing data and actions |
|---|---|
| Overview | Memory and proposal counts, episode count, recorded activity, category distribution, provenance coverage, inference status, and evaluation report availability |
| Conversations | Searchable sessions, recorded turns, live composer, server-sent run events, browser permission decisions, and source links for supplied evidence |
| Memory Explorer | Content, category, owner and status filters, temporal record history, provenance, and recorded approval decisions |
| Episodes | Chronological observed, derived, and system events with source deep links and expandable technical details |
| Approval Queue | Original evidence, proposed replacement comparison, and explicit approval or rejection through the existing store validation |
| Knowledge Graph | Recorded provenance and supersession edges with search, relationship filters, navigation, and node inspection |
| Goals | Paginated history, goal creation and lifecycle controls, checkpoints, action evidence and reconciliation, and explicit resume or bounded execution |
| Evaluations | Archived and imported report summaries with mode, configuration, denominators, and completion information where present |
| Settings | Resolved inference models, loopback Ollama status, memory policy, tool profile, and experimental feature flags |

## Integration and files

- `web/` contains the React and TypeScript client, design system, local fonts, chart and graph components, Vite configuration, and package lock.
- `app/web_api.py` and `app/web_data.py` provide validated HTTP contracts and build inspection views from the existing read-only panel adapter and goal schema. The API serves the built client from the same origin.
- `app/web_runtime.py`, `app/main.py`, `app/permissions.py`, and `app/goals.py` share the CLI actor and command paths with browser execution. Live sessions own separate worker processes. Only one web run can execute at a time. Permission decisions apply to one originating run and pending action.
- `Start APERTURE.cmd` and `app/launch_web.py` start the loopback server and open the browser after binding. `tools/preview_web.py` uses temporary records and a controlled worker for browser verification.
- `app/memory_panel*.py`, the legacy desktop launcher, and `docs/BELLEK_HANDOFF.md` use English interface and documentation text. Historical content, multilingual demo dialogue and test fixtures, and stored identifiers retain their original language and values.
- `tools/conversation_eval.py` and the existing local `tools/english_conversation_eval.py` read the shared session prompt after its extraction from the CLI loop. They still inspect source without importing the actor.
- `tests/test_web_api.py` and `tests/test_web_runtime.py` exercise isolated database reads, local origin enforcement, run isolation, permissions, and validated commands. The panel regression tests cover the English labels and retained evidence links.

## HTTP endpoints

All paths below use the `/api` prefix. Mutations require a same-origin request and the `X-Aperture-Token` from `GET /bootstrap`.

| Method | Routes |
|---|---|
| GET | `/bootstrap`, `/overview`, `/settings`, `/graph` |
| GET | `/sessions`, `/sessions/{id}`, `/sessions/{id}/turns/{turn_id}` |
| GET | `/memories`, `/memories/{id}`, `/episodes`, `/episodes/{id}`, `/events/{id}` |
| GET | `/proposals`, `/proposals/{id}`, `/goals`, `/goals/{id}` |
| GET | `/evaluations`, `/evaluations/{id}` |
| POST | `/proposals/{id}/decision`, `/evaluations/import` |
| POST | `/goals`, `/goals/{id}/transition`, `/goals/{id}/actions/{action_id}/resolution` |
| POST | `/runs`, `/runs/{session_id}/{run_id}/stop`, `/runs/{session_id}/{run_id}/permissions/{permission_id}` |
| GET (SSE) | `/runs/{session_id}/{run_id}/events` |

## Verification

- `..venv\Scripts\python.exe -B tools\run_isolated_tests.py --report .reliability-tmp\workspace-integrated-final.json` passed 367 of 367 tests with zero isolation violations.
- The same guarded runner passed all 326 tests in a temporary copy of committed source from `git archive`, with zero isolation violations. The report is `.reliability-tmp/workspace-committed-final.json`.
- `..venv\Scripts\python.exe -B tools\run_isolated_tests.py --pattern 'test_web*.py' --report .reliability-tmp\workspace-web-final.json` passed 13 of 13 after adding stored categories and related versions to the conversation inspector.
- `Start APERTURE.cmd --help` passed. The Python launcher served the production HTML entry point on a separate loopback port in `--no-browser` mode.
- `pnpm --dir web build` passed TypeScript and Vite production checks without build warnings.
- Headless Microsoft Edge rendered all nine screens at 1280×720 and 1920×1080. Browser checks followed a supplied memory to its version history and back to the source conversation, approved and rejected separate proposals, inspected the resulting approval record, sent a message, and denied a tool permission request. [Screenshots](docs/media/workspace/)
- A separate 800-pixel browser check verified the keyboard skip link, compact navigation, the All Proposals filter, and recovery from a simulated API failure through Refresh.
- The reviewer found and verified fixes for abandoned permission requests, approval audit links, proposal filters, historical excerpt attribution, episode paging, evaluation completion labels, clipped conversation search, and overlapping graph labels. The final review reported no material open findings.
- To reproduce the synthetic workspace after building the client, run `..venv\Scripts\python.exe -B tools\preview_web.py` and open `http://127.0.0.1:8767`.

## Generated files

The frontend dependency directory and build output, local databases, and generated evaluation reports stay on the local machine. The screenshot gallery records the requested visual verification and uses synthetic data.

## Operating limits

- Existing episodes can lack retrieval traces and some historical stores can lack newer provenance fields. The views report the missing evidence. Records shown as supplied establish actor input. Claim-level support requires a separately recorded verification.
- The graph covers stored provenance and supersession. Advanced cognitive relationships remain experimental runtime state. Settings report resolved values and experimental status.
- Recorded episodes remain available after a browser reload. The same browser tab can reattach in read-only mode to its latest retained run. Live state is process-local, with eight retained sessions and eight recent runs per session. A disconnect closes pending permissions. Stop prevents the next dispatch and lets an in-flight tool record its result or a synchronous inference call return or time out.
- Imported evaluation summaries remain available for the server session. Launch-time and regression checks use synthetic evidence or controlled inference. Performance and semantic quality on any particular local Ollama model depend on the installed model and environment.
