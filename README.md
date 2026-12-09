# APERTURE

[![Windows regression tests](https://github.com/Arda-Yaz/APERTURE/actions/workflows/tests.yml/badge.svg?branch=main)](https://github.com/Arda-Yaz/APERTURE/actions/workflows/tests.yml)

APERTURE is a Windows-first local AI agent that lets you inspect, approve, and retrieve persistent memories across sessions. It runs on Python, Ollama, and SQLite.

[![APERTURE demo preview](docs/media/aperture-demo-cover.png)](docs/media/aperture-demo.mp4)

[Watch the 78-second demo (MP4)](docs/media/aperture-demo.mp4). The video uses excerpts from a live CLI run with a synthetic preference.

Ask APERTURE to remember a recurring preference. Use `/memory list` to see the pending proposal and its source message. The proposal survives a restart. Use `/memory approve <id>` to make it available to memory search, or `/memory reject <id>` to close it. Changes to existing preferences can supersede an active record while preserving its history. [Memory approval and provenance](docs/MEMORY_APPROVAL.md)

## Quickstart

On Windows, install Python 3.12, Node.js 22.12+, and pnpm 10. Start Ollama and run these commands in PowerShell.

```powershell
git clone https://github.com/Arda-Yaz/APERTURE.git
cd APERTURE
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pip check
ollama pull qwen3.5:4b
Push-Location web
pnpm install --frozen-lockfile
pnpm build
Pop-Location
& '.\Start APERTURE.cmd'
```

Open Conversations to start a local session. Try asking APERTURE to remember that you prefer the Atlas project weekly summary on Friday, then open Approval Queue to review the proposal and its source. [Installation and configuration](docs/INSTALLATION.md)

Select **Write draft** for a single reply that uses the current conversation and leaves tools and automatic memory updates off. In the CLI, enter `/draft <request>`. The draft and its request appear in conversation history.

Reload the browser to return to an active conversation. To branch from a
completed historical turn, open it and select **Continue from this turn**.
The new conversation links back to the source and uses the recent recorded
user messages and replies through the selected turn as context.

## CLI and desktop viewer

Use the CLI for terminal interaction or the desktop viewer for read-only inspection. Choose a session and turn in the viewer to see the recorded reply and available source events.

```powershell
.\.venv\Scripts\python.exe -B app\main.py
.\.venv\Scripts\python.exe -B app\memory_panel.py
```

The actor can search prior observed conversations with `search_experience`. Results carry their original speaker, time, and event ID. The workspace and desktop viewer link recorded retrieval to its sources. [Memory system handoff and verification](docs/BELLEK_HANDOFF.md)

## Architecture

```mermaid
flowchart LR
    Browser --> API
    API --> Actor
    API --> Memory
    API --> Experience
    API --> Goals
    CLI --> Actor
    Actor <--> Ollama
    Actor --> Permissions
    Permissions --> Tools["Memory and workspace tools"]
    CLI --> Memory[("Memory")]
    CLI --> Goals[("Goals")]
    Actor --> Experience[("Experience")]
    Tools --> Memory
    Experience -. source events .-> Memory
```

- **Memory** stores subject-scoped records, provenance, pending proposals, and superseded versions. The model proposes interpretations. Application code enforces source ownership and approval.
- **Experience** records conversation and tool events separately from model-derived interpretations. The CLI can include a bounded summary of the previous episode in a new session.
- **Goals** preserve checkpoints across restarts. Resuming work requires an explicit command. The runtime records tool intent and results so an interrupted mutation can be inspected before another attempt.
- **Tools** default to the `memory` profile. It allows scoped workspace reads and asks for permission before goal-bound writes. Host terminal, app launch, and general filesystem tools require the advanced profile. Verified text writes use content fingerprints and readback. [Goals and workspace tools](docs/GOALS_AND_WORKSPACE.md)

See the [project contract](docs/APERTURE_CONTRACT.md) and [cognitive boundaries](docs/COGNITIVE_BOUNDARIES.md) for the design decisions behind these layers.

## Tests and evaluation

```powershell
.\.venv\Scripts\python.exe -B tools\run_isolated_tests.py --report .reliability-tmp\local-tests.json
```

Windows CI runs these regression tests with temporary SQLite stores and blocks unmocked Ollama calls. It also exercises the built web app in Microsoft Edge with synthetic responses. The [memory approval evaluation](docs/MEMORY_ACCEPTANCE_EVALUATION.md) and [retrieval experiments](docs/RETRIEVAL_DEPTH_FOLLOWUP.md) document what the measured cases establish and where the model timed out.

## Project status

APERTURE is a single-user Windows research prototype. Model latency and retrieval quality depend on the model, hardware, and source records. Dynamic Self, Relationship, and Self Consolidation remain experimental and default to off. See the [reliability notes](docs/RELIABILITY_DAY1.md) for the runtime limits and test environment.
