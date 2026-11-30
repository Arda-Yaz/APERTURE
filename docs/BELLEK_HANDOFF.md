# APERTURE memory system handoff

Start by checking `git status --short`, the [project contract](APERTURE_CONTRACT.md), and the [cognitive boundaries](COGNITIVE_BOUNDARIES.md). Use temporary SQLite stores and synthetic conversations for verification.

## Trace a response to its sources

The actor traces memory records supplied by automatic selection and by tool searches separately. A derived trace records the selection path and the version available at response time. Follow the stored source IDs to the original evidence. Supplying a record alone establishes availability to the actor. Support for a specific response claim requires separate evidence.

Check semantic selection, lexical fallback, empty results, subsequent turns, and retries. Candidate records that were never supplied must stay out of the supplied list. A historical response without a trace should be distinguishable from a recorded trace with no supplied records. Startup continuity, current-session tool history, and internal goal execution are separate inputs.

## Inspect memory in the desktop viewer

Open the compatibility viewer and choose a session and turn. Follow a supplied record to its original message, then inspect its successor and any approval decision. A historical record and its current successor may have different content. Decisions in the CLI use explicit memory commands. The web workspace also provides an Approval Queue.

```powershell
.\.venv\Scripts\python.exe -B app\memory_panel.py --demo
```

The synthetic conversation exercises a preference that changed from mornings to afternoons and a separate weekly planning proposal. Verify legacy and empty databases, missing traces and source events, superseded records, and read-only refresh.

## Measure candidate coverage

Lexical tool search, actor fallback, and actor selection are separate paths. First measure whether the expected record reaches the candidate pool. Offline expected-ID selection uses a mock. Measuring actual model ranking requires successful model calls. [Retrieval depth follow-up](RETRIEVAL_DEPTH_FOLLOWUP.md)

The November 28 offline comparison deferred near-duplicate candidates for the same owner. The change recovered DF01 and DF02, taking that group's coverage from 3/5 to 5/5. Across 76 cases in six groups, it retained every expected candidate previously found. Production remained on the baseline policy. Live selector verification was blocked by automatic approval review.

```powershell
.\.venv\Scripts\python.exe -B tools\retrieval_eval.py --candidate-policy baseline --output .reliability-tmp\roadmap-20261128-control.json
.\.venv\Scripts\python.exe -B tools\retrieval_eval.py --candidate-policy diverse --output .reliability-tmp\roadmap-20261128-diverse.json
```

Use fresh output paths for reruns. The CLI follow-up reported the same two gains. The original lexical tool and forced-fallback results returned the same IDs across 76 cases.

## Inspect prior observed experience

The actor can search recent literal matches with a speaker, UTC date range, and episode filter. Results carry the original speaker, timestamp, and event ID. Current permissions govern visible historical tool metadata. An observed assistant message establishes what was said. Claims about an operation require its recorded result. Search alone makes no durable memory change.

Check date and episode filters, irrelevant matches, and archived tool-search results. Earlier search output must not become independent evidence for the source it quotes.

## Review memory changes

Compare original evidence, first extraction, validated proposal, and approved memory. Assess whether the evidence supports a separate addition, a replacement, or no change. The synthetic PQF-D03 case illustrates scope loss. Its extraction narrowed ongoing discussion about repairs into a claim that conversation was used exclusively for questions. Check negation, conditions, scope, and ongoing use against the source dialogue. [Memory acceptance evaluation](MEMORY_ACCEPTANCE_EVALUATION.md)

The archived validator increased unnecessary proposals from 1/4 to 2/4 rejection cases and preserved scope on 2/3 paired positive cases. In the November 28 replay, archived responses were evaluated on 20 cases per policy. The approval path wrote 0/11 incorrect active records versus 2/11 for automatic writes. Both paths made 0/20 incorrect supersessions. The replay used stored model outputs and received no new human review.

```powershell
.\.venv\Scripts\python.exe -B tools\memory_acceptance_replay.py --output-dir .reliability-tmp\roadmap-20261128-approval
```

## Inspect lineage and provenance

Follow source events and prior or successor records using stored IDs. Review active, pending, and superseded counts and the share of records whose sources resolve. Read earlier evaluation reports with the dataset, measurement date, and mode visible. Any proposed semantic graph would require a concrete question, observed evidence, and a comparison baseline.

## Experimental cognition

Investigate reproducible continuity failures with the affected component enabled and disabled under the same observations. Distinguish historical self-memory being treated as current state from the actor's own words being reused as independent evidence. Prior findings did not justify changing Dynamic Self or Relationship. Irrelevant prior-session context belongs to context construction.

## Prior verification

The November 29 integrated run passed 354 tests with no isolation violations. Junction and hardlink creation were available for that run. The desktop viewer checks covered source navigation, proposal decisions, and unchanged database files.

```powershell
.\.venv\Scripts\python.exe -B tools\run_isolated_tests.py --report .reliability-tmp\roadmap-integrated-tests.json
```
