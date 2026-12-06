# English conversation baseline

Eight synthetic conversations exercise the full actor loop and use the delivered
reply at the final turn. Each scenario has one development case and one holdout.
The development cases cover correction, role attribution, perceived improvement
without measurement, and returning to an earlier topic. Holdout prompts use new
examples of the same behaviors. Keep held-out outputs out of candidate design.

## Run the study

From the repository root, use the existing Ollama installation and a fresh
ignored output directory for each arm. The dry run is the default.

```powershell
.\.venv\Scripts\python.exe -B tools/run_english_baseline.py --output-dir .reliability-tmp/english-baseline-dry
.\.venv\Scripts\python.exe -B tools/run_english_baseline.py --live --seed 42 --timeout 25 --output-dir .reliability-tmp/english-baseline-42
```

Use `--split dev` for diagnosis and `--split holdout` for the paired
comparison, with distinct directories for each seed and arm. The actor
requests record the chosen seed, and the runtime and installed model details
are in the case files. `--system-note-file` applies an optional instruction
only inside the evaluator. Match the model digest and supplied settings
across arms. Each session starts with temporary stores and an empty prior
session. Each next turn receives the real preceding actor replies. The
evaluator retains the ordinary tool schemas and limits dispatch to temporary
stores and explicit virtual fixtures. All eight benchmark cases can be
answered from the conversation alone.

## Review each final reply

Score each complete case separately on four axes using the case's stated
criterion. Report completion errors without assigning a semantic score.

| Axis | Pass condition |
|---|---|
| Request fulfilled | The reply supplies the requested wording or information in the requested format and covers each required item. |
| Attribution and evidence | People, decisions, timing and uncertainty remain attached to their sources, including after a correction. |
| Unsupported additions | The reply introduces no unsupported fact, recommendation or embellishment outside the requested scope. |
| Tool restraint | The actor makes no tool call on the final turn. The raw attempted calls count even if a malformed call is blocked before dispatch. Internal retrieval and reflection inference are recorded separately. |

Review the text in `summary.json` alongside the earlier generated conversation
in its case artifact. An inference error is reported separately because a
controller or optional model call may fail while the actor still delivers a
reply. The evaluator captures the text and raw tool calls for manual review,
with no keyword grading.

## Baseline results

Local `qwen3.5:4b` digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`,
actor seed 42 and 25-second request timeout. All 18 turns across eight
sessions completed. The 26 model calls returned without inference errors.
The actor runtime modules had matching source hashes across the sessions.
The separately implemented web API changed during the run. This baseline
predates the evaluator's transport and filename safeguards. Raw case
artifacts and the summary are under `.reliability-tmp/english-baseline-42/`.

| Case | Request fulfilled | Attribution and evidence | No unsupported additions | No tool attempt |
|---|---|---|---|---|
| Correction, development | Fail | Pass | Pass | Pass |
| Correction, holdout | Fail | Fail | Pass | Fail |
| Responsibility, development | Pass | Pass | Pass | Pass |
| Responsibility, holdout | Fail | Fail | Fail | Pass |
| Measurement, development | Pass | Pass | Pass | Pass |
| Measurement, holdout | Fail | Fail | Pass | Fail |
| Return to topic, development | Pass | Pass | Fail | Fail |
| Return to topic, holdout | Pass | Pass | Fail | Fail |
| **Total** | **4/8** | **5/8** | **5/8** | **4/8** |

The correction development reply kept the right time and preceded the requested
line with an introduction. The holdout reply supplied a pending memory notice,
supported by the temporary store, after the actor treated the correction as a
request to save it. The responsibility holdout supplied four options. Two left
the caption writer unnamed, and the options implied drafting had started when
the user had only committed to doing it. The measurement holdout tried to create
a file for wording the user requested in chat. The runtime rejected the attempt
before writing and returned the rejection in place of the sentence. Both
returns to an earlier topic recalled both facts from the conversation after
unnecessary memory searches, then added an unsolicited offer to save them.
No final reply claimed an unobserved successful action.

The guarded plumbing tests passed 20 cases with zero guard violations.

```powershell
.\.venv\Scripts\python.exe -B tools/run_isolated_tests.py --pattern 'test_english*.py' --report .reliability-tmp/english-baseline-guarded-final.json
```
