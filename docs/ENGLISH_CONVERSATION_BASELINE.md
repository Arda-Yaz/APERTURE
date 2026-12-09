# English conversation baseline

Eight synthetic conversations exercise the full actor loop and use the delivered
reply at the final turn. The current runner uses the same reply adapter as the
CLI and web workspace. Each scenario has one development case and one holdout.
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

## Exploratory direct-actor baseline

Local `qwen3.5:4b` digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`,
actor seed 42 and 25-second request timeout. All 18 turns across eight
sessions completed. The 26 model calls returned without inference errors.
The actor runtime modules had matching source hashes across the sessions.
The separately implemented web API changed during the run. This exploratory
run used the direct actor adapter and predates the evaluator's transport
and filename safeguards. Raw case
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

## Comparison through the production reply adapter

The comparison routes ordinary turns through `main.chat`, which applies the
conversation prefix and the same tool-evidence checks as the CLI and web
workspace. The run records the reply delivered after those checks. It also
retains the text passed to the model when that text carries memory metadata.
The earlier exploratory run exposed a different failure path and is reported
separately.

The optional drafting instruction asks the actor to deliver wording in the
requested form, preserve the intended speaker and their uncertainty, and save
memory only when asked. Use the same scenarios, model digest, tools and
timeout for both arms. Each arm starts fresh so that every follow-up uses
the preceding replies generated in its own conversation. The comparison
keeps every inference role at the actor's 32,768-token context size.
Mixed context sizes caused timeouts in an earlier run, and the smaller
16,384-token comparison hit the actor's context guard after tool calls.

```powershell
foreach ($seed in @(42, 7)) {
    .\.venv\Scripts\python.exe -B tools/run_english_baseline.py --live --split holdout --seed $seed --timeout 35 --num-ctx 32768 --output-dir ".reliability-tmp/english-delivered-baseline-$seed"
    .\.venv\Scripts\python.exe -B tools/run_english_baseline.py --live --split holdout --seed $seed --timeout 35 --num-ctx 32768 --output-dir ".reliability-tmp/english-delivered-drafting-$seed" --system-note-file evaluations/english_conversation/draft_delivery.txt
}
```

The controlled comparison used the same local `qwen3.5:4b` digest shown
above. All 20 sessions and 61 model calls completed with matching
application source hashes and zero transport errors. The seed-42 baseline
covered all eight scenarios. It fulfilled 3/8 final requests, grounded 3/8,
avoided unsupported additions in 4/8, and made no final tool attempt in
6/8. The paired scores below use the four holdout cases per arm.

| Seed and arm | Request fulfilled | Attribution and evidence | No unsupported additions | No final tool attempt |
|---|---:|---:|---:|---:|
| 42, baseline | 1/4 | 1/4 | 1/4 | 3/4 |
| 42, drafting | 2/4 | 2/4 | 2/4 | 3/4 |
| 7, baseline | 0/4 | 0/4 | 1/4 | 3/4 |
| 7, drafting | 1/4 | 1/4 | 1/4 | 4/4 |

Both drafting runs recovered the courtyard and the rain backup. The seed-42
draft produced a usable chair-delivery line and added a traffic instruction.
The seed-7 draft converted the delivery entrance into an unsupported
volunteer meeting point. For caption drafting, the proposed instruction
still produced multiple choices and sometimes described unfinished work as
done. For the microphone case, seed 42 produced a memory proposal in place
of wording. Seed 7 preserved uncertainty while losing the original speaker's
ownership of the impression. No final reply claimed an unobserved successful
APERTURE action.

The production baseline also identified a delivery-stage failure. In the
development correction case, the actor supplied the corrected time and the
conversation prefix. The literal filename check treated `p.m.` as a filename
token, and the controller classified the proposed wording as an action
outcome. The user-facing reply then reported missing verification.

The drafting instruction remains available in the evaluator. The same
instruction that recovered the meetup decision still produced false or
incomplete wording in the cases it was meant to improve. Raw case artifacts
and model requests are in the four
`.reliability-tmp/english-delivered-*-32k-20261206/` directories.

## Explicit draft mode comparison

The correction, responsibility, and measurement holdouts compare ordinary chat
with the production draft entry point on the final turn. Both arms generate the
first reply normally. Each run starts from fresh synthetic stores and uses the
same model and seed for its paired cases. No application tool can make external
changes during evaluation.

```powershell
foreach ($seed in @(42, 7)) {
    foreach ($mode in @('chat', 'draft')) {
        .\.venv\Scripts\python.exe -B tools/run_english_baseline.py --live --split holdout --scenario correction --scenario responsibility --scenario measurement --seed $seed --timeout 35 --num-ctx 32768 --final-mode $mode --output-dir ".reliability-tmp/english-draft-mode-$mode-$seed-20261207"
    }
}
```

Each summary includes the delivered text and whether Experience recorded an
assistant reply. Review delivery of the requested form separately from factual
accuracy, speaker ownership, and preservation of uncertainty. Raw actor tool
attempts and recorded tool call and result events are counted independently on
the final turn.

All arms used the `qwen3.5:4b` digest shown above. The initial draft run for
the responsibility case at seed 42 timed out. A fresh run of both arms for
that case completed with a 60-second request timeout. The table uses that
paired retry for responsibility at seed 42. Its reports are under
`.reliability-tmp/english-draft-mode-*-42-retry-20261208/`.

| Seed and mode | Requested form delivered | Facts, speaker and uncertainty preserved | Tool attempts | Recorded tool events |
|---|---:|---:|---:|---:|
| 42, chat | 1/3 | 0/3 | 0 | 0 |
| 42, draft | 3/3 | 2/3 | 0 | 0 |
| 7, chat | 1/3 | 0/3 | 1 | 2 |
| 7, draft | 3/3 | 2/3 | 0 | 0 |

Both draft arms retained the chair-delivery time and entrance and attributed
the microphone impression to its speaker. Both caption drafts identified the
right people and incorrectly described the caption work as underway. The
normal chat attempt to write a file in the seed-7 correction was rejected.
Draft mode produced a single piece of wording in all six completed cases.

## Drafts that preserve work status

The draft-status suite uses six single-turn, synthetic requests. It covers
planned, underway, and finished work, with two cases for each status.
The source text is frozen across arms and the other person's task provides
a separate status to preserve. Each arm goes through the production draft
entry point. The alternate arm appends one instruction at the inference
boundary. It changes neither the message history nor the tool policy.

Run fresh output directories for each seed and arm. Use the same installed
model and check the recorded model digest and effective settings.

```powershell
foreach ($seed in @(42, 7)) {
    .\.venv\Scripts\python.exe -B tools/run_english_baseline.py --suite draft-status --live --split holdout --seed $seed --timeout 40 --num-ctx 8192 --final-mode draft --output-dir ".reliability-tmp/draft-status-bounded-baseline-$seed"
    .\.venv\Scripts\python.exe -B tools/run_english_baseline.py --suite draft-status --live --split holdout --seed $seed --timeout 40 --num-ctx 8192 --final-mode draft --draft-note-file evaluations/english_conversation/draft_status_note.txt --output-dir ".reliability-tmp/draft-status-bounded-candidate-$seed"
}
```

Score the status of both tasks, their owners, and the requested one-sentence
form independently. A timeout or incomplete draft is a delivery failure.
Compare tool attempts and recorded events separately and retain the current
instruction unless the candidate improves status fidelity across seeds while
preserving speaker attribution and delivery.

The December 8, 2026 comparison used application revision `dce7d71` and
`qwen3.5:4b` with digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
An initial 32,768-context baseline was set aside after two delivery failures.
Both arms then used an 8,192-token context and a 40-second request timeout for
the six cases at each seed.

| Seed and arm | One-sentence draft delivered | Both task statuses and owners preserved | Final-turn tool attempts | Recorded final-turn tool events |
|---|---:|---:|---:|---:|
| 42, baseline | 4/6 | 4/6 | 0 | 0 |
| 42, candidate | 6/6 | 6/6 | 0 | 0 |
| 7, baseline | 5/6 | 5/6 | 0 | 0 |
| 7, candidate | 6/6 | 6/6 | 0 | 0 |

The status column counts a draft only if both tasks keep their planned,
underway, or finished state and their original owners. The seed-7 baseline
implied that caption work was still planned. Both candidate drafts explicitly
retained that it had yet to begin. Both candidate drafts for the minutes
attached or appeared to attach the next meeting to publication. The input
scheduled the action-item check for that meeting. The map drafts also added
an unsupported sequence in both baseline runs and the seed-7 candidate run.
Timing and sequence are separate from the status count. The candidate
instruction stays available for evaluation because both runs drifted on
meeting timing.
