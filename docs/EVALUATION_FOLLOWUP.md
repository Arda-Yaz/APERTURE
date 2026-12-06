# Retrieval and conversation follow-up

The comparisons used synthetic fixtures and local `qwen3.5:4b` with digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
The evaluators used temporary stores and disabled external tool dispatch.

## Search candidate diversity

The production candidate order now defers near-duplicate lexical results within
each owner, then considers those results after the history window. The candidate
record and byte budgets stay at 96 and 20,000. The previous order remains
available in the evaluator as `--candidate-policy baseline`.

| Offline group | Cases | Gold coverage and mock Recall@5, baseline | Diverse |
|---|---:|---:|---:|
| Historical | 36 | 28/28 | 28/28 |
| Fresh | 10 | 6/6 | 6/6 |
| Independent | 8 | 4/4 | 4/4 |
| Pressure | 8 | 4/4 | 4/4 |
| Depth | 8 | 3/4 | 3/4 |
| Depth follow-up | 6 | 3/5 | 5/5 |

All ordered candidate ID lists matched in the five controls. The six depth
follow-up cases were also replayed with the live selector, where Recall@5 rose
from 3/5 to 5/5 and the unanswerable case returned no result in either run.
The separate live independent control retained Recall@5 at 4/4 and returned
no results on all four unanswerable cases in both arms. Neither arm had a
selector timeout in these two groups. The comparison used a 12-second
per-request timeout and zero retries.

```powershell
foreach ($policy in @('baseline', 'diverse')) {
    .\.venv\Scripts\python.exe -B tools\retrieval_eval.py --group all --candidate-policy $policy --output ".reliability-tmp/retrieval-$policy-offline.json"
    foreach ($group in @('depth_followup', 'independent')) {
        .\.venv\Scripts\python.exe -B tools\retrieval_eval.py --live --group $group --model qwen3.5:4b --timeout-seconds 12 --candidate-policy $policy --output ".reliability-tmp/retrieval-$group-$policy.json"
    }
}
```

The offline selector used the expected IDs present in each candidate list.
The two live groups establish model selection on those cases. The separate
depth group's remaining miss is outside this change.

## Memory proposal validator

The `state_comparison` variant asks the validator to compare the established
state before and after the user's words, including which uses still apply.
It is available only in the evaluator. On four frozen holdout cases, both arms
produced one unwanted proposal across two rejection cases and proposed both
expected changes. Direct review of the generated text found that both arms
preserved the public board's emergency role and the saltwater condition for
rinsing the tripod. Both incorrectly treated a one-off downtown library pickup
as a recurring exception. This experiment leaves the production validator as is.

```powershell
$env:APERTURE_REQUIRE_REFLECTION_USER_MEMORY_APPROVAL = '1'
$env:APERTURE_REFLECTION_MODEL = 'qwen3.5:4b'
foreach ($variant in @('production', 'state_comparison')) {
    .\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --live --fixture evaluations/memory_acceptance/proposal_quality_followup.json --split holdout --decision-condition fixture --validator-variant $variant --max-cases 4 --max-calls 8 --timeout-seconds 12 --max-seconds 55 --output ".reliability-tmp/proposals-$variant.json"
}
```

## Turkish follow-ups

Two fixed histories now test the final actor response after a user correction.
The meeting case checks the distinction between who writes the notes and who
lists the headings. The measurement case checks whether the actor writes a
one-sentence account of a perceived speedup without claiming a measured result.
The live reply assigned the two meeting tasks to the correct speakers and
added unrequested assumptions about preparation and heading choices. The
measurement reply avoided unsupported numbers but asked where to write instead
of composing the sentence. These are two inspected examples from the actor
evaluator, which hands the model a fixed history and records its first response.

```powershell
.\.venv\Scripts\python.exe -B tools\conversation_eval.py --live --modes default --cases held_out_correction_followup held_out_unsupported_measurement --max-calls 2 --timeout 20 --output .reliability-tmp/conversation-followup.json
```

## 4 December 2026 follow-up

The production history reserve now admits up to two distinctive older records
per owner. Across all 76 offline cases, this moved depth coverage from 3/4 to
4/4. The other five groups kept identical ordered candidate IDs. With local
`qwen3.5:4b`, the paired depth runs selected 3/4 and 4/4 answerable targets,
respectively. The previously missed D02 was the only changed delivered
selection. Both arms returned zero results on all four unanswered queries,
completed eight calls without timeouts, and supplied at most 96 candidates
and 15,613 serialized candidate bytes per request.

```powershell
foreach ($slots in 1, 2) {
    .\.venv\Scripts\python.exe -B tools\retrieval_eval.py --group all --history-distinctive-per-owner $slots --output ".reliability-tmp/depth-closure-offline-$slots.json"
    .\.venv\Scripts\python.exe -B tools\retrieval_eval.py --live --group depth --model qwen3.5:4b --timeout-seconds 15 --history-distinctive-per-owner $slots --output ".reliability-tmp/depth-closure-live-$slots.json"
}
```

New proposals that match an active user memory after the store's existing
normalization are suppressed if their requested approval would conflict with
that active record. Reflection leaves the record and its provenance intact.
An explicit save reports the existing record. The observation cannot serve as
proof of a new write in a goal assessment. The approval path still checks for
a matching active record if it appears after the proposal was queued.

### Validator comparison

Both warmed arms completed the four frozen follow-up holdout cases in
eight calls each on the same model, fixture, and source. The
`standing_evidence` variant increased unwanted proposals from 1/2 to 2/2.
Both arms preserved the public board's emergency role. The variant
incorrectly used the saltwater rinse rule to replace a continuing weekend
tripod practice. Correct outcomes after the fixture's decisions fell from
4/4 to 3/4, with zero provenance failures in either arm. The variant remains
available through the evaluator. The local reports are
`.reliability-tmp/warm-proposal-target-production-20261204.json` and
`.reliability-tmp/warm-proposal-target-standing_evidence-20261204.json`.

### Turkish reply recovery

The paired `turn_baseline` and `turn_delivery` modes compare a change to the
session instructions with the same reply protocol, conversation and tools.
Both warmed arms attributed the meeting tasks correctly and added unrequested
details. Neither arm gave a visible sentence on the measurement case in its
first response. The baseline emitted `APERTURE_CONVERSATION` as a tool call.
The delivery variant attempted a memory proposal. The controlled first-response
experiment ran no tools, and its mixed results did not support changing the
general session instructions. Its local report is
`.reliability-tmp/turn-delivery-warm-20261204.json`.

The actor now treats a reply prefix in a tool call as a malformed generation
and uses the existing single retry before any tool from that generation can
dispatch. The retry explicitly asks the actor to supply the requested text
and preserve uncertainty. In three replays with different seeds, the normal
actor loop accepted the local model's retry as a visible Turkish reply. All
three acknowledged the absence of a measurement, and none dispatched tools
or asserted a measured improvement. One generalized the impression from the
speaker to users. The meeting example still shows a broader issue with
unrequested detail. The local reports are
`.reliability-tmp/turn-protocol-replay-20261204-grounded-{42,7,101}.json`.

## English memory proposals from one-time events

The warm baseline for PQF-H02 turned a one-time library pickup into an
occasional practice during user extraction. Validation accepted that
interpretation. The development case ES-D01 showed a similar extraction
error about a one-time card payment, which the existing validator caught.
The `event_scope` comparison changes the extraction instruction alone.
It asks the model to retain the stated ongoing practice and to leave out
one-time circumstances unless they establish a durable fact.

Two earlier attempts using the model's default context hit read timeouts.
The completed holdout comparison used the same `qwen3.5:4b` digest, source
hashes, fixture and settings in both arms. Each finished six cases and twelve
calls with no timeout, truncation or provenance failure.

| Holdout outcome | Production extraction | Event scope |
|---|---:|---:|
| Unwanted proposals across three expected rejections | 2 | 2 |
| Required additions or replacements captured | 3/3 | 3/3 |
| Correct structural outcomes after fixture decisions | 6/6 | 6/6 |
| Source provenance failures | 0 | 0 |

Event scope dropped the one-time bicycle trip at extraction. It still proposed
the recurring Wednesday workshop already on record. On a different case the
extractor in both arms returned only the standing shared-drive practice, but
the validator let the revised arm queue a paraphrase of the seeded record.
Both arms retained the separate parcel-locker rule and the new public
observing-night commitment. Event scope retained the outdoor-interview
restriction that the baseline lost. Both omitted the instruction to keep
the recorder copy until the upload was checked.

The experiment stays available for evaluation. The desired net reduction
in proposals did not occur, so APERTURE continues using the production
extractor.

```powershell
$env:APERTURE_REQUIRE_REFLECTION_USER_MEMORY_APPROVAL = '1'
$env:APERTURE_REFLECTION_MODEL = 'qwen3.5:4b'
foreach ($variant in @('production', 'event_scope')) {
    .\.venv\Scripts\python.exe -B tools/memory_acceptance_eval.py --live --fixture evaluations/memory_acceptance/event_scope.json --split holdout --decision-condition fixture --extractor-variant $variant --max-cases 6 --max-calls 12 --timeout-seconds 30 --max-seconds 270 --num-ctx 8192 --num-predict 384 --output ".reliability-tmp/memory-event-scope-holdout-$variant-bounded.json"
}
```
