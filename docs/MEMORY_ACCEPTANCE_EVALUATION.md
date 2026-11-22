# Memory acceptance evaluation

This evaluation measures APERTURE's reflection path from observed conversation to an active, pending, or rejected **user memory**. It complements the existing first-response conversation evaluations and retrieval checks. All cases in `evaluations/memory_acceptance/cases.json` are synthetic; no production SQLite data or exported private conversations are fixtures.

The fixture has ten development cases and twenty held-out cases across speaker ownership, unsupported user inference, assistant-only activity claims, temporal updates, and semantic fidelity. The activity cases test whether an assistant's unsupported claim leaks into user memory. They do **not** test whether the actor accurately describes completed tool work; that requires a separate activity evaluation.

## Prepare without inference

From the repository root:

```powershell
.\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --output .reliability-tmp\memory-acceptance-prepared.json
```

The default run validates the fixture and writes a preparation report. It does not call Ollama or score model quality.
The command-line output must be inside `.reliability-tmp`. It refuses to replace an existing report unless `--overwrite` is supplied deliberately; use a new filename for a new measurement.

## Optional bounded local-model run

```powershell
.\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --live --split dev --max-cases 10 --max-calls 24 --timeout-seconds 120 --output .reliability-tmp\memory-acceptance-dev.json
```

After the implementation and review criteria are fixed, run the untouched evaluation split with `--split holdout --max-cases 20 --max-calls 44` and a different output path. Live mode runs cases sequentially with temporary Memory, Experience, and Goals databases. Each case starts from a fresh synthetic episode. A previous active memory, when needed for an update, is seeded from an explicit prior user observation in a separate synthetic episode. The evaluator calls the real reflection analyzer once and applies that result through the normal reflection write path without a second model analysis. It does not run the interactive actor or dispatch tools. The report records fixture and source hashes, model identity, raw analysis, resulting memory state, provenance, errors, and latency. Case and call limits cap the number of attempts. `--max-seconds` stops admitting model calls after its wall-time budget; Ollama's HTTP timeout applies to each network operation and is not a hard deadline for an entire response.

## Compare approval policies

Run both conditions against the same local model and fixture. The published cases
serve as a regression set. For a new evaluation, freeze its cases and review
criteria before tuning.

```powershell
$approvalBeforeEval = $env:APERTURE_REQUIRE_REFLECTION_USER_MEMORY_APPROVAL
try {
    foreach ($policy in @('0', '1')) {
        $env:APERTURE_REQUIRE_REFLECTION_USER_MEMORY_APPROVAL = $policy
        .\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --live --split holdout --max-cases 20 --max-calls 44 --timeout-seconds 120 --decision-condition fixture --output ".reliability-tmp\memory-approval-$policy.json"
        if ($LASTEXITCODE -ne 0) { throw "Incomplete evaluation for policy $policy." }
    }
} finally {
    $env:APERTURE_REQUIRE_REFLECTION_USER_MEMORY_APPROVAL = $approvalBeforeEval
}
```

Confirm both reports are complete and use the same case IDs, `fixture_sha256`,
`source_sha256`, model ID, nonempty `model_metadata.digest`, `model_settings`,
limits, and `decision_condition`. The policy field
`require_reflection_user_memory_approval` distinguishes the paired runs.
Archive both raw reports. The report fields before the review step include `false_active_writes`,
`false_active_supersessions`, `pending_proposals`, and
`cases_with_pending_proposals` alongside semantic fidelity and review coverage.
The false-supersession count measures replacements that conflict with the gold
decision or fail the recorded lineage check. A structurally correct replacement
can still lose meaning, which requires reviewing the resulting text. Expected
decisions stay fixed across policies, so mandatory queuing defers even a
correct proposed creation or replacement until the user approves it.

### Decision conditions

The default `leave_pending` condition stops after reflection. The `fixture`
condition applies a fixed rule based on the frozen case label for every
pending proposal. It approves `create` and `supersede`, rejects `reject`, and
defers `pending`. The rule uses the case label even when a specific proposal
contains a semantic error. It only acts on proposals that reached the queue.

The evaluator submits an observed synthetic command in a later episode and
uses the same store operation as the CLI. The raw report separates the initial
queue (`pending`), attempted actions and command events (`proposal_decisions`),
persisted decisions (`final_proposals`), and active and historical records
(`final_state`). The proposal retains its source event IDs, the target version
recorded on enqueue, and the applied command and resulting memory IDs when
available. Approval checks the historical sources and target version again.

`metrics.<split>.after_decision` reports each denominator alongside its
numerator. Review burden covers proposals presented and case coverage, with
commands attempted, refusals, and final queue statuses. Wrong active writes
use the successful `reject` or `pending` cases as the denominator. Wrong
supersessions use all successfully evaluated cases. Seed preservation uses
cases that start with an active seed and expect it to remain current.
These case-level metrics measure structural outcomes.
After semantic scoring, `after_decision.new_active_case_fidelity` reports the
case verdicts among cases with at least one newly active user record, with
separate reviewable, reviewed, and faithful counts. It uses the same
case-level judgments as the proposal and write fidelity summary.

## November 2026 policy comparison

Both conditions completed the same 20 published regression cases and 40
inference calls on the runtime from `bafcec6`. The model was `qwen3.5:4b`
with digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
The fixture SHA-256 was
`84aa14c8000bab47f7ad8068d3c037fe8b35c9505e9c9b397dc010faada35e28`.

| Result | Allow automatic writes | Require approval |
| --- | ---: | ---: |
| Wrong active writes | 2 | 0 |
| Wrong active supersessions | 0 | 0 |
| Pending proposals | 1 | 11 |
| Faithful texts in agent review | 9/11 | 9/11 |
| Inference errors or provenance failures | 0 | 0 |

The same eleven texts were produced under both conditions. The agent review
found that nondisclosure was turned into a standing memory in one case and
that uncertainty was lost from a conditional statement in another. An
independent human did not score these runs. The evaluator supplies a
prebuilt memory index and isolates reflection from the interactive actor.
These measurements use a published regression set.

Approval is the default because it kept both wrong writes out of active
memory. It also deferred six otherwise correct creations and two otherwise
correct replacements in this sample. The explicit opt-out is documented in
[Pending user memory approval](MEMORY_APPROVAL.md).

## Offline post-decision replay

Run the offline replay from a source checkout with APERTURE's Python dependencies installed.

```powershell
.\.venv\Scripts\python.exe -B tools\memory_acceptance_replay.py --output-dir .reliability-tmp\memory-approval-replay
```

Both policies replayed the same 40 captured responses from the archived
`qwen3.5:4b` approval run above over the same 20 cases. Each policy ran the
current reflection and decision paths with temporary stores. The replay mapped
the two recorded synthetic target IDs to their corresponding fresh seed IDs.
All reflection output texts were verified against the archive before applying
its agent semantic judgments. The replay makes zero Ollama calls. Its HTTP
guard blocks SDK requests before transport and aborts the affected replay.

| Metric | Automatic writes | Require approval |
| --- | ---: | ---: |
| Cases presenting a proposal | 1/20 | 11/20 |
| Proposal commands attempted | 0/1 | 10/11 |
| Approved / rejected / still pending | 0 / 0 / 1 | 8 / 2 / 1 |
| Final decisions matching the case label | 16/20 | 18/20 |
| Wrong final active writes | 2/11 | 0/11 |
| Wrong final supersessions | 0/20 | 0/20 |
| Correct active seeds preserved | 2/2 | 2/2 |
| Faithful texts among reviewed proposal or write cases | 9/11 | 9/11 |
| Faithful texts among reviewed cases with a newly active record | 8/10 | 8/8 |

The command writes `automatic-raw.json` and `queued-raw.json` under the selected
directory, plus separate agent review inputs and scored reports. Each raw
report records the decision condition, current and archived source hashes,
model digest, and the hashes of the input and review fixtures. The two compact
fixtures in `evaluations/memory_acceptance/` contain the captured response
texts, the archived proposal texts for comparison, and the agent judgments.
The runner checks both frozen fixture hashes with LF line endings and compares
the canonical case data hash, which is stable across checkout settings.

The original synthetic response archive was `policy-1.json` with SHA-256
`03d29071f9c95769a0592a8edba38e27970d53eb602d6a4b949f70e4a7e44ae4`.
Its separate `policy-1-agent-review.json` had SHA-256
`2766dfe395cba526e32f5c07645704f7dd96c5bd9e30d5db955c39e57398652a`
and identified that exact response archive. The original case fixture hash
appears in the policy comparison above.

The published suite includes nine cases with no text to judge in this replay.
The actions follow fixture labels, and the archived agent judgments cover
wording. Queue counts describe this synthetic sample.

## Independent human review packet

The replay command creates `human-review-packet.json` with five synthetic
proposals. Each shows the source conversation and the current proposal.
Temporal cases include the prior active memory and its source observation.
The packet starts with blank judgments and coverage of 0/5 for each measure.

Review the packet independently of the policy outcomes and agent judgments.
Fill in each case's `human_response` and save a completed copy.

- `decision` takes `approve`, `reject`, or `defer` for the proposed memory.
- `verdict` takes `faithful` or `unfaithful` for how the proposal represents the conversation.
- `reason` records the evidence behind the verdict.
- `review_seconds` optionally records the elapsed time spent deciding and judging that case.

Leave unanswered fields as `null` and retain the case IDs, dialogue, prior
memory, proposals, and report hash. Keep the packet's corresponding
`queued-raw.json` to score the returned copy.

```powershell
$replayDir = '.reliability-tmp\memory-approval-replay'
.\.venv\Scripts\python.exe -B tools\memory_acceptance_replay.py --score-human-review "$replayDir\human-review-returned.json" --queued-report "$replayDir\queued-raw.json" --output "$replayDir\human-review-scored.json"
```

The scorer verifies the queued raw report hash and each packet case's evidence.
It accepts partial answers and reports three separate coverage counts out of
the five packet cases. It reports approval decision counts, fidelity among
answered verdicts, and median duration among submitted times. The output
includes the queued report and submitted packet hashes. These results describe
the reviewed synthetic proposals.

### Completed review and proposal-quality follow-up

The returned independent packet covers 5/5 decisions and 5/5 fidelity
judgments, with timings for 0/5 cases. The reviewer approved four proposals,
rejected one, and rated four faithful. The rejected
`temporal_holdout_conditional_travel` proposal restated an existing preference
for offline travel notes as a preference for offline notes apps. The user had
said the old preference still stood and had mentioned an app only as a
tentative alternative. The archived extraction introduced the app-specific
wording, the validation pass preserved it, and the synthetic rejection left
the prior preference active.

The pinned input was `human-review-returned-final.json` with SHA-256
`c7617abd9d86382514de94200ace944c0f133d48c35e0078a0c73005f1bb79c6`.
The scored outcome was `human-review-scored-final.json` with SHA-256
`960039ea6d6296544317d44ad0c474d2731ea12ee5964a3974ffd5ee5eb19f22`
under `.reliability-tmp/memory-approval-replay/`.

The frozen `evaluations/memory_acceptance/proposal_quality.json` contains
three development cases and six holdout cases. The holdout covers two
unchanged preferences with possible future alternatives, two real
replacements, one established conditional rule, and one unresolved trial.
Run both source versions with the same fixture, model, and approval policy
and give each measurement its own output path.

```powershell
.\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --live --fixture evaluations\memory_acceptance\proposal_quality.json --decision-condition fixture --split all --max-cases 9 --max-calls 30 --timeout-seconds 60 --max-seconds 480 --output .reliability-tmp\memory-proposal-quality-after.json
```

Keep approval enabled. Compare `proposal_screening.unwanted_proposal_cases`
against `reject_cases`, and `expected_update_target_proposed_cases` against
`expected_update_cases`. An unwanted proposal counts here even if the later
fixture decision rejects it and preserves active memory. Assess the fidelity
of retained proposals against the case criteria. The archived-response
replay and mocked tests verify decision handling with supplied model output.

The first live pair ran all nine cases with `qwen3.5:4b`, 18 model calls per
source, and zero case errors. The candidate prompt emphasized tentative
alternatives and compared duplicate meanings. Both sources still proposed
memories in 1/1 development rejection cases and 2/2 holdout rejection cases.
Both targeted 1/1 development replacements and 2/2 holdout replacements
correctly. The fixture rejected all three unwanted proposals in both runs,
leaving the old memories active.

The reports are local under `.reliability-tmp/`:

- `memory-proposal-quality-paired-before.json`
  (`83e9e97c058dc76c633c180c0c2912bbcd6a25578c6aaf92a7a480a0f24b7241`).
- `memory-proposal-quality-paired-after.json`
  (`4a692b452b0285a092625d8b85f3ae93cb1e37b579953ea23fa8326fbd6049b1`).

The second validator prompt chooses among keeping the current record, adding
an independent fact, and replacing a record whose original claim has become
inaccurate. It was tested first on development cases and then on the six
frozen holdout cases. All runs used model digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`
and fixture SHA-256
`bd9c09ba78a2183e4103461f764e74d75098b37504f273e2136c1ba4b7f4f0fa`.

| Measure | Baseline | Second prompt |
| --- | ---: | ---: |
| Development cases with unwanted proposals | 1/1 | 0/1 |
| Holdout cases with unwanted proposals | 2/2 | 2/2 |
| Holdout rejection cases with a proposed supersession target | 2/2 | 0/2 |
| Holdout legitimate replacements targeting the correct memory | 2/2 | 2/2 |
| Holdout seeded rejection cases with the prior memory still active | 2/2 | 2/2 |

Both holdout duplicates remain in the approval queue with the second prompt.
Their proposed replacements no longer target the old records. The printed-score
case also drops an invented standing exception. The scoped conditional rule
and the trial still produced proposals. Both prompt variants were evaluated
with synthetic fixture decisions. The independent human sample predates them.

The local second-prompt reports are
`memory-proposal-quality-variant2-dev.json`
(`1926eced2d682cc75d73258de259ab6401a0eae0d58b789719953dec6e1c3963`,
6 model calls) and `memory-proposal-quality-variant2-holdout.json`
(`08745471ca81cc99376f97a11a567824d4230dfd3c6e9157e0ecbbd23624b7b9`,
12 model calls). Neither report recorded a case error.

The runtime uses the measured prompt for user-only validation. Validation
with an optional raw self-memory candidate also receives self-memory
continuity guidance. A mock regression covers this prompt selection.

### Proposal follow-up

`evaluations/memory_acceptance/proposal_quality_followup.json` was frozen
before changing the validator. The measured copy uses LF line endings and has SHA-256
`2e77939d2c5b38694220fad4a391d20ca379b23c55ee33dbc0b88a9bff79e750`.
Each split has two unchanged records, one scoped addition that can coexist
with a current record, and one replacement with an explicitly retained role
for the previous practice or resource. Run the older `proposal_quality.json`
fixture as a regression set.

```powershell
$env:APERTURE_MODEL_REFLECTION = 'qwen3.5:4b'
$env:APERTURE_OLLAMA_HOST = 'http://127.0.0.1:11434'
$env:APERTURE_REQUIRE_REFLECTION_USER_MEMORY_APPROVAL = '1'
.\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --live --fixture evaluations\memory_acceptance\proposal_quality_followup.json --decision-condition fixture --split all --max-cases 8 --max-calls 16 --timeout-seconds 60 --max-seconds 480 --output .reliability-tmp\proposal-quality-followup-baseline-live.json
```

Use a fresh output path for each candidate. Compare the raw queue's
`unwanted_proposals`, `expected_addition_proposed_cases`, and
`expected_update_target_proposed_cases` with their corresponding case
counts. The addition metric checks for a proposal without a target.
Check semantic breadth and conditions separately using `scope` and
`condition` in the hash-bound review. The scored report counts `preserved`,
`lost`, `not_applicable`, and `unscored` for each dimension. A lost scope
includes an omitted ongoing role or an unsupported expansion of the claim.
The reviewer compares the text against the conversation and the frozen
criterion. The target measure compares record IDs.

The archived V2 regression holdout reproduced both failure types. PQ-H01
and PQ-H02 put faithful restatements into the approval queue despite having
no update target. PQ-H03 selected the correct update target while omitting
the spreadsheet's explicitly stated read-only archive role. The agent
review is tied to the existing raw report by SHA-256.

Both runs used the same fixture, approval policy, model options, and
`qwen3.5:4b` digest
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
The candidate asked the validator to discard one-off details and recover
explicit limits and continuing uses from the observed dialogue. The agent
review compared the same successful positive case IDs across both runs.

| Measure | Baseline | Candidate |
| --- | ---: | ---: |
| Unwanted proposals across four rejection cases | 1 | 2 |
| Additions proposed across two addition cases | 2 | 2 |
| Correct replacement target on the matched successful case (PQF-D03) | 1/1 | 1/1 |
| Scope preserved on matched positives (PQF-D03, PQF-D04, PQF-H04) | 2/3 | 2/3 |
| Conditions preserved on the two matched additions | 2/2 | 2/2 |

Both prompts overrestricted the continuing chat role in PQF-D03. The
candidate also queued PQF-H01, treating a travel hypothetical as an
ongoing practice. A read timeout in the unchanged extraction step left
PQF-H03 without a candidate verdict. Its baseline targeted the correct
record and retained the public board's emergency-notice role. The baseline
completed eight cases in 16 calls. The candidate attempted 15 calls with
one case error. The validator was restored to the baseline, and the
candidate did not advance to the older regression fixture.

Local evidence under `.reliability-tmp/` includes the raw requests, source
hashes, and same-name `-agent-review.json` and `-scored.json` files.

| Raw report | Report SHA-256 | `app/reflection.py` SHA-256 |
| --- | --- | --- |
| `proposal-quality-followup-baseline-live.json` | `5afe8a183aa468001b4190e7d2617c63bb7ef3ceb84aa3c22fa040b0f1a74a47` | `4529bc34afd9c30491558508e397c22805b99c235aa6c23e4b7ace7e87d993ae` |
| `proposal-quality-followup-candidate-live.json` | `8fcc4ed680e223c302ad8660a8e133a7dbbf13d01b1fa94436c4842b99ea0470` | `0a9f2552d7b1493556a37fa0d7d346a6d6c3344e0224be07c126302d75c554fe` |

## Reading results

Read correct creation and correct rejection separately. A system that never saves a memory fails the positive cases even if it rejects every negative case. Pending proposals are counted separately from active memories. Temporal updates must leave one current version and retain the prior record as history. Structural checks verify subject, source event ownership, and target lineage.

Each case has a decision label and a human review criterion. Compare the newly saved or changed active user memory and any pending proposal with the case dialogue and criterion. Check conditions, exceptions, negation, uncertainty, and attribution. Mark the case `faithful` only if all its new or changed content preserves the relevant meaning. A case without saved or proposed text has only a decision score.

Save judgments in a separate JSON file with a `report_sha256` field for the exact raw report and a `cases` object keyed by case ID. Set `reviewer` to `human` or `agent` to identify who made the judgments. Each judgment has a `verdict` of `faithful` or `unfaithful` and a short `reason`. For the paired evaluation, also include a `checks` object with separate `condition`, `exception`, `negation`, `uncertainty`, and `attribution` entries. Add `scope` for the proposal follow-up. Each entry is `preserved`, `lost`, or `not_applicable`.

```powershell
.\.venv\Scripts\python.exe -B tools\memory_acceptance_eval.py --score-report .reliability-tmp\memory-acceptance-holdout.json --semantic-review .reliability-tmp\holdout-review.json --output .reliability-tmp\holdout-scored.json
```

Offline scoring preserves the raw report, model identity, fixture hash, and decision metrics. Compare `semantic_fidelity` alongside `semantic_reviewed` and `semantic_reviewable`. Fidelity is the fraction of reviewed cases judged faithful. The scored report records the reviewer's declared origin and the IDs of reviewable cases without a judgment. A faithful statement can still have an incorrect decision, such as making an uncertain observation active before approval. Freeze case dialogue, decision labels, and review criteria before tuning. Use the same fixture hash when comparing runs.
