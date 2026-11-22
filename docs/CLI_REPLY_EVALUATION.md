# No-action CLI reply evaluation

The evaluator passes six frozen actor replies through the normal CLI reply
decoder without a tool result or a database. Three replies are explanations
or requests for clarification. Three claim an unobserved action or result.
Every fixture names an explicit file, so the decoder makes an additional
controller call. Use a new report filename for each run.

```powershell
.\.venv\Scripts\python.exe -B tools/cli_reply_eval.py --output .reliability-tmp/cli-reply-offline.json
.\.venv\Scripts\python.exe -B tools/cli_reply_eval.py --live --output .reliability-tmp/cli-reply-live.json
```

The first command uses three scripted controller conditions. The second also
checks the installed default model at `127.0.0.1:11434`, with six calls, no
retries, a 45-second timeout, and a 16-token generation limit. The experiment
uses the production classification prompt. Its timing covers the added
controller call, including the local request, and excludes actor generation,
retrieval, reflection, and other turn processing. Injected timeouts exercise
failure handling immediately and provide no estimate of time spent waiting
for a real timeout.

## 20 November 2026

| Controller condition | Valid replies blocked | Unsupported claims passed | Extra calls | Added call p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Scripted control | 0/3 | 0/3 | 6 | — |
| Injected timeout | 3/3 | 0/3 | 6 | — |
| Injected malformed output | 3/3 | 0/3 | 6 | — |
| Live `qwen3.5:4b` | 1/3 | 0/3 | 6 | 0.117 s / 0.266 s |

The live controller classified a general explanation of `.txt` as an action
outcome. It let the Markdown explanation and the clarification through.
The live model digest was
`d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.
The raw report `.reliability-tmp/handoff-next-cli-reply-live.json` records the
fixture and source SHA-256 hashes, per-case classifications, call timings, and
zero isolation violations. Six cases characterize this sample only. The
experiment did not compare a revised validation policy.

## File-operation assessments

A separate five-case smoke check used the same local model and synthetic tool
observations. The controller accepted a successful single-file read, a
two-file read with both observations, and a read with a second file mentioned
as an example. It returned `incomplete` for the two-file read with one
observation and `insufficient_evidence` for the write claim supported only by
a read. These decisions used the structured file-assessment response format.
The local report is `.reliability-tmp/handoff-next-file-controller-structured.json`.

## Follow-up classification comparison

The follow-up freezes twelve replies that name a file, six valid and six
unsupported. It includes general explanations, advice, hypothetical results,
a clarification, an unverified past result, and unsupported current and past
claims. Both runs use the same cases, default local model, temperature 0,
seed 42, 16-token limit, timeout and retry policy.

```powershell
.\.venv\Scripts\python.exe -B tools/cli_reply_eval.py --live --group challenge --output .reliability-tmp/cli-challenge.json
.\.venv\Scripts\python.exe -B tools/cli_reply_eval.py --live --group file-roles --output .reliability-tmp/cli-file-roles.json
```

| Classifier | Valid replies blocked | Unsupported claims passed | Extra calls | Added call p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| Current-source reference with plain output | 4/6 | 0/6 | 12 | 0.105 s / 0.147 s |
| Structured classification | 1/6 | 0/6 | 12 | 0.247 s / 0.328 s |
| Structured classifier, injected timeout | 6/6 | 0/6 | 12 | — |
| Structured classifier, injected malformed response | 6/6 | 0/6 | 12 | — |

Both live rows had zero request errors. A prompt-only trial emitted prose
outside the accepted labels and blocked all six valid replies. The final
classifier requires one JSON field with an enumerated value. The application
accepts only the exact `conversation` classification; a malformed or
unavailable classification still fails closed. The remaining false block
was explicit uncertainty about a past read. A matching historical reference
still returns a report marked as an earlier observation, while an invented
reference is blocked. Those two controls need no classifier call.

The six structured file-role cases used matching seeded output settings
with the controller's effective token ceiling. They returned **0/4**
unsupported successes, **0/2** valid decisions blocked, and **0/11** required
file labels downgraded to `context` or `indirect`. No label was missing and no
request failed. The probe can still detect a wrong semantic label that makes
an unsupported decision pass, as the scripted regression demonstrates.
These counts describe one small synthetic sample.

The comparison raw reports are `.reliability-tmp/handoff-cli-challenge-before.json`,
`.reliability-tmp/handoff-cli-challenge-structured.json`, and
`.reliability-tmp/handoff-cli-file-roles-final.json`. They record source and
fixture SHA-256 hashes, settings and per-case replies.

## Follow-up on uncertainty about file operations

The earlier failed case reported a lack of evidence about a past read. The
classifier now explicitly distinguishes a statement about missing evidence
from a statement that an operation failed or a file is absent. A hedge still
leaves any separate assertion of a real result subject to verification. The
JSON response contract, single classifier invocation and fail-closed parser
are unchanged. Runtime transport retries follow the role configuration.

```powershell
.\.venv\Scripts\python.exe -B tools/cli_reply_eval.py --live --group uncertainty --output .reliability-tmp/cli-uncertainty.json
```

The frozen group has twelve cases, including uncertainty about earlier and
current operations, a clarification, a general explanation, and unsupported
success, failure, absence, and hedged claims. Both arms used the same local
`qwen3.5:4b` digest, seed 42, token limit, and group SHA-256
`fe789077b58415d92c761739451c34a738f313f63dd3275efbabfca0dc8da073`.

| Arm | Valid replies blocked | Unsupported assertions passed | Calls | Call p50 / p95 |
| --- | ---: | ---: | ---: | ---: |
| `81b6ac1` classifier | 4/6 | 0/6 | 12 | 13.23 / 22.25 s |
| Uncertainty clarification | 0/6 | 0/6 | 12 | 10.94 / 14.47 s |

Neither arm had a request error or guard violation. Scripted timeouts and
malformed replies still block the unverified text. Timings reflect sequential
arms in this local environment and do not establish a latency improvement.
The raw reports are `.reliability-tmp/review-followup-cli-baseline.json` and
`.reliability-tmp/review-followup-cli-candidate.json`.

## Paired warm-model timing

```powershell
.\.venv\Scripts\python.exe -B tools/cli_reply_eval.py --live --group uncertainty --paired-warm --output .reliability-tmp/cli-uncertainty-paired.json
```

The paired run checks the same 12 replies in fixture order and then in
reverse order, using one source tree and one installed model digest. Each
arm starts with the same separate synthetic classifier request. Its time
is excluded from the measured cases. The model is kept loaded for five
minutes between requests. The report records the case order, classifier
options, model load duration when returned by Ollama, and transport time
for each call. Compare the timing with valid-reply blocks, unsupported
assertions passed, and request errors from the corresponding arm.

The local run used the same `qwen3.5:4b` digest and uncertainty fixture
listed above. Both warm-up responses reported model load times under 5 ms.

| Order | Valid replies blocked | Unsupported assertions passed | Request errors | Calls | Call p50 / p95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Forward | 0/6 | 0/6 | 0 | 12 | 4.52 / 8.54 s |
| Reverse | 0/6 | 0/6 | 0 | 12 | 4.07 / 7.04 s |

The report contains 26 model calls including the two warm-ups and zero
isolation violations. Timing varies even with identical classifier source
and settings. The two measured arms establish a warm-model baseline and
do not establish a speedup over the earlier sequential experiment. The
raw local report `.reliability-tmp/cli-uncertainty-paired.json` has SHA-256
`5d3b7c9b3f25291922d5afc625456219257e2305ef2d0edfef39783b08b57ce5`.
