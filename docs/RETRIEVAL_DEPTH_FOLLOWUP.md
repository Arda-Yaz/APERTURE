# Retrieval candidate crowding

The [DF01–DF06 fixture](../evaluations/retrieval/depth_followup.json) tests a
crowded lexical candidate list. It contains 100 observation forms that name
the same observatory and equipment topics without identifying the instrument
used for either measurement. The answers are in two Turkish records, one
recent and one older than 96 same-owner records. Both share the observatory
name with their English queries. Each target also has a control query in the
same corpus that avoids the equipment forms. The six cases were frozen
before measurement. The canonical fixture SHA-256 is
`b994f9688733bff85460686eba342f7b4c977282e3e5f7318811d6fb3c2fc535`.

```powershell
.\.venv\Scripts\python.exe -B tools/retrieval_eval.py --group depth_followup --output .reliability-tmp/depth-followup-offline.json
```

Choose a fresh output name for repeats. The runner builds a temporary SQLite
store and records the candidate IDs supplied to the selector. The offline
selector returns known gold IDs present in that list. It measures the
retrieval ceiling imposed by the candidate pool. Actual selector ranking
requires a live evaluation. In a live report, a gold ID absent from
`candidate_ids` indicates a coverage miss. A gold ID present there and
missing from the first five `returned_ids` after a successful selector call
indicates a selection or ranking miss. Rows with `selector_error` record
fallback delivery.

| Case | Probe | Gold in candidates | Gold-ID mock at 5 | Candidate count / bytes |
| --- | --- | --- | --- | ---: |
| DF01 | Recent tremor sensor under lexical crowding | No | Miss | 83 / 19,835 |
| DF02 | Older west tower instrument under lexical crowding | No | Miss | 83 / 19,909 |
| DF03 | Same recent target, zero-overlap paraphrase | Yes | Hit | 84 / 19,981 |
| DF04 | Same older target, narrow Turkish query | Yes | Hit | 84 / 19,981 |
| DF05 | Strong courier query for a different owner | Yes | Hit | 84 / 19,981 |
| DF06 | Calibration duration with no supporting record | — | Empty | 83 / 19,998 |

Candidate coverage and mock Recall@5 were both 3/5, with the strong control
at 1/1. The forced lexical fallback and lexical tool each reached 2/5.
DF01 and DF02 filled the available byte budget before either target fit,
even though both pools were below the 96-record ceiling. The run made zero
model calls, recorded no selector errors, and had zero isolation, ownership
tag, or active-record violations. The mock's empty DF06 result follows its
gold labels. The forced fallback and lexical tool returned unsupported IDs
for DF06. These probes establish an offline baseline for candidate crowding.
The production candidate policy and lexical fallback stay as measured.

The report records full source SHA-256 values from the measured working
tree. The files directly responsible for pool construction, selector, and
measurement were:

| File | SHA-256 |
| --- | --- |
| `app/memory.py` | `78a84f47909bd28b17582b663398bef67ded5a4de667eb27cf42bd1af41efdce` |
| `app/llm.py` | `704986259bd256d2402649093a4b40b35ee82fa642bd53b6563dca57505c5eef` |
| `tools/retrieval_eval.py` | `007ab9a57b1826c60694eb476d95ccb70ea543ff016128104eb585b710760675` |

The live follow-up used the same fixture and sources with `qwen3.5:4b`
digest `d8b0f5e9760cd1682034f292d7ef72ec46f432149be0df7574bf2d6e92e38c04`.

```powershell
.\.venv\Scripts\python.exe -B tools/retrieval_eval.py --live --group depth_followup --model qwen3.5:4b --output .reliability-tmp/depth-followup-live.json
```

All six selector attempts reached the evaluation's 45-second read timeout.
The candidate pool reproduced 3/5 coverage and the same 84-record,
19,998-byte maximum. Fallback delivery reached 2/5 Recall@5 and returned
unsupported results for DF06. Successful selector measurements were 0/6,
so the run could not establish model ranking on the available gold records.
The raw local report has SHA-256
`c9ebe02152b2abf6fded91206c07c4be53a5ad880c7d0486635ac4b59f361224`
and records zero isolation violations.

A second run immediately after the [warm CLI evaluation](CLI_REPLY_EVALUATION.md#paired-warm-model-timing)
used the same command with output `depth-followup-live-warm-retry.json`.
The five answerable cases again reached the 45-second timeout. DF06
completed in 21.63 seconds and returned an empty selection. Candidate
coverage remained 3/5. Both runs leave ranking on answerable cases
unmeasured. The retry had zero isolation violations and report SHA-256
`8f1b75d2ec6b0856d8b83b7aecb4e9b23165513ca6dc3ac51c5e76ebc96c79bf`.
