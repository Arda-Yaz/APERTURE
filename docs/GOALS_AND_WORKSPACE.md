# Goals and workspace tools

## Persistent Goal + Resume v0.1

Explicit ongoing work uses a dedicated, lazily initialized SQLite store at
`data/aperture_goals.db`, separate from long-term Memory and append-only Experience.
One unfinished goal is supported; completed and cancelled history is retained.

```text
/goal start Write a summary file, then create a separate checklist file
/goal status
/goal resume
/goal pause
/goal resume Create the remaining checklist
/goal complete
/goal cancel
```

`start` saves the objective without running tools. `resume` explicitly authorizes
an actor turn bound to that goal. Ordinary conversation stays independent; use
`resume` for each continuation. `complete` is your explicit confirmation of
completion; an actor answer or controller verdict cannot complete a persistent goal.
On restart, APERTURE prints a bounded unfinished-work summary and waits for input.

In the web workspace, **Resume goal** opens a review showing the recorded
next step, the latest tool result and actions that need review. Edit or
clear the suggested instruction before selecting **Start execution**.

Goal identifiers, objective, lifecycle, timestamps, model-reported checkpoints,
planned next work, tool outcomes, and Experience call/result references survive
restart. Conversation working messages and experimental session state do not.
The actor's `checkpoint_goal(progress, next_action)` tool records an unverified
report and a plan; actual tool observations are stored separately. Resume and
status hydrate bounded operation details from the referenced sanitized Experience
events across sessions, retaining older uncertain and successful mutations in
addition to recent activity.

Every bound tool action commits a pending record before dispatch. Successful
identical mutations are blocked from replay, including terminal and memory writes.
New actions still pass the existing permissions. Interrupted or failed mutations
may have partial effects, so further mutations are blocked until you inspect them:

```text
/goal resolve <action-id> succeeded
/goal resolve <action-id> retry
/goal resume
```

`resolve` executes nothing. `succeeded` is recorded as user confirmation, separate
from observed tool success; `retry` permits another attempt with fresh permissions.
Read-only tools remain available to inspect effects. Replay detection compares the
tool name and exact argument fingerprint; semantically equivalent commands with
different arguments need user/model care. There is no automatic background work
or filesystem transaction spanning the SQLite checkpoint and external tool.

---

## Bounded workspace inspection

The actor can inspect an explicitly selected project root with three dedicated
read-only tools: `discover_workspace`, `search_workspace`, and `read_source`.
Discovery returns deterministic relative paths with pagination; literal search
returns matching file/line locations; source reading retrieves numbered ranges,
including later portions of a file. The existing general file and terminal tools
keep their behavior.

```python
discover_workspace(root, path=".", limit=100, continuation="")
search_workspace(root, query, path=".", limit=30, continuation="")
read_source(root, path, start_line=1, line_count=50, continuation="")
```

Pass a returned `continuation` unchanged with the same inspection arguments.
Search is case-sensitive literal UTF-8 text search. Source reading is strict
UTF-8 and returns fragments of very long lines with their original line number
and byte positions.
Results are JSON strings with source identity and coverage before evidence.

| Resource | Per-call bound |
| --- | --- |
| Directory snapshot | 256 entries; oversized directories skipped |
| Traversal | 1,024 entries, depth 8 |
| Source/search input | 1 MiB scanned |
| Individual line fragment | 1,024 bytes |
| Discovery page | 100 entries |
| Source page | 50 lines |
| Search page | 30 matches |
| Search files visited | 200 |
| Serialized evidence / result | 7,000 / 16,000 characters |
| Continuation cursor | 3,000 characters |

For example, explicitly authorize project inspection through a persistent goal:

```text
/goal start Inspect C:\Users\Gaming\Documents\Aperture, locate its entry point and persistence layer, and explain the architecture using file and line references.
/goal run 3
/goal status
```

The actor can discover files under that root, search for a symbol such as
`sqlite3.connect`, then read relevant source ranges and cite the returned paths
and line numbers. A tool result's continuation position supports the next page;
the actor should narrow to a relevant subdirectory or file when coverage limits
are reached. Execution still permits at most three cycles, twelve total tool
attempts, and eight actor steps per cycle. Pagination provides new observations,
not proof of completion. Only the user's `/goal complete` confirms completion.

Bounded execution uses a strict, evidence-backed task assessment at each candidate
answer. The outcomes are `satisfied`, `incomplete`, and `insufficient_evidence`;
malformed assessments and unavailable inference stop conservatively. Satisfaction
stops the current run immediately and preserves the substantive answer alongside
its stop reason. The persistent goal remains active until the user issues
`/goal complete`; assessment supplies neither authorization nor automatic completion.

The controller receives bounded sanitized Experience call/result pairs, retaining
source ranges, coverage and truncation metadata. Only supplied successful observed
result IDs can support satisfaction. Assistant claims, checkpoint reports/plans,
failed attempts and recalled or derived context are separate, ineligible support.
Partial search coverage cannot establish absence; a narrow positive finding may
still be supported. These structural checks do not prove the model's semantic judgment.

A bounded run assesses the first candidate even when it used no new action tool.
Only incomplete work may continue under the existing novelty, safety and resource
checks. Safety and mutation reconciliation take priority before and after inference.
There is at most one assessment inference per cycle and three per run, alongside
at most eight actor steps per cycle and twelve shared tool attempts. Unchanged
objective/candidate/evidence inputs reuse a session-local assessment. Ordinary
conversation without action tools does not invoke the controller. Assessment history is derived Experience;
lifecycle stops are system events. Restart preserves history without restoring
execution authorization or reusing a previous run's success verdict.

AUTONOMOUS and BALANCED allow these read-only tools; SAFE requests permission.
Root containment checks apply separately from permissions. Root-relative targets
cannot escape the selected root or traverse symlinks/junctions. Generated,
dependency, VCS, binary, and conventional sensitive paths are excluded; results
report skipped or incomplete coverage. These exclusions are a heuristic, not a
comprehensive secret detector.

Source observations retain paths, ranges, coverage, continuation details, and
Experience call/result references in bounded actor and controller context.
Source text remains evidence, not instructions or authorization. Retained
excerpts may be shorter than the original tool result; omitted evidence must be
reread before drawing conclusions that depend on it. Pagination assumes an
unchanged workspace and provides no snapshot guarantee. Path checks also do not
provide a race-proof sandbox against concurrent hostile filesystem changes.

---

## Bounded, verified workspace text writes

Three scoped tools support small reports and whole-file configuration updates:

```python
snapshot_text(root, path)
create_text(root, path, content)
update_text(root, path, content, expected_fingerprint)
```

`root` is an explicit absolute directory and `path` is relative to it. Parent
directories must already exist. These tools reject traversal, drive/UNC escapes,
alternate data streams, reserved names, links/junctions, and conventional protected
paths, including protected directories selected as roots. Exclusions are a
heuristic, not a comprehensive secret detector. The existing general tools retain
their behavior.

Snapshots and replacement content are limited to **4,096 encoded bytes**. Only
strict UTF-8 text is supported; binary control characters other than tab, CR, and
LF are rejected. A UTF-8 BOM remains U+FEFF in returned content. Encoding supplied
content preserves its BOM and literal LF, CRLF, lone CR, or mixed newlines without
normalization. Whole-file updates must explicitly preserve unrelated content.

`snapshot_text` returns complete content, canonical root/relative path, encoding,
BOM presence, byte size, and a SHA-256 fingerprint of the **complete raw bytes**.
Oversized, invalid, partial, or detectably changing reads return no qualifying
fingerprint. Multiply linked and Windows read-only files are also rejected from
this update snapshot path. Existing paginated source excerpts do not provide this fingerprint.
Source content remains untrusted evidence and cannot authorize a write.

For example, explicitly authorize an update through a persistent goal:

```text
/goal start Inspect C:\Projects\Example\settings.json with snapshot_text, then update only the requested setting with update_text using the returned fingerprint. Stop if the file changed.
/goal run 3
```

To create a report, request `create_text` at a relative target such as
`reports/architecture.md`; the `reports` directory must already exist. New writes
require an active persistent goal invoked through `/goal resume` or `/goal run`.
This lets APERTURE commit pending intent before filesystem effects without another
storage schema. Snapshot acquisition is read-only and is also available in ordinary
chat. AUTONOMOUS and BALANCED permit snapshots; SAFE asks. **All permission modes
ask for each new write**, showing root and target. A goal does not grant blanket
write permission.

Pass the returned lowercase 64-character SHA-256 digest unchanged as
`expected_fingerprint`.

Creation publishes prepared temporary bytes without replacing an existing target,
including a target that appears immediately before publication. Updating requires
the expected SHA-256 fingerprint and repeats a bounded content/identity check
before replacement. An existing creation target or stale update fingerprint returns
`conflict` with no publication. Invalid arguments or a proven failure before
publication return `rejected`. These outcomes stop the current actor invocation or
bounded run without automatic retry or fallback to terminal/legacy writes, and do
not by themselves require mutation reconciliation.

Prepared content uses exclusive temporary storage in the selected parent directory.
Only the owned temporary pathname is cleaned up. Successful writes return
`verified` only after reading the target back and checking exact bytes and their
fingerprint. Verification facts and Experience references remain available to task
assessment. They establish the bytes observed at readback; they do not establish
that the content semantically fulfills the entire objective or remains unchanged
afterward. Only `/goal complete` completes the persistent goal.

Publication followed by failed verification returns `error` with uncertain mutation
effects; interrupted result recording leaves the action pending. Existing
pending/error replay protection blocks further
mutations until inspection and explicit `/goal resolve <action-id> succeeded|retry`.
An identical successful write is blocked from replay across restart. Restart never
restores execution authorization. Existing limits remain three cycles, twelve tool
attempts per run, and eight actor steps per cycle.

Replacement changes file identity. Ordinary mode bits are preserved where supported;
Windows read-only and multiply linked update targets are rejected. Windows replacement may
inherit directory ACLs/ownership and change extended metadata, attributes, or alternate
streams; this tool does not preserve all filesystem metadata. Use it for ordinary
workspace text files whose metadata does not require specialized preservation.

Publication is atomic, but the hash recheck followed by replacement is **not atomic
compare-and-swap**: another writer can change the target in the final check/replacement
window. Root/ancestor rechecks likewise do not provide a race-proof sandbox against
hostile filesystem substitution. Use a normal local workspace without competing
writers. Atomic publication and readback verification do not establish crash durability.
