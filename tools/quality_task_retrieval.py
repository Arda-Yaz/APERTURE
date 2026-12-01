"""Bounded real-model retrieval probes against a hash-verified initial source.

Only this task's source snapshot and synthetic records are used. No actor tools
are dispatched and no production store is opened.
"""
import argparse
import hashlib
import json
import subprocess
import tempfile
import types
from pathlib import Path
from unittest.mock import patch

import conversation_eval as support
PROBES = [
    dict(id="zero_overlap_en", query="What part of the day is best for concentrated tasks?", dialogue="",
         target_index=1),
    dict(id="zero_overlap_tr", query="Gürültü açısından çalışma ortamı tercihi neydi?", dialogue="",
         target_index=2),
    dict(id="contextual_follow_up", query="Peki hangi saatleri seçiyordu?",
         dialogue="user: Deniz'in odaklanma zamanını hatırlıyor musun?\nassistant: Kayıtlı tercihi kontrol edebilirim.",
         target_index=1),
]


def load_baseline(before_path, revision):
    root = support.ROOT
    before = json.loads(before_path.read_text(encoding="utf-8"))
    commit = subprocess.run(
        ["git", "rev-parse", "--verify", "--end-of-options", f"{revision}^{{commit}}"],
        cwd=root, capture_output=True, check=True, text=True,
    ).stdout.strip()
    blob = subprocess.run(["git", "show", f"{commit}:app/memory.py"], cwd=root,
                          capture_output=True, check=True).stdout
    expected = next(v for k, v in before["source_sha256"].items() if k.replace("\\", "/") == "app/memory.py")
    variants = [blob, blob.replace(b"\r\n", b"\n").replace(b"\n", b"\r\n")]
    original = next((value for value in variants if hashlib.sha256(value).hexdigest() == expected), None)
    if original is None:
        raise RuntimeError("Initial source hash mismatch; cannot claim a before comparison")
    return commit, expected, original, before["fixture"]["memories"]


def evaluate(output, *, before_path, revision):
    import ollama

    root = support.ROOT
    output = output.resolve()
    if output == before_path.resolve() or output.is_relative_to((root / "data").resolve()):
        raise ValueError("Report output must be separate from the baseline report and production data.")
    commit, expected, original, memories = load_baseline(before_path, revision)
    baseline = types.ModuleType("task_initial_memory")
    baseline.__file__ = str(root / "app/memory.py")
    exec(compile(original, baseline.__file__, "exec"), baseline.__dict__)
    client = ollama.Client(host="http://127.0.0.1:11434", timeout=120)
    probes = []
    for item in PROBES:
        probe = dict(item)
        probe["target"] = memories[probe.pop("target_index")]["content"]
        probes.append(probe)
    report = dict(scope="retrieval-only; initial hash-verified lexical source vs current same-model selector",
                  synthetic=True, probes=probes, baseline_commit=commit, initial_source_sha256=expected,
                  current_source_sha256=hashlib.sha256((root / "app/memory.py").read_bytes()).hexdigest(),
                  results=[], calls=[])
    report['source_sha256'] = {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in (Path(__file__).resolve(), root / 'app/llm.py', root / 'app/memory.py')}

    def save():
        output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')

    def chat(**kwargs):
        if len(report["calls"]) >= len(PROBES):
            raise RuntimeError("Probe inference budget exceeded")
        record = dict(probe=probe["id"], request=kwargs)
        report["calls"].append(record)
        try:
            response = client.chat(**kwargs)
            record["response"] = response.model_dump(mode="json")
            return response
        except Exception as exc:
            record["error"] = f"{type(exc).__name__}: {exc}"
            raise
        finally:
            save()

    with tempfile.TemporaryDirectory(prefix="aperture-retrieval-probe-") as directory, support.synthetic_runtime(directory) as (llm, _):
        import memory

        report["model"] = llm.MODEL
        report["model_info"] = client.show(llm.MODEL).model_dump(mode="json")
        old = baseline.MemoryStore(Path(directory) / "initial-memory.db")
        new = memory.MemoryStore(Path(directory) / "current-memory.db")
        for record in memories:
            old.remember(**record, source="synthetic_task_fixture")
            new.remember(**record, source="synthetic_task_fixture")
        with patch.object(llm, "ollama_chat", chat):
            for probe in probes:
                previous = old.search(probe["query"], limit=3)
                current = new.search(probe["query"], limit=3,
                                     recent_dialogue=probe["dialogue"], selector=llm._select_memory_ids)
                old_contents = [item["content"] for item in previous]
                new_contents = [item["content"] for item in current]
                report["results"].append(dict(id=probe["id"], query=probe["query"],
                    before=previous, after=current,
                    before_target_found=probe["target"] in old_contents,
                    after_target_found=probe["target"] in new_contents,
                    selected_non_targets=[content for content in new_contents if content != probe['target']],
                    target_token_overlap=sorted(baseline._tokenize(probe["query"]) & baseline._tokenize(probe["target"]))))
                save()
    save()
    print(json.dumps([{key: row[key] for key in ("id", "before_target_found", "after_target_found", "target_token_overlap")}
                      for row in report["results"]], ensure_ascii=False), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--before-report", required=True, type=Path)
    parser.add_argument("--baseline-revision", required=True)
    parser.add_argument("--output", type=Path, default=Path("quality-task-retrieval.json"))
    parser.add_argument("--validate-only", action="store_true", help="Verify the source and fixture without Ollama.")
    args = parser.parse_args()
    if args.validate_only:
        commit, source_hash, _, records = load_baseline(args.before_report, args.baseline_revision)
        print(f"Verified baseline {commit} ({source_hash}), {len(records)} records.")
    else:
        evaluate(args.output, before_path=args.before_report, revision=args.baseline_revision)
