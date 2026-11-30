from contextlib import closing
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import sys
import tkinter as tk
import unittest

from isolation_support import expected_violation, install_guards, TestTemporaryDirectory

install_guards()
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.memory_panel import MemoryPanel
from app.memory_panel_data import PanelData, ReadOnlyDatabase, historical_search_matches, load_evaluation
from app.memory_panel_demo import create_demo_files


class MemoryPanelTests(unittest.TestCase):
    def setUp(self):
        directory = TestTemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.memory_db, self.experience_db = create_demo_files(self.directory)

    def test_traces_distinguish_unavailable_and_empty_from_supplied_evidence(self):
        panel = PanelData(self.memory_db, self.experience_db)
        self.assertEqual([session["id"] for session in panel.sessions], ["session-new", "session-old"])
        _, old_replies = panel.turn("session-old", "turn-no-trace")
        self.assertIsNone(old_replies[0][1])
        _, empty_replies = panel.turn("session-new", "turn-new")
        self.assertEqual(empty_replies[0][1]["context_memory"], [])
        self.assertEqual(empty_replies[0][1]["historical_event_ids"], [])
        _, recall_replies = panel.turn("session-new", "turn-recall")
        reply, trace = recall_replies[0]
        self.assertEqual(reply["event_class"], "observed")
        self.assertEqual(trace["assistant_event_id"], reply["id"])
        self.assertEqual(trace["historical_event_ids"], ["source-old", "source-tool"])
        self.assertEqual(trace["context_memory"][0]["evidence_event_ids"], ["source-old"])
        self.assertTrue(trace["context_memory"][0]["active"])
        self.assertEqual(panel.current_status("memory-old"), "superseded")

    def test_historical_excerpts_require_the_linked_search_result_before_the_reply(self):
        panel = PanelData(self.memory_db, self.experience_db)
        events, [(reply, trace)] = panel.turn("session-new", "turn-recall")
        matches = historical_search_matches(events, reply["id"], trace)
        result_id, match = matches["source-tool"][0]
        self.assertEqual(result_id, "result-recall")
        self.assertEqual(match["snippet"], "read_source [ok]")
        self.assertEqual(match["tool_status"], "ok")
        result = next(event for event in events if event["id"] == result_id)
        self.assertEqual(historical_search_matches([reply, result], reply["id"], trace), {})
        wrong_tool = dict(result, metadata={"tool_name": "read_source", "status": "ok"})
        self.assertEqual(historical_search_matches([wrong_tool, reply], reply["id"], trace), {})
        self.assertEqual(historical_search_matches(events, reply["id"], dict(trace, historical_details=None)), {})

    def test_lineage_approval_and_resolved_provenance_derive_from_records(self):
        with closing(sqlite3.connect(self.memory_db)) as db, db:
            db.execute("UPDATE memories SET evidence_event_ids_json = ? WHERE id = ?",
                       ('["source-old", "missing-event", "source-old"]', "memory-old"))
        panel = PanelData(self.memory_db, self.experience_db)
        self.assertEqual(panel.health()["provenance"], {
            "records_with_sources": 2, "fully_resolved_records": 1, "total_records": 3,
            "resolved_links": 2, "total_links": 3,
        })
        self.assertEqual(panel.successors["memory-old"], ["memory-new"])
        self.assertEqual(panel.memories["memory-new"]["supersedes_memory_id"], "memory-old")
        self.assertEqual(panel.current_status("memory-forgotten"), "forgotten")
        self.assertEqual(panel.current_status("deleted"), "missing")
        self.assertEqual(panel.approval_events("memory-old"), [])
        self.assertEqual(panel.approval_events("memory-new")[0][1]["id"], "approval-event")
        self.assertIn("pazar akşamları", panel.proposals_by_id["proposal-waiting"]["content"])
        self.assertEqual(panel.proposals_by_id["proposal-waiting"]["status"], "pending")
        self.assertNotIn("proposal-waiting", panel.memories)

        with closing(sqlite3.connect(self.experience_db)) as db, db:
            db.execute("UPDATE events SET event_class = 'derived' WHERE id = 'approval-event'")
        self.assertIsNone(panel.approval_events("memory-new")[0][1])
        with closing(sqlite3.connect(self.memory_db)) as db, db:
            db.execute("UPDATE pending_user_memories SET decision_event_id = NULL")
        self.assertEqual(PanelData(self.memory_db, self.experience_db).approval_events("memory-new"), [])

    def test_old_and_missing_databases_can_be_opened_without_creation_or_migration(self):
        missing = self.directory / "absent.db"
        panel = PanelData(missing, missing)
        self.assertFalse(missing.exists())
        self.assertIsNone(panel.health()["total"])
        self.assertIsNone(panel.sessions)
        self.assertEqual(panel.current_status("a"), "unavailable")

        legacy = self.directory / "old.db"
        with closing(sqlite3.connect(legacy)) as db, db:
            db.executescript("""
                CREATE TABLE memories (id TEXT, content TEXT);
                INSERT INTO memories VALUES ('a', 'Bir kayıt');
                CREATE TABLE events (id TEXT, episode_id TEXT, turn_id TEXT, event_type TEXT, content TEXT);
                INSERT INTO events VALUES ('e1', 's1', 't1', 'user_message', 'Bir mesaj');
                INSERT INTO events VALUES ('e2', 's1', 't1', 'assistant_message', 'Bir yanıt');
            """)
        original = legacy.read_bytes()
        panel = PanelData(legacy, legacy)
        self.assertEqual(panel.sessions, [{"id": "s1", "started_at": None}])
        self.assertEqual(panel.turns("s1")[0]["turn_id"], "t1")
        self.assertIsNone(panel.turn("s1", "t1")[1][0][1])
        self.assertEqual(panel.current_status("a"), "unknown")
        self.assertIsNone(panel.health()["provenance"])
        self.assertIsNone(panel.health()["proposals"])
        self.assertEqual(legacy.read_bytes(), original)

    def test_rejection_event_requires_a_recorded_observed_command_for_this_proposal(self):
        panel = PanelData(self.memory_db, self.experience_db)
        rejected = panel.proposals_by_id["proposal-rejected"]
        self.assertEqual(rejected["status"], "rejected")
        self.assertIsNone(rejected["resulting_memory_id"])
        self.assertEqual(panel.decision_event(rejected)["id"], "rejection-event")
        self.assertIsNone(panel.decision_event(panel.proposals_by_id["proposal-waiting"]))
        self.assertIsNone(panel.decision_event(dict(rejected, id="a-different-proposal")))
        self.assertIsNone(panel.decision_event(dict(rejected, status="approved")))
        with closing(sqlite3.connect(self.experience_db)) as db, db:
            db.execute("DELETE FROM events WHERE id = 'rejection-event'")
        self.assertIsNone(panel.decision_event(rejected))

    def test_read_only_uri_and_guard_reject_writes_other_modes_and_aliases(self):
        adapter = ReadOnlyDatabase(self.memory_db)
        with closing(adapter.connect()) as db:
            self.assertEqual(db.execute("PRAGMA query_only").fetchone()[0], 1)
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                db.execute("DELETE FROM memories")
            db.execute("PRAGMA query_only = OFF")
            with self.assertRaisesRegex(sqlite3.OperationalError, "readonly"):
                db.execute("DELETE FROM memories")

        base = self.memory_db.resolve().as_uri()
        reversed_encoded_name = base.replace("demo-memory", "%64emo-memory")
        forbidden_uris = (f"{base}?mode=rw", f"{base}?mode=ro&cache=shared",
                          f"{base}?mode=ro#x", f"{reversed_encoded_name}?mode=ro",
                          f"{self.directory.resolve().as_uri()}/child/../{self.memory_db.name}?mode=ro",
                          f"{self.directory.parent.resolve().as_uri()}/outside.db?mode=ro")
        for uri in forbidden_uris:
            with self.subTest(uri=uri), expected_violation(), self.assertRaises(AssertionError):
                sqlite3.connect(uri, uri=True)

    def test_report_returns_only_grouped_numeric_metrics_and_a_labeled_date(self):
        report = self.directory / "report.json"
        report.write_text(json.dumps({
            "date": "2026-01-04T11:00:00Z", "model": "never printed",
            "groups": {"evaluation": {"semantic": {
                "metrics": {"coverage": 0.6, "samples": 2, "note": "never printed"},
                "results": [{"private_response": "never printed"}],
            }}},
            "results": [{"score": 8}], "raw_number": 12,
        }), encoding="utf-8")
        date_kind, date, metrics = load_evaluation(report)
        self.assertEqual(date_kind, "Report date")
        self.assertEqual(date, datetime(2026, 1, 4, 11, tzinfo=timezone.utc))
        self.assertEqual(metrics, [("Groups · evaluation · semantic", "Coverage · 0.6\nSample count · 2")])
        report.write_text('{"aggregates": {"lexical": {"samples": 7}}}', encoding="utf-8")
        date_kind, _, metrics = load_evaluation(report)
        self.assertEqual(date_kind, "File modification date")
        self.assertEqual(metrics, [("Aggregates · lexical", "Sample count · 7")])

    def test_retrieval_report_shows_modes_and_per_group_denominators(self):
        path = self.directory / "retrieval.json"
        scored = {
            "candidate_gold_coverage": {"rate": .9, "denominator": 10, "numerator": 9},
            "recall_at_5": {"rate": .725, "denominator": 4, "numerator": 2.9},
            "no_answer_false_positive_rate": {"rate": .25, "denominator": 4, "numerator": 1},
            "selector_cost": {"total_seconds": 10},
        }
        empty = {"no_answer_false_positive_rate": {"rate": None, "denominator": 0, "numerator": 0}}
        report = {"actor_selector_mode": "gold_id_mock", "candidate_policy": "diverse",
                  "generated_at": "2026-01-04T12:00:00Z",
                  "groups": {"depth_followup": {"actor_selector": {"metrics": scored, "results": ["hidden"]},
                                                "actor_fallback": {"metrics": empty}}}}
        path.write_text(json.dumps(report), encoding="utf-8")
        date_source, date, blocks = load_evaluation(path)
        sections = dict(blocks)
        self.assertEqual(date_source, "Report date")
        self.assertEqual(date.hour, 12)
        self.assertEqual(sections["Evaluation scope"], "Memory retrieval")
        self.assertEqual(sections["Candidate policy"], "Diversity experiment")
        selector = sections["Retrieval depth follow-up · Memory Selection"]
        self.assertIn("Expected-ID mock", selector)
        self.assertIn("Candidate coverage · 90% (10 queries with expected records)", selector)
        self.assertIn("Recall@5 · 72.5%", selector)
        self.assertIn("False positives on no-answer queries · 25% (1 / 4 queries)", selector)
        self.assertNotIn("selector_cost", selector)
        self.assertIn("No samples (0 queries)", sections["Retrieval depth follow-up · Lexical fallback"])

        report["actor_selector_mode"] = "live"
        report["candidate_policy"] = "baseline"
        path.write_text(json.dumps(report), encoding="utf-8")
        sections = dict(load_evaluation(path)[2])
        self.assertIn("Live local model selection", sections["Retrieval depth follow-up · Memory Selection"])
        self.assertEqual(sections["Candidate policy"], "Baseline policy")
        del report["actor_selector_mode"]
        path.write_text(json.dumps(report), encoding="utf-8")
        self.assertIn("Unavailable in report", dict(load_evaluation(path)[2])["Retrieval depth follow-up · Memory Selection"])

        path.write_text(json.dumps({"aggregates": {"mocked_selector_contract": {"held_out": {
            "macro_recall_at_5": scored["recall_at_5"],
        }}}}), encoding="utf-8")
        kind, _, blocks = load_evaluation(path)
        self.assertEqual(kind, "File modification date")
        self.assertIn("Expected-ID mock", dict(blocks)["Held-out examples · Memory Selection"])

    def test_withdrawn_tkinter_panel_traverses_demo_without_writing_databases(self):
        try:
            root = tk.Tk()
        except tk.TclError as error:
            self.skipTest(f"A Tk display is unavailable: {error}")
        root.withdraw()
        self.addCleanup(root.destroy)
        before = self.memory_db.read_bytes(), self.experience_db.read_bytes()
        panel = MemoryPanel(root, self.memory_db, self.experience_db)
        root.update()

        def body(page):
            return page.detail.text.get("1.0", "end")

        self.assertIn("At response time · Active", body(panel.talk))
        self.assertIn("Current · Superseded", body(panel.talk))
        self.assertIn("Records supplied to APERTURE for this turn", body(panel.talk))
        self.assertIn("Observed Event", body(panel.talk))
        self.assertIn("Derived Trace", body(panel.talk))
        marker = "İncelenen notun ham içeriği burada kayıtlı."
        self.assertIn("read_source [ok]", body(panel.talk))
        self.assertIn("Recorded tool status · Succeeded", body(panel.talk))
        self.assertNotIn(marker, body(panel.talk))
        panel.talk.detail.choice.set("Open original event · source-tool")
        panel.talk.detail.button.invoke()
        root.update()
        original = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
        self.assertEqual(original.title(), "Original Event · Tool Result")
        original_text = next(child.text for child in original.winfo_children() if hasattr(child, "text"))
        self.assertIn(marker, original_text.get("1.0", "end"))
        original.destroy()
        panel.talk.detail.choice.set("Open memory · memory-old")
        panel.talk.detail.button.invoke()
        root.update()
        self.assertIn("Replacement record", body(panel.memory))
        panel.memory.detail.choice.set("Replacement record · memory-new")
        panel.memory.detail.button.invoke()
        root.update()
        self.assertIn("Recorded user approval", body(panel.memory))

        panel.memory.detail.choice.set("Open source conversation · source-new")
        panel.memory.detail.button.invoke()
        root.update()
        self.assertEqual(panel.tabs.select(), str(panel.talk))
        self.assertEqual(panel.talk.selected, "turn-new")
        self.assertIn("Artık odaklanmak için öğleden sonrayı tercih ediyorum.", body(panel.talk))
        self.assertIn("Trace recorded.", body(panel.talk))
        panel.sessions.current(1)
        panel.sessions.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertIn("No trace recorded for this response.", body(panel.talk))
        panel.tabs.select(panel.proposals)
        root.update()
        self.assertIn("Pending", body(panel.proposals))
        self.assertIn("pazar akşamları", body(panel.proposals))
        panel.proposals.select("proposal-rejected")
        root.update()
        self.assertIn("Recorded user rejection", body(panel.proposals))
        self.assertIn("/memory reject proposal-rejected", body(panel.proposals))
        panel.proposals.detail.choice.set("Open decision event · rejection-event")
        panel.proposals.detail.button.invoke()
        root.update()
        decision = next(child for child in root.winfo_children() if isinstance(child, tk.Toplevel))
        self.assertEqual(decision.title(), "User Command")
        decision.destroy()
        panel.refresh()
        self.assertEqual(before, (self.memory_db.read_bytes(), self.experience_db.read_bytes()))

        with closing(sqlite3.connect(self.experience_db)) as db, db:
            stored = db.execute("SELECT metadata_json FROM events WHERE id='trace-recall'").fetchone()[0]
            legacy = json.loads(stored)
            del legacy["historical_details"]
            db.execute("UPDATE events SET metadata_json=? WHERE id='trace-recall'", (json.dumps(legacy),))
        panel.refresh()
        panel.sessions.current(0)
        panel.sessions.event_generate("<<ComboboxSelected>>")
        root.update()
        self.assertIn("Supplied excerpt unavailable.", body(panel.talk))
        self.assertNotIn(marker, body(panel.talk))
        self.assertIn("Open original event · source-tool", panel.talk.detail.actions)


if __name__ == "__main__":
    unittest.main()
