import json
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))

from isolation_support import TestTemporaryDirectory, install_guards

install_guards()

import experience
import permissions
from tools import search_experience


class ExperienceSearchTests(unittest.TestCase):
    def setUp(self):
        directory = TestTemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.directory = Path(directory.name)
        self.store = experience.ExperienceStore(self.directory / "history.db")
        self.older = self.store.create_episode()
        self.newer = self.store.create_episode()
        self.current = self.store.create_episode()
        for module, name, value in (
            (experience, "_STORE", self.store),
            (experience, "_CURRENT_EPISODE_ID", self.current),
            (permissions, "MODE", "MEMORY_ASSISTANT"),
        ):
            patcher = patch.object(module, name, value)
            patcher.start()
            self.addCleanup(patcher.stop)

    def add(self, episode, event_type, actor, content, *, day="2026-11-26",
            event_class="observed", metadata=None, turn_id="turn_fixture"):
        timestamp = day + "T12:00:00+00:00"
        with patch.object(experience, "_now", return_value=timestamp):
            return self.store.append_event(episode_id=episode, turn_id=turn_id,
                                           event_class=event_class, event_type=event_type,
                                           actor=actor, content=content, metadata=metadata)

    def lookup(self, query, **filters):
        return json.loads(search_experience(query, **filters))

    def test_prior_sessions_keep_the_original_speaker_and_event_ids(self):
        user = self.add(self.older, "user_message", "arda", "We discussed İzmir [north].")
        assistant = self.add(self.newer, "assistant_message", "aperture", "I mentioned İzmir [north].")
        self.add(self.current, "user_message", "arda", "Repeat İzmir [north].")
        self.add(self.older, "user_message", "arda", "Derived İzmir [north].", event_class="derived")
        self.add(self.newer, "assistant_message", "arda", "Misattributed İzmir [north].")
        self.add(self.newer, "summary", "tool", "Summary İzmir [north].")

        response = self.lookup("izmir [north]")
        self.assertEqual(response["status"], "ok")
        self.assertEqual([(item["event_id"], item["speaker"], item["episode_id"])
                          for item in response["matches"]],
                         [(assistant["id"], "aperture", self.newer), (user["id"], "user", self.older)])
        self.assertEqual(response["matches"][0]["snippet"], "I mentioned İzmir [north].")
        self.assertEqual(response["matches"][0]["turn_id"], assistant["turn_id"])
        self.assertEqual(response["matches"][0]["created_at"], assistant["created_at"])
        self.assertEqual(self.lookup("izmir", speaker="user")["matches"][0]["event_id"], user["id"])
        self.assertEqual(self.lookup("izmir", speaker="aperture")["matches"][0]["event_id"],
                         assistant["id"])
        self.assertEqual(self.lookup("izmir", speaker="tool")["status"], "no_results")

    def test_date_and_episode_limits_are_inclusive_and_combined(self):
        first = self.add(self.older, "user_message", "arda", "marker", day="2026-11-24")
        second = self.add(self.newer, "user_message", "arda", "marker", day="2026-11-25")
        self.add(self.newer, "user_message", "arda", "marker", day="2026-11-26")
        self.add(self.current, "user_message", "arda", "marker", day="2026-11-25")

        response = self.lookup("marker", date_from="2026-11-24", date_to="2026-11-25")
        self.assertEqual([item["event_id"] for item in response["matches"]], [second["id"], first["id"]])
        response = self.lookup("marker", episode_id=self.newer, date_to="2026-11-25")
        self.assertEqual([item["event_id"] for item in response["matches"]], [second["id"]])
        self.assertEqual(self.lookup("marker", episode_id=self.current)["status"], "no_results")

    def test_newest_five_snippets_include_the_literal_match(self):
        events = [self.add(self.older, "user_message", "arda", "a" * 700 + "[p%_x]" + "b" * 700)
                  for _ in range(7)]
        response = self.lookup("[P%_X]")
        self.assertEqual([item["event_id"] for item in response["matches"]],
                         [event["id"] for event in reversed(events[-5:])])
        for item in response["matches"]:
            self.assertTrue(item["snippet_truncated"])
            self.assertEqual(len(item["snippet"]), 400)
            self.assertIn("[p%_x]", item["snippet"])

    def test_tool_metadata_respects_profile_and_never_replays_tool_payload(self):
        workspace = self.directory / "workspace"
        workspace.mkdir()
        with patch.object(permissions, "WORKSPACE", workspace):
            allowed_call = self.add(self.older, "tool_call", "aperture", "read_source", metadata={
                "tool_name": "read_source", "arguments": {"root": str(workspace), "path": "private-argument"}})
            allowed_result = self.add(self.older, "tool_result", "tool", "private-result", metadata={
                "tool_name": "read_source", "status": "error"})
            unanswered = self.add(self.older, "tool_call", "aperture", "read_source", metadata={
                "tool_name": "read_source", "arguments": {"root": str(workspace)}})
            self.add(self.older, "tool_call", "aperture", "read_source", metadata={
                "tool_name": "read_source", "arguments": {"root": str(self.directory)}})
            self.add(self.older, "tool_result", "tool", "private-outside-result", metadata={
                "tool_name": "read_source", "status": "ok"})
            for name in ("run_terminal", "search_memory", "search_experience"):
                self.add(self.older, "tool_call", "aperture", name, metadata={"tool_name": name})
                self.add(self.older, "tool_result", "tool", "private-recalled-payload", metadata={
                    "tool_name": name, "status": "ok"})

            with patch.object(permissions, "ask", side_effect=AssertionError("Unexpected approval")):
                matches = self.lookup("read_source", speaker="tool")["matches"]
                self.assertEqual([(item["event_id"], item["speaker"], item["tool_status"])
                                  for item in matches], [(unanswered["id"], "aperture", None),
                                  (allowed_result["id"], "tool", "error"), (allowed_call["id"], "aperture", None)])
                self.assertEqual(self.lookup("run_terminal")["status"], "no_results")
                with patch.object(permissions, "MODE", "AUTONOMOUS"):
                    self.assertEqual(self.lookup("run_terminal", speaker="tool")["status"], "ok")
                    self.assertEqual(self.lookup("search_memory", speaker="tool")["status"], "no_results")
                    self.assertEqual(self.lookup("search_experience", speaker="tool")["status"], "no_results")
                    self.assertEqual(self.lookup("private", speaker="tool")["status"], "no_results")

    def test_unsupported_and_missing_history_are_distinct_and_do_not_create_state(self):
        for filters in ({"speaker": "unknown"}, {"date_from": "2026-11-31"},
                        {"date_from": "2026-11-25", "date_to": "2026-11-24"}, {"episode_id": 7}):
            with self.subTest(filters=filters):
                self.assertEqual(self.lookup("topic", **filters)["status"], "unsupported")
        self.assertEqual(self.lookup(" ")["status"], "unsupported")
        self.assertEqual(self.lookup("unmatched")["status"], "no_results")
        missing_path = self.directory / "absent" / "experience.db"
        with patch.object(experience, "_STORE", None), patch.object(experience, "_CURRENT_EPISODE_ID", None), \
                patch.object(experience, "DB_PATH", missing_path):
            self.assertEqual(self.lookup("topic")["status"], "no_results")
            self.assertIsNone(experience.get_current_episode_id(create_if_missing=False))
            self.assertFalse(missing_path.parent.exists())

    def test_explicit_tool_result_link_survives_interleaving_and_keeps_permissions(self):
        with TestTemporaryDirectory() as workspace, patch.object(permissions, "WORKSPACE", Path(workspace)):
            call = self.add(self.older, "tool_call", "aperture", "read_source", metadata={
                "tool_name": "read_source", "arguments": {"root": workspace}})
            self.add(self.newer, "user_message", "arda", "Other episode")
            result = self.add(self.older, "tool_result", "tool", "Source text", metadata={
                "tool_name": "read_source", "status": "ok", "call_event_id": call["id"]})
            self.assertEqual([item["event_id"] for item in self.lookup("read_source [ok]")["matches"]],
                             [result["id"]])

            outside = self.add(self.older, "tool_call", "aperture", "read_source", metadata={
                "tool_name": "read_source", "arguments": {"root": str(self.directory)}})
            for link in (None, [], "wrong-id", outside["id"]):
                self.add(self.older, "tool_call", "aperture", "read_source", metadata={
                    "tool_name": "read_source", "arguments": {"root": workspace}})
                self.add(self.older, "tool_result", "tool", "Source text", metadata={
                    "tool_name": "read_source", "status": "ok", "call_event_id": link})
            self.assertEqual([item["event_id"] for item in self.lookup("read_source [ok]")["matches"]],
                             [result["id"]])

    def test_recent_tool_observations_use_the_explicit_call_id(self):
        call = experience.record_tool_call("turn_read", tool_name="read_source")
        self.add(self.newer, "user_message", "arda", "Other episode")
        result = experience.record_tool_result("turn_read", tool_name="read_source",
                                               result="Source text", call_event_id=call["id"])
        experience.record_tool_call("turn_read", tool_name="read_source")
        experience.record_tool_result("turn_read", tool_name="read_source",
                                      result="Mismatched source", call_event_id="wrong-id")

        self.assertEqual(self.store.events_by_ids([result["id"]])[0]["metadata"]["call_event_id"], call["id"])
        self.assertEqual([item["result_event_id"] for item in experience.recent_tool_observations()],
                         [result["id"]])

    def test_cold_search_reads_existing_history_without_initializing_or_writing_it(self):
        event = self.add(self.older, "user_message", "arda", "A cold history marker.")
        before = self.store.db_path.read_bytes()
        with patch.object(experience, "_STORE", None), patch.object(experience, "_CURRENT_EPISODE_ID", None), \
                patch.object(experience, "DB_PATH", self.store.db_path):
            self.assertEqual(self.lookup("cold history")["matches"][0]["event_id"], event["id"])
            self.assertIsNone(experience._STORE)
            self.assertIsNone(experience.get_current_episode_id(create_if_missing=False))
        self.assertEqual(self.store.db_path.read_bytes(), before)

    def test_database_disappearing_during_search_does_not_recreate_it(self):
        find = self.store.find_observed_experience

        def lose_database(**filters):
            self.store.db_path.unlink()
            return find(**filters)

        with patch.object(self.store, "find_observed_experience", side_effect=lose_database):
            self.assertEqual(self.lookup("topic")["status"], "unsupported")
        self.assertFalse(self.store.db_path.exists())

    def test_lookup_results_do_not_enter_current_recall(self):
        experience.record_tool_call("turn_search", tool_name="search_experience", arguments={"query": "topic"})
        experience.record_tool_result("turn_search", tool_name="search_experience", result="old snippet")
        self.assertNotIn("old snippet", experience.recall_recent_activity())
        self.assertEqual(experience.recent_tool_observations(), [])


if __name__ == "__main__":
    unittest.main()
