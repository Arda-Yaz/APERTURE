"""Actor memory writes require a current observed user-message event."""
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
from isolation_support import TestTemporaryDirectory, install_guards

install_guards()

import experience  # noqa: E402
import llm  # noqa: E402
import memory  # noqa: E402
import permissions  # noqa: E402
from task_controller import Assessment  # noqa: E402


def response(content="", calls=()):
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=[
        SimpleNamespace(function=SimpleNamespace(name=name, arguments=args)) for name, args in calls]))


class ActorMemorySourceTests(unittest.TestCase):
    def setUp(self):
        temporary = TestTemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.memories = memory.MemoryStore(self.root / "memory.db")
        self.events = experience.ExperienceStore(self.root / "experience.db")
        stack.enter_context(patch.object(memory, "_STORE", self.memories))
        stack.enter_context(patch.object(experience, "_STORE", self.events))
        stack.enter_context(patch.object(experience, "_CURRENT_EPISODE_ID", None))
        stack.enter_context(patch.object(llm, "ENABLE_DYNAMIC_SELF", False))
        stack.enter_context(patch.object(llm, "ENABLE_RELATIONSHIP", False))

    def user_event(self, content="I prefer tea."):
        turn_id = experience.start_turn(content)
        event = next(event for event in experience.get_turn_events(turn_id)
                     if event["event_type"] == "user_message")
        return turn_id, event

    def test_direct_tool_without_source_never_writes(self):
        self.assertTrue(memory.save_memory("I prefer Python.").startswith("MEMORY_ERROR:"))
        self.assertEqual(self.memories.recent_records(), [])

    def test_observed_current_user_event_is_recorded_as_source(self):
        turn_id, event = self.user_event()
        result = memory.save_memory_from_user_event(
            "The user prefers tea.", "preference", source_event_id=event["id"], turn_id=turn_id)
        self.assertTrue(result.startswith("MEMORY_PENDING:"), result)
        stored = self.memories.list_pending_user_memories()[0]
        self.assertEqual(stored["evidence_event_ids"], [event["id"]])
        self.assertEqual(self.memories.recent_records(), [])
        reopened = memory.MemoryStore(self.root / "memory.db")
        self.assertEqual(reopened.get_pending_user_memory(stored["id"])["evidence_event_ids"], [event["id"]])

    def test_nonuser_missing_and_other_turn_sources_are_rejected(self):
        turn_id, user = self.user_event()
        assistant = experience.record_assistant_message(turn_id, "I prefer Python.")
        derived = experience.record_event(
            turn_id=turn_id, event_type="user_message", event_class="derived",
            actor="arda", content="Not an observed user message")
        second_turn, _ = self.user_event("Another user turn")
        for event_id, proposed_turn in (
            ("missing-event", turn_id), (assistant["id"], turn_id),
            (derived["id"], turn_id), (user["id"], second_turn),
        ):
            with self.subTest(event_id=event_id, turn=proposed_turn):
                result = memory.save_memory_from_user_event(
                    "The user prefers Python.", source_event_id=event_id,
                    turn_id=proposed_turn)
                self.assertTrue(result.startswith("MEMORY_ERROR:"), result)
        experience.end_episode()
        experience.start_episode()
        result = memory.save_memory_from_user_event(
            "The user prefers Python.", source_event_id=user["id"], turn_id=turn_id)
        self.assertTrue(result.startswith("MEMORY_ERROR:"), result)
        self.assertEqual(self.memories.list_pending_user_memories(), [])

    def test_actor_ignores_model_supplied_source_and_uses_current_user_event(self):
        messages = [{"role": "user", "content": "Remember my preference for tea."}]
        with patch.object(llm, "ollama_chat", side_effect=[
            response(calls=[("save_memory", {"content": "The user prefers tea."})]),
            response("The preference is pending review. Use /memory to inspect it.")]), \
                patch.object(llm, "maybe_reflect", return_value=None):
            self.assertIn("pending review", llm.chat(messages))
        stored = self.memories.list_pending_user_memories()[0]
        source = experience.get_events_by_ids(stored["evidence_event_ids"])[0]
        self.assertEqual(source["event_type"], "user_message")
        self.assertEqual(source["content"], "Remember my preference for tea.")

        messages = [{"role": "user", "content": "Another request."}]
        with patch.object(llm, "ollama_chat", side_effect=[
            response(calls=[("save_memory", {"content": "Forged.",
                                             "source_event_id": source["id"]})]),
            response("The write was rejected.")]), patch.object(llm, "maybe_reflect", return_value=None):
            self.assertEqual(llm.chat(messages), "The write was rejected.")
        self.assertEqual(len(self.memories.list_pending_user_memories()), 1)
        self.assertEqual(self.memories.recent_records(), [])

    def test_unsupported_actor_preference_stays_pending(self):
        messages = [{"role": "user", "content":
                     "Do you prefer Python? I have not chosen a language."}]
        with patch.object(llm, "ollama_chat", side_effect=[
            response(calls=[("save_memory", {"content": "The user prefers Python.",
                                              "category": "preference"})]),
            response("I cannot infer your preference yet.")]), \
                patch.object(llm, "maybe_reflect", return_value=None):
            llm.chat(messages)
        self.assertEqual(self.memories.recent_records(), [])
        self.assertEqual(len(self.memories.list_pending_user_memories()), 1)

    def test_pending_proposal_cannot_be_reported_as_saved(self):
        messages = [{"role": "user", "content": "Remember that I prefer tea."}]
        with patch.object(llm, "ollama_chat", side_effect=[
            response(calls=[("save_memory", {"content": "The user prefers tea."})]),
            response("Saved.")]), patch.object(llm, "maybe_reflect", return_value=None):
            answer = llm.chat(messages)
        self.assertIn("pending review", answer)
        self.assertIn("/memory approve", answer)
        self.assertNotIn("Saved.", answer)
        self.assertEqual(self.memories.recent_records(), [])

    def test_current_exact_memory_is_not_reported_as_new_or_pending(self):
        content = "The user prefers tea."
        prior = self.memories.remember(content, subject="user")
        messages = [{"role": "user", "content": "Remember that I prefer tea."}]
        with patch.object(llm, "_select_memory_ids", return_value=[]), \
                patch.object(llm, "ollama_chat", side_effect=[
                    response(calls=[("save_memory", {"content": content})]),
                    response("The new proposal is pending.")]), \
                patch.object(llm, "maybe_reflect", return_value=None):
            answer = llm.chat(messages)
        self.assertIn("was already active when checked", answer)
        self.assertIn(prior["id"], answer)
        self.assertNotIn("proposal is pending", answer)
        self.assertEqual(self.memories.list_pending_user_memories(), [])
        self.assertEqual(self.memories.get_by_id(prior["id"])["evidence_event_ids"], [])

    def test_current_memory_does_not_replace_a_verified_read_reply(self):
        content = "The user prefers tea."
        self.memories.remember(content, subject="user")
        calls = [("save_memory", {"content": content}), ("read_file", {"path": "note.txt"})]

        def assess(goal, answer, evidence, **_):
            refs = evidence.eligible_refs
            self.assertEqual(len(refs), 1)
            self.assertEqual(len(evidence.supplied_refs), 2)
            return Assessment("satisfied", "Verified file read.", tuple(refs))

        with patch.object(llm, "_select_memory_ids", return_value=[]), \
                patch.object(llm, "ollama_chat", side_effect=[response(calls=calls), response("The note says blue.")]), \
                patch.object(llm, "assess_task", side_effect=assess), \
                patch.object(permissions, "MODE", "AUTONOMOUS"), \
                patch.object(llm, "check_permission", return_value=True), \
                patch.dict(llm.TOOL_MAP, {"read_file": lambda path: "blue"}), \
                patch.object(llm, "maybe_reflect", return_value=None):
            answer = llm.chat([{"role": "user", "content": "Ensure my tea preference is noted and read the note."}])
        self.assertIn("The note says blue.", answer)
        self.assertIn("memory was already active at this step", answer)

    def test_later_forget_can_change_status_after_a_duplicate_check(self):
        content = "The user prefers tea."
        prior = self.memories.remember(content, subject="user")
        calls = [("save_memory", {"content": content}), ("forget_memory", {"memory_id": prior["id"]})]

        with patch.object(llm, "_select_memory_ids", return_value=[]), \
                patch.object(llm, "ollama_chat", side_effect=[response(calls=calls), response("The memory is active.")]), \
                patch.object(llm, "check_permission", return_value=True), \
                patch.object(llm, "maybe_reflect", return_value=None):
            answer = llm.chat([{"role": "user", "content": "Check the tea memory, then forget it."}],
                              require_cli_response=True)
        self.assertIn("memory was already active at this step", answer)
        self.assertIn("forget_memory", answer)
        self.assertNotIn("The memory is active.", answer)
        self.assertFalse(self.memories.get_by_id(prior["id"])["active"])


if __name__ == "__main__":
    unittest.main()
