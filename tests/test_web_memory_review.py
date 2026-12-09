"""Exercise approval and stale proposal display through the real web runtime."""
from pathlib import Path
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient
from isolation_support import TestTemporaryDirectory

import experience
import memory
from web_api import create_app
from web_runtime import WebRuntime


ORIGIN = "http://127.0.0.1:8765"


class WebMemoryReviewTests(unittest.TestCase):
    def setUp(self):
        root = Path(self.enterContext(TestTemporaryDirectory()))
        self.memories = memory.MemoryStore(root / "memory.db")
        events = experience.ExperienceStore(root / "experience.db")
        self.enterContext(patch.object(memory, "_STORE", self.memories))
        self.enterContext(patch.object(experience, "_STORE", events))
        self.enterContext(patch.object(experience, "_CURRENT_EPISODE_ID", None))
        app = create_app(memory_db=self.memories.db_path, experience_db=events.db_path,
                         goals_db=root / "goals.db", evaluation_dir=root / "evaluations",
                         dist=root / "dist", runtime=WebRuntime(), probe=lambda: {"status": "unavailable"})
        self.client = self.enterContext(TestClient(app, base_url=ORIGIN))
        self.auth = {"Origin": ORIGIN, "X-Aperture-Token": self.client.get("/api/bootstrap").json()["token"]}

    def queue(self, *, target=None):
        experience.start_episode()
        turn = experience.start_turn("I prefer morning tea on weekdays.")
        event, = experience.get_turn_events(turn)
        proposal = self.memories.create_pending_user_memory(
            content="I prefer morning tea.", category="preference", importance=3,
            evidence_event_ids=[event["id"]], supersedes_memory_id=target)
        experience.end_episode()
        return '/api/proposals/' + proposal['id'], event

    def test_edit_approval_exposes_original_wording_approved_wording_and_source(self):
        path, source = self.queue()
        updated = "I prefer morning tea on weekdays."
        post = lambda body: self.client.post(path + "/decision", json=body, headers=self.auth)
        self.assertEqual(post({"action": "reject", "edited_content": updated}).status_code, 422)
        self.assertEqual(post({"action": "approve", "edited_content": " "}).status_code, 422)
        self.assertEqual(post({"action": "approve", "edited_content": updated}).status_code, 200)
        self.assertEqual(post({"action": "approve", "edited_content": updated}).status_code, 200)
        self.assertEqual(post({"action": "approve", "edited_content": "Other wording."}).status_code, 409)
        self.assertEqual(post({"action": "approve"}).status_code, 409)
        detail = self.client.get(path).json()
        self.assertEqual(detail["proposal"]["content"], "I prefer morning tea.")
        self.assertEqual(detail["proposal"]["approved_content"], updated)
        self.assertEqual(detail["result"]["content"], updated)
        self.assertEqual([source["id"]], [event["id"] for event in detail["sources"]])
        self.assertEqual(detail["decision"]["event_type"], "user_command")

    def test_duplicate_wording_can_be_edited_and_approved(self):
        path, _ = self.queue()
        self.memories.remember("I prefer morning tea.", subject="user", category="preference")
        detail = self.client.get(path).json()
        self.assertIn("equivalent", detail["stale_reason"])
        self.assertTrue(detail["can_edit"])
        approve = lambda body: self.client.post(path + "/decision", json=body, headers=self.auth)
        self.assertEqual(approve({"action": "approve"}).status_code, 409)
        self.assertEqual(approve({"action": "approve", "edited_content": "I prefer morning tea on weekdays."}).status_code, 200)

    def test_retries_with_same_wording_keep_an_original_approval(self):
        path, _ = self.queue()
        approve = lambda body: self.client.post(path + "/decision", json=body, headers=self.auth)
        self.assertEqual(approve({"action": "approve"}).status_code, 200)
        self.assertEqual(approve({"action": "approve"}).status_code, 200)
        self.assertEqual(approve({"action": "approve", "edited_content": "I prefer morning tea."}).status_code, 200)

    def test_stale_target_is_explained_and_can_be_dismissed(self):
        old = self.memories.remember("I prefer evening tea.", subject="user", category="preference")
        path, _ = self.queue(target=old["id"])
        self.assertIsNone(self.client.get(path).json()["stale_reason"])
        self.memories.forget(old["id"])
        detail = self.client.get(path).json()
        self.assertIn("target changed", detail["stale_reason"])
        self.assertFalse(detail["can_edit"])
        self.assertEqual(self.client.post(path + "/decision",
                                         json={"action": "reject"}, headers=self.auth).status_code, 200)
        self.assertEqual(self.client.get(path).json()["proposal"]["status"], "rejected")
