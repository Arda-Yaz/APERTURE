"""Exercise the episode timeline against an isolated experience database."""

from pathlib import Path
import unittest

from fastapi.testclient import TestClient

from experience import ExperienceStore
from isolation_support import TestTemporaryDirectory
from web_api import create_app
from web_runtime import WebRuntime


class WebEpisodeFilterTests(unittest.TestCase):
    def test_event_class_limits_and_counts_matching_events_before_pagination(self):
        directory = Path(self.enterContext(TestTemporaryDirectory()))
        experience_db = directory / "experience.db"
        store = ExperienceStore(experience_db)
        episode = store.create_episode()
        other_episode = store.create_episode()

        def append(classification, index, episode_id=episode):
            return store.append_event(episode_id=episode_id, event_class=classification,
                                      event_type="timeline_fixture", content=str(index))["id"]

        earlier_ids = [append("system", index) for index in range(50)]
        observed_ids = [append("observed", index) for index in range(51)]
        append("observed", 51, episode_id=other_episode)

        app = create_app(experience_db=experience_db, memory_db=directory / "memory.db",
                         goals_db=directory / "goals.db", evaluation_dir=directory / "reports",
                         dist=directory / "dist", runtime=WebRuntime(),
                         probe=lambda: {"status": "unavailable"})
        client = self.enterContext(TestClient(app, base_url="http://127.0.0.1:8765"))
        path = f"/api/episodes/{episode}"

        for filters, expected_ids, total in (
            ({"limit": 50}, earlier_ids, 101),
            ({"event_class": "observed", "limit": 50}, observed_ids[:50], 51),
            ({"event_class": "observed", "limit": 50, "offset": 50}, observed_ids[50:], 51),
            ({"event_class": "derived", "limit": 50}, [], 0),
        ):
            with self.subTest(filters=filters):
                response = client.get(path, params=filters)
                self.assertEqual(response.status_code, 200)
                content = response.json()
                self.assertEqual(content["total"], total)
                self.assertEqual([record["id"] for record in content["events"]], expected_ids)

        self.assertEqual(client.get(path, params={"event_class": "other"}).status_code, 422)
        linked = client.get(f"/api/events/{observed_ids[-1]}")
        self.assertEqual(linked.status_code, 200)
        self.assertEqual(linked.json()["episode_id"], episode)
