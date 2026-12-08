"""Exercise the local API with isolated data and a controlled runtime transport."""

from contextlib import closing
import asyncio
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from isolation_support import TestTemporaryDirectory
from experience import ExperienceStore
from goals import GoalStore
from memory_panel_demo import create_demo_files
from web_api import create_app
from web_runtime import WebRuntime


ORIGIN = "http://127.0.0.1:8765"


class TestRuntime:
    def __init__(self):
        self.decisions = []
        self.started = []
        self.abandoned = []
        self.finish_stream = True
        self.stopped = False
        self.stop_requests = []

    def start(self, **run):
        self.started.append(run)
        return {"session_id": "opaque-session", "run_id": "run-1"}

    def events(self, session_id, run_id, after=0):
        if (session_id, run_id) != ("opaque-session", "run-1"):
            raise KeyError(run_id)
        events = [
            {"id": 1, "type": "permission", "data": {"permission_id": "p-1", "tool": "forget_memory"}},
        ]
        if (session_id, run_id) in self.stop_requests:
            events.append({"id": 2, "type": "stopped", "data": {}})
        elif self.finish_stream:
            events.append({"id": 2, "type": "completed", "data": {"answer": "Recorded"}})
        return [event for event in events if event["id"] > after]

    def abandon_permissions(self, session_id, run_id):
        self.abandoned.append((session_id, run_id))

    def permission_is_pending(self, session_id, run_id, permission_id):
        return permission_id == "p-1" and (session_id, run_id) not in self.abandoned

    def stop(self, session_id, run_id):
        self.events(session_id, run_id)
        self.stop_requests.append((session_id, run_id))

    def decide_permission(self, session_id, run_id, permission_id, allow):
        self.decisions.append((session_id, run_id, permission_id, allow))

    def decide_proposal(self, proposal_id, decision):
        if proposal_id == "stale":
            raise ValueError("The replacement target has changed.")
        self.decisions.append((proposal_id, decision))

    def shutdown(self):
        self.stopped = True


class WebApiTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(TestTemporaryDirectory()))
        self.runtime = TestRuntime()

    def client(self, *, fixtures=True):
        if fixtures:
            memory_db, experience_db = create_demo_files(self.directory)
        else:
            memory_db, experience_db = (self.directory / name for name in ("memory.db", "experience.db"))
        self.databases = memory_db, experience_db, self.directory / "goals.db"
        application = create_app(
            memory_db=memory_db, experience_db=experience_db, goals_db=self.databases[2],
            runtime=self.runtime, probe=lambda: {"status": "unavailable", "model": "test-model"},
            dist=self.directory / "dist", evaluation_dir=self.directory / "reports",
        )
        return self.enterContext(TestClient(application, base_url=ORIGIN))

    def auth(self, client):
        return {"Origin": ORIGIN, "X-Aperture-Token": client.get("/api/bootstrap").json()["token"]}

    def test_custom_stores_require_an_explicit_runtime(self):
        with self.assertRaisesRegex(ValueError, "explicitly configured runtime"):
            create_app(memory_db=self.directory / "fixture.db")

    def test_experience_search_reads_observations_from_injected_store(self):
        client = self.client(fixtures=False)
        store = ExperienceStore(self.databases[1])
        older = store.create_episode()
        current = store.create_episode()

        def add(episode, event_type, actor, content, day="2026-11-26", event_class="observed", metadata=None):
            with patch("experience._now", return_value=day + "T12:00:00+00:00"):
                return store.append_event(episode_id=episode, turn_id="turn_fixture", event_type=event_type,
                                          event_class=event_class, actor=actor, content=content, metadata=metadata)

        query = "[p%_x]"
        earlier = add(older, "user_message", "user", query, day="2026-11-25")
        latest = [add(current, "user_message", "user", query) for _ in range(6)]
        answer = add(current, "assistant_message", "aperture", query)
        add(current, "assistant_message", "aperture", query, event_class="derived")

        def lookup(q, **filters):
            response = client.get("/api/experience/search", params={"q": q, **filters})
            self.assertEqual(response.status_code, 200)
            return response.json()

        with patch("experience._CURRENT_EPISODE_ID", current):
            matches = lookup(query.upper())["matches"]
        self.assertEqual([match["event_id"] for match in matches],
                         [answer["id"], *(event["id"] for event in reversed(latest[-4:]))])
        self.assertEqual((matches[0]["episode_id"], matches[0]["turn_id"], matches[0]["speaker"]),
                         (current, "turn_fixture", "aperture"))
        self.assertEqual(matches[0]["snippet"], query)
        matches = lookup(query, speaker="user", episode_id=older, date_from="2026-11-25",
                         date_to="2026-11-25")["matches"]
        self.assertEqual([match["event_id"] for match in matches], [earlier["id"]])
        self.assertEqual(lookup(query, speaker="user", episode_id=older, date_from="2026-11-26")["status"],
                         "no_results")

        call = add(current, "tool_call", "aperture", "read_source", metadata={
            "tool_name": "read_source", "arguments": {"root": str(self.directory), "path": "private-argument"}})
        result = add(current, "tool_result", "tool", "private-result", metadata={
            "tool_name": "read_source", "status": "ok"})
        add(current, "tool_call", "aperture", "read_source", metadata={
            "tool_name": "read_source", "arguments": {"root": str(self.directory.parent)}})
        add(current, "tool_result", "tool", "private-result", metadata={"tool_name": "read_source", "status": "ok"})
        before = self.databases[1].read_bytes()
        with patch("permissions.MODE", "MEMORY_ASSISTANT"), patch("permissions.WORKSPACE", self.directory):
            matches = lookup("read_source", speaker="tool")["matches"]
            self.assertEqual([(match["event_id"], match["snippet"], match["tool_status"]) for match in matches],
                             [(result["id"], "read_source [ok]", "ok"), (call["id"], "read_source", None)])
            self.assertEqual(lookup("private", speaker="tool")["status"], "no_results")
        self.assertEqual(self.databases[1].read_bytes(), before)

    def test_experience_search_distinguishes_invalid_query_and_unavailable_store(self):
        client = self.client(fixtures=False)
        for params in ({}, {"q": "x" * 161}, {"q": "\x00"}, {"q": "x", "speaker": "unknown"},
                       {"q": "x", "date_to": "2026-11-31"}, {"q": "x", "episode_id": "x" * 101},
                       {"q": "x", "date_from": "2026-11-26", "date_to": "2026-11-25"}):
            with self.subTest(params=params):
                response = client.get("/api/experience/search", params=params)
                self.assertEqual(response.status_code, 422)
                self.assertIsInstance(response.json()["detail"], str)
        response = client.get("/api/experience/search", params={"q": "topic"})
        self.assertEqual((response.status_code, response.json()["status"]), (200, "unavailable"))
        self.assertFalse(self.databases[1].exists())
        self.databases[1].write_bytes(b"invalid fixture database")
        response = client.get("/api/experience/search", params={"q": "topic"})
        self.assertEqual((response.status_code, response.json()["status"]), (200, "unavailable"))
        self.assertEqual(self.databases[1].read_bytes(), b"invalid fixture database")

    def test_goal_management_is_explicit_and_bound_to_exact_ids(self):
        self.runtime = WebRuntime()
        client = self.client()
        self.assertEqual(client.post("/api/goals", json={"objective": "Fixture objective"}).status_code, 403)
        self.assertFalse(self.databases[2].exists())
        headers = self.auth(client)

        def post(path, body):
            return client.post("/api/goals" + path, json=body, headers=headers)

        self.assertEqual(post("", {"objective": " "}).status_code, 422)
        created = post("", {"objective": " Fixture objective "})
        self.assertEqual(created.status_code, 201)
        goal_id = created.json()["id"]
        self.assertEqual(created.json()["objective"], "Fixture objective")
        self.assertEqual(post("", {"objective": "Second goal"}).status_code, 409)
        self.assertEqual(post("/missing/transition", {"action": "pause"}).status_code, 404)

        store = GoalStore(self.databases[2])
        self.assertEqual(store.get(goal_id)["status"], "active")
        read = store.begin_action(goal_id, "read_file", {}, "unavailable-event")
        store.finish_action(read, "error", None, "Read failed")
        first = store.begin_action(goal_id, "create_text", {"path": "fixture.txt"}, "source-new")
        detail = client.get("/api/goals/" + goal_id).json()
        self.assertEqual(detail["resolvable_action_ids"], [first])
        self.assertEqual(detail["evidence_episodes"], {"source-new": "session-new"})
        self.assertEqual(post(f"/{goal_id}/actions/{read}/resolution", {"resolution": "retry"}).status_code, 409)
        self.assertEqual(post(f"/{goal_id}/transition", {"action": "pause"}).json()["status"], "paused")
        self.assertEqual(post(f"/{goal_id}/actions/{first}/resolution", {"resolution": "retry"}).status_code, 200)
        self.assertEqual(post(f"/{goal_id}/actions/{first}/resolution", {"resolution": "succeeded"}).status_code, 409)
        self.assertEqual(post(f"/{goal_id}/transition", {"action": "complete"}).json()["status"], "completed")

        next_id = post("", {"objective": "Another objective"}).json()["id"]
        self.assertEqual(post(f"/{goal_id}/transition", {"action": "pause"}).status_code, 409)
        self.assertEqual(store.get(next_id)["status"], "active")
        self.assertEqual(post(f"/{next_id}/actions/{first}/resolution", {"resolution": "retry"}).status_code, 409)
        self.assertEqual(post(f"/{next_id}/transition", {"action": "cancel"}).json()["status"], "cancelled")
        first_page = client.get("/api/goals?limit=1&offset=0").json()
        second_page = client.get("/api/goals?limit=1&offset=1").json()
        self.assertEqual(first_page["total"], 2)
        self.assertCountEqual([first_page["items"][0]["id"], second_page["items"][0]["id"]], [goal_id, next_id])

    def test_goal_detail_survives_incomplete_legacy_evidence(self):
        client = self.client(fixtures=False)
        with closing(sqlite3.connect(self.databases[1])) as db, db:
            db.execute("CREATE TABLE events (id TEXT)")
            db.execute("INSERT INTO events (id) VALUES ('legacy-call')")
        store = GoalStore(self.databases[2])
        goal_id = store.create("Review synthetic writes")["id"]
        action_id = store.begin_action(goal_id, "update_text", {}, "legacy-call")
        result = client.get("/api/goals/" + goal_id)
        self.assertEqual(result.status_code, 200)
        self.assertEqual(result.json()["resolvable_action_ids"], [action_id])
        self.assertEqual(result.json()["evidence_episodes"], {})

    def test_missing_stores_are_unavailable_and_reads_do_not_initialize_them(self):
        client = self.client(fixtures=False)
        for name in ("sessions", "memories", "proposals", "episodes", "goals"):
            self.assertEqual(client.get(f"/api/{name}").json(), {"available": False, "total": 0, "items": []})
        self.assertIsNone(client.get("/api/overview").json()["health"]["provenance"])
        self.assertEqual(client.get("/api/settings").json()["inference"]["status"], "unavailable")
        self.assertFalse(any(path.exists() for path in self.databases))

    def test_legacy_memory_has_a_readable_health_summary(self):
        client = self.client(fixtures=False)
        with closing(sqlite3.connect(self.databases[0])) as connection, connection:
            connection.execute("CREATE TABLE memories (id TEXT, content TEXT)")
            connection.execute("INSERT INTO memories VALUES ('legacy-1', 'Legacy evidence')")
        health = client.get("/api/overview").json()["health"]
        self.assertEqual(health["owners"], {"Unknown": 1})
        self.assertIsNone(health["provenance"])
        self.assertEqual(client.get("/api/memories/legacy-1").json()["memory"]["status"], "unknown")
        self.assertEqual(client.get("/api/memories").json()["items"][0]["status"], "unknown")

    def test_memory_and_proposal_lists_page_results_without_loading_the_workspace_snapshot(self):
        client = self.client()
        with patch("web_api.WorkspaceData", side_effect=AssertionError("list endpoints must page in SQLite")):
            memory = client.get("/api/memories", params={
                "q": "ÖĞLEDEN", "category": "preference", "subject": "user", "status": "active",
                "limit": 1,
            }).json()
            self.assertEqual(memory["total"], 1)
            self.assertEqual(memory["items"][0]["id"], "memory-new")
            self.assertEqual(memory["items"][0]["event_ids"], ["source-new"])

            memory = client.get("/api/memories", params={"status": "inactive", "limit": 1, "offset": 1}).json()
            self.assertEqual(memory["total"], 2)
            self.assertEqual(memory["items"][0]["status"], "superseded")
            self.assertEqual(client.get("/api/memories", params={"offset": 5}).json(),
                             {"available": True, "total": 3, "items": []})

            proposals = client.get("/api/proposals", params={"limit": 1}).json()
            self.assertEqual(proposals["total"], 3)
            self.assertEqual(proposals["items"][0]["id"], "proposal-waiting")
            self.assertEqual(proposals["items"][0]["event_ids"], ["source-pending"])
            self.assertEqual(client.get("/api/proposals", params={"status": "approved", "offset": 1}).json(),
                             {"available": True, "total": 1, "items": []})

    def test_current_records_and_historical_traces_resolve_original_sources(self):
        client = self.client()
        self.assertEqual(client.get("/api/sessions", params={"q": "pazar"}).json()["total"], 1)
        response = client.get("/api/sessions/session-new/turns/turn-recall").json()
        trace = response["replies"][0]["trace"]
        self.assertEqual(trace["context_memory"][0]["memory_id"], "memory-old")
        self.assertEqual(response["indexed_memories"]["memory-old"],
                         {"category": "preference", "related_ids": ["memory-new"]})
        self.assertEqual({event["id"] for event in response["sources"]}, {"source-old", "source-tool"})
        self.assertEqual(len(response["historical_excerpts"]), 2)
        self.assertIsNone(client.get("/api/sessions/session-old/turns/turn-no-trace").json()["replies"][0]["trace"])
        self.assertEqual(client.get("/api/sessions/session-new/turns/turn-new").json()["replies"][0]["trace"]["context_memory"], [])
        detail = client.get("/api/memories/memory-old").json()
        self.assertEqual(detail["memory"]["status"], "superseded")
        self.assertEqual([memory["id"] for memory in detail["versions"]], ["memory-old", "memory-new"])
        self.assertEqual(detail["sources"][0]["turn_id"], "turn-no-trace")
        self.assertEqual(client.get("/api/events/source-old").json()["event_class"], "observed")
        self.assertEqual(client.get("/api/memories", params={"status": "active"}).json()["total"], 1)
        self.assertEqual(client.get("/api/episodes/session-new", params={"limit": 1}).json()["total"], 10)
        graph = client.get("/api/graph").json()
        self.assertIn({"source": "memory-new", "target": "memory-old", "type": "supersedes"}, graph["edges"])

    def test_decisions_require_local_origin_and_token_and_pass_through_explicit_action(self):
        client = self.client()
        endpoint = "/api/proposals/proposal-waiting/decision"
        headers = self.auth(client)
        self.assertEqual(client.get("/api/bootstrap", headers={"host": "another-domain.test"}).status_code, 403)
        self.assertEqual(client.get("/api/bootstrap", headers={"sec-fetch-site": "cross-site"}).status_code, 403)
        self.assertEqual(client.post(endpoint, json={"action": "approve"}).status_code, 403)
        unauthenticated = dict(headers, Origin="http://127.0.0.1:4000")
        self.assertEqual(client.post(endpoint, headers=unauthenticated, json={"action": "approve"}).status_code, 403)
        self.assertEqual(client.post(endpoint, headers=headers, json={"action": "other"}).status_code, 422)
        self.assertEqual(client.get("/api/proposals/proposal-waiting").json()["proposal"]["status"], "pending")
        self.assertEqual(self.runtime.decisions, [])
        for decision in ("approve", "reject"):
            self.assertEqual(client.post(endpoint, headers=headers, json={"action": decision}).status_code, 200)
        self.assertEqual(self.runtime.decisions, [("proposal-waiting", "approve"), ("proposal-waiting", "reject")])
        response = client.post("/api/proposals/stale/decision", headers=headers, json={"action": "approve"})
        self.assertEqual(response.status_code, 409)

    def test_sse_protocol_validates_input_and_supports_cursor_replay(self):
        client = self.client(fixtures=False)
        headers = self.auth(client)
        self.assertEqual(client.post("/api/runs", headers=headers, json={"message": " "}).status_code, 422)
        self.assertEqual(client.post("/api/runs", headers=headers, json={"goal_action": "run"}).status_code, 422)
        response = client.post("/api/runs", headers=headers, json={"message": "Record this"})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(response.json(), {"session_id": "opaque-session", "run_id": "run-1"})
        self.assertEqual(self.runtime.started[-1]["mode"], "chat")
        response = client.post("/api/runs", headers=headers, json={"message": "/memory approve example", "mode": "draft"})
        self.assertEqual(response.status_code, 202)
        self.assertEqual(self.runtime.started[-1]["mode"], "draft")
        self.assertEqual(self.runtime.started[-1]["message"], "/memory approve example")
        for invalid in ({"message": "Draft this", "mode": "draft", "goal_id": "goal", "goal_action": "resume"},
                        {"message": "Draft this", "mode": "invalid"}, {"mode": "draft", "message": " "}):
            self.assertEqual(client.post("/api/runs", headers=headers, json=invalid).status_code, 422)
        sse = "/api/runs/opaque-session/run-1/events"
        response = client.get(sse, headers={"Last-Event-ID": "1"})
        self.assertTrue(response.headers["content-type"].startswith("text/event-stream"))
        self.assertIn('id: 2\ndata: {"id":2,"type":"completed"', response.text)
        self.assertNotIn("permission", response.text)
        self.assertEqual(client.get(sse.replace("opaque-session", "another")).status_code, 404)
        self.assertEqual(client.get(sse, headers={"Last-Event-ID": "invalid"}).status_code, 400)
        permission = "/api/runs/opaque-session/run-1/permissions/p-1"
        self.assertEqual(client.post(permission, headers=headers, json={"allow": "yes"}).status_code, 422)
        self.assertEqual(client.post(permission, headers=headers, json={"allow": False}).status_code, 200)
        self.assertIn(("opaque-session", "run-1", "p-1", False), self.runtime.decisions)
        self.assertEqual(self.runtime.abandoned, [])

    def test_run_stop_requires_local_authorization_and_observer_sees_terminal_event(self):
        client = self.client(fixtures=False)
        root = "/api/runs/opaque-session/run-1"
        self.assertEqual(client.post(root + "/stop").status_code, 403)
        self.assertEqual(self.runtime.stop_requests, [])
        headers = self.auth(client)
        self.assertEqual(client.post(root.replace("run-1", "missing") + "/stop", headers=headers).status_code, 404)
        self.assertEqual(client.post(root + "/stop", headers=headers).status_code, 200)
        self.assertEqual(self.runtime.stop_requests, [("opaque-session", "run-1")])
        stream = client.get(root + "/events?observe=1")
        self.assertIn('"type":"stopped"', stream.text)
        self.assertNotIn("permission", stream.text)
        self.assertEqual(self.runtime.abandoned, [])

    def test_disconnecting_controlling_stream_abandons_pending_permission(self):
        client = self.client(fixtures=False)
        self.runtime.finish_stream = False

        async def disconnect():
            delivered = asyncio.Event()
            path = "/api/runs/opaque-session/run-1/events"
            scope = {
                "type": "http", "asgi": {"version": "3.0", "spec_version": "2.3"},
                "http_version": "1.1", "scheme": "http", "method": "GET", "root_path": "",
                "path": path, "raw_path": path.encode(), "query_string": b"",
                "headers": [(b"host", b"127.0.0.1:8765")], "server": ("127.0.0.1", 8765),
                "client": ("127.0.0.1", 6000),
            }

            async def receive():
                await delivered.wait()
                return {"type": "http.disconnect"}

            async def send(message):
                if b'"type":"permission"' in message.get("body", b""):
                    delivered.set()

            await asyncio.wait_for(client.app(scope, receive, send), timeout=2)

        client.portal.call(disconnect)
        self.assertEqual(self.runtime.abandoned, [("opaque-session", "run-1")])

    def test_evaluations_import_preserves_mock_mode_and_metric_denominators(self):
        client = self.client(fixtures=False)
        self.assertEqual(client.get("/api/evaluations").json()["items"], [])
        headers = self.auth(client)
        result = client.post("/api/evaluations/import", headers=headers, json={
            "actor_selector_mode": "gold_id_mock", "complete": False,
            "groups": {"fresh": {"actor_selector": {"metrics": {
                "recall_at_5": {"rate": 0.5, "numerator": 2, "denominator": 4},
                "mrr_at_5": {"rate": None, "denominator": 0},
            }}}},
        })
        self.assertEqual(result.status_code, 200)
        report = result.json()
        self.assertEqual(report["mode"], "Mocked")
        self.assertFalse(report["complete"])
        self.assertEqual(report["groups"][0]["metrics"][0]["denominator"], 4)
        self.assertEqual(report["groups"][0]["metrics"][1]["denominator"], 0)
        self.assertEqual(client.get(f"/api/evaluations/{report['id']}").json(), report)
        self.assertEqual(client.post("/api/evaluations/import", headers=headers, json={"cases": []}).status_code, 400)
