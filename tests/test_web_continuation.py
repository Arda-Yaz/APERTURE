"""Recorded web continuation and live worker lookup with synthetic sessions."""

from pathlib import Path
from time import monotonic, sleep
import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

from experience import ExperienceStore
from isolation_support import TestTemporaryDirectory
from web_api import create_app
from web_runtime import WebRuntime


def _episode_worker(pipe):
    request = pipe.recv()
    episode_id = request['message']
    while request is not None:
        pipe.send(('episode', {'episode_id': episode_id}))
        pipe.send(('completed', {'episode_id': episode_id, 'answer': 'Synthetic reply'}))
        request = pipe.recv()


class WebContinuationTests(unittest.TestCase):
    def test_live_binding_survives_terminal_event_and_clears_on_eviction(self):
        runtime = WebRuntime(worker=_episode_worker)
        self.addCleanup(runtime.shutdown)

        def finish(run):
            deadline = monotonic() + 8
            while monotonic() < deadline:
                if runtime.events(**run)[-1]['type'] == 'completed':
                    return
                sleep(0.01)
            self.fail('Worker did not finish')

        with patch('web_runtime.MAX_SESSIONS', 1):
            first = runtime.start(message='first')
            finish(first)
            session_id = runtime.conversation_session('first')
            self.assertEqual(session_id, first['session_id'])
            finish(runtime.start(session_id, message='same live conversation'))
            finish(runtime.start(message='replacement'))
            self.assertIsNone(runtime.conversation_session('first'))
            with self.assertRaises(KeyError):
                runtime.start(session_id, message='expired worker')

    def test_source_uses_injected_database_and_transfers_only_completed_observed_text(self):
        class Runtime:
            def start(self, **arguments):
                self.started = arguments
                return {'session_id': 'fixture-session', 'run_id': 'fixture-run'}

            def conversation_session(self, episode_id):
                return 'fixture-session' if episode_id == 'live-episode' else None

            def shutdown(self):
                pass

        root = Path(self.enterContext(TestTemporaryDirectory()))
        db = root / 'experience.db'
        store = ExperienceStore(db)
        episode = store.create_episode()

        def event(turn_id, kind, actor, content, *, event_class='observed', mode=None):
            store.append_event(episode_id=episode, turn_id=turn_id, content=content,
                               event_type=kind, actor=actor, event_class=event_class,
                               metadata={'mode': mode} if mode else None)

        event('draft', 'user_message', 'arda', 'Draft a notice', mode='draft')
        event('draft', 'assistant_message', 'aperture', 'Draft notice', mode='draft')
        event('stopped', 'user_message', 'arda', 'Stopped request')
        event('stopped', 'assistant_message', 'aperture', 'Partial reply')
        event('stopped', 'turn_stopped', 'system', '', event_class='system')
        event('source', 'user_message', 'arda', 'Selected question')
        event('source', 'tool_result', 'tool', 'Private tool output')
        event('source', 'assistant_message', 'aperture', 'Selected reply')
        event('source', 'assistant_message', 'aperture', 'Derived text', event_class='derived')
        event('later', 'user_message', 'arda', 'Later question')
        event('later', 'assistant_message', 'aperture', 'Later reply')
        event('oversized', 'user_message', 'arda', 'é' * 4000)
        event('oversized', 'assistant_message', 'aperture', 'Reply')
        runtime = Runtime()
        origin = 'http://127.0.0.1:8765'
        app = create_app(memory_db=root / 'memory.db', experience_db=db, goals_db=root / 'goals.db',
                         runtime=runtime, dist=root / 'dist', evaluation_dir=root / 'reports')
        client = self.enterContext(TestClient(app, base_url=origin))
        self.assertEqual(client.get('/api/live-conversations/live-episode').json(),
                         {'session_id': 'fixture-session'})
        self.assertEqual(client.get('/api/live-conversations/unknown').json(), {'session_id': None})
        for turn_id, available in (('source', True), ('stopped', False), ('oversized', False)):
            detail = client.get(f'/api/sessions/{episode}/turns/{turn_id}')
            self.assertEqual(detail.status_code, 200)
            self.assertIs(detail.json()['can_continue'], available)
        token = client.get('/api/bootstrap').json()['token']
        headers = {'Origin': origin, 'X-Aperture-Token': token}

        def start(turn_id, **options):
            return client.post('/api/runs', headers=headers, json={
                'message': 'Continue the discussion', 'source': {'episode_id': episode, 'turn_id': turn_id},
                **options,
            })

        self.assertEqual(start('source', session_id='fixture-session').status_code, 422)
        self.assertEqual(start('stopped').status_code, 404)
        self.assertEqual(start('oversized').status_code, 400)
        self.assertEqual(start('source').status_code, 202)
        self.assertEqual(runtime.started['source'], {'episode_id': episode, 'turn_id': 'source'})
        history = runtime.started['history']
        self.assertEqual([item['content'] for item in history],
                         ['Draft a notice', 'Draft notice', 'Selected question', 'Selected reply'])
        self.assertTrue(all(item['_aperture_imported'] for item in history))
        self.assertEqual([item.get('_aperture_draft', False) for item in history],
                         [True, True, False, False])
