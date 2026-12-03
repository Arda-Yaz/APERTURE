"""Browser execution preserves actor, permission, and approval boundaries."""

from contextlib import ExitStack
from pathlib import Path
import sys
from threading import Thread
from time import monotonic, sleep
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from isolation_support import TestTemporaryDirectory, install_guards

install_guards()

import experience
import goals
import main
import memory
import permissions
from run_cancellation import run_cancelled
from web_runtime import WebRuntime, _actor_worker


def controlled_worker(pipe):
    messages = []
    while (request := pipe.recv()) is not None:
        message = request['message']
        messages.append(message)
        if message == 'ask later':
            sleep(0.2)
        if message in {'ask', 'ask later'}:
            pipe.send(('permission', {'permission_id': 'test-permission',
                                      'tool': 'forget_memory', 'target': 'example'}))
            decision = pipe.recv()
            pipe.send(('permission_resolved', {'permission_id': 'test-permission',
                                               'allowed': decision['allow']}))
        if message == 'tool in flight':
            pipe.send(('tool_call', {'tool': 'test action'}))
            deadline = monotonic() + 4
            while not run_cancelled() and monotonic() < deadline:
                sleep(0.01)
            pipe.send(('tool_result', {'tool': 'test action', 'status': 'ok'}))
        pipe.send(('completed', {'answer': ', '.join(messages)}))


class WebWorkerTests(unittest.TestCase):
    def setUp(self):
        self.runtime = WebRuntime(worker=controlled_worker)
        self.addCleanup(self.runtime.shutdown)

    def await_event(self, kind, run):
        end = monotonic() + 8
        while monotonic() < end:
            for event in self.runtime.events(**run):
                if event['type'] == kind:
                    return event['data']
            sleep(0.01)
        self.fail(f'Worker did not emit {kind}')

    def test_session_history_and_permission_ids_are_isolated(self):
        first = self.runtime.start(message='first')
        self.assertEqual(self.await_event('completed', first)['answer'], 'first')
        second = self.runtime.start(message='ask')
        pending = self.await_event('permission', second)['permission_id']
        with self.assertRaises(RuntimeError):
            self.runtime.start(message='another')
        with self.assertRaises(RuntimeError):
            self.runtime.decide_permission(**first, permission_id=pending, allow=True)
        with self.assertRaises(RuntimeError):
            self.runtime.decide_permission(**second, permission_id='other', allow=True)
        self.runtime.abandon_permissions(**second)
        self.assertFalse(self.await_event('permission_resolved', second)['allowed'])
        self.assertEqual(self.await_event('completed', second)['answer'], 'ask')
        with self.assertRaises(RuntimeError):
            self.runtime.decide_permission(**second, permission_id=pending, allow=True)
        continued = self.runtime.start(first['session_id'], message='continued')
        self.assertEqual(self.await_event('completed', continued)['answer'], 'first, continued')

    def test_abandonment_also_denies_a_permission_emitted_later(self):
        run = self.runtime.start(message='ask later')
        self.runtime.abandon_permissions(**run)
        self.assertFalse(self.await_event('permission_resolved', run)['allowed'])
        self.await_event('completed', run)
        self.assertNotIn('permission', [event['type'] for event in self.runtime.events(**run)])

    def test_goal_changes_wait_for_current_web_run(self):
        root = Path(self.enterContext(TestTemporaryDirectory()))
        goal_db = root / 'goals.db'
        store = goals.GoalStore(goal_db)
        goal = store.create('Fixture goal')
        run = self.runtime.start(message='ask')
        request = self.await_event('permission', run)
        with self.assertRaisesRegex(RuntimeError, 'finish the current action'):
            self.runtime.change_goal(goal_db, 'transition', goal['id'], 'paused')
        self.assertEqual(store.get(goal['id'])['status'], 'active')
        self.runtime.decide_permission(**run, permission_id=request['permission_id'], allow=False)
        self.await_event('completed', run)
        self.runtime.change_goal(goal_db, 'transition', goal['id'], 'paused')
        self.assertEqual(store.get(goal['id'])['status'], 'paused')

    def test_stop_denies_pending_permission_and_can_run_again(self):
        run = self.runtime.start(message='ask')
        permission_id = self.await_event('permission', run)['permission_id']
        self.assertTrue(self.runtime.permission_is_pending(**run, permission_id=permission_id))
        self.runtime.stop(**run)
        self.assertFalse(self.runtime.permission_is_pending(**run, permission_id=permission_id))
        self.assertFalse(self.await_event('permission_resolved', run)['allowed'])
        self.await_event('stopped', run)
        self.assertNotIn('completed', [event['type'] for event in self.runtime.events(**run)])
        with self.assertRaises(RuntimeError):
            self.runtime.decide_permission(**run, permission_id=permission_id, allow=True)

        next_run = self.runtime.start(run['session_id'], message='ask')
        pending = self.await_event('permission', next_run)['permission_id']
        self.runtime.stop(**run)
        self.runtime.decide_permission(**next_run, permission_id=pending, allow=True)
        self.assertTrue(self.await_event('permission_resolved', next_run)['allowed'])
        self.await_event('completed', next_run)

    def test_stop_preserves_in_flight_tool_result_before_terminal_event(self):
        run = self.runtime.start(message='tool in flight')
        self.await_event('tool_call', run)
        self.runtime.stop(**run)
        self.await_event('stopped', run)
        events = self.runtime.events(**run)
        self.assertEqual([event['type'] for event in events],
                         ['status', 'tool_call', 'status', 'tool_result', 'stopped'])
        self.assertEqual(events[2]['data']['status'], 'stopping')
        self.assertEqual(events[3]['data']['status'], 'ok')


class WebDecisionTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TestTemporaryDirectory()))
        self.memory = memory.MemoryStore(root / 'memory.db')
        self.experience = experience.ExperienceStore(root / 'experience.db')
        self.goals = goals.GoalStore(root / 'goals.db')
        stack.enter_context(patch.object(memory, '_STORE', self.memory))
        stack.enter_context(patch.object(experience, '_STORE', self.experience))
        stack.enter_context(patch.object(experience, '_CURRENT_EPISODE_ID', None))
        stack.enter_context(patch.object(goals, '_STORE', self.goals))
        self.runtime = WebRuntime()
        stack.callback(self.runtime.shutdown)

    def test_decisions_are_audited_in_a_separate_episode(self):
        source_episode = experience.start_episode()
        source_turn = experience.start_turn('I like coffee in the morning and tea at night.')
        source = experience.get_turn_events(source_turn)[0]
        proposals = [self.memory.create_pending_user_memory(
            content=content, category='preference', importance=3, evidence_event_ids=[source['id']],
        ) for content in ('Arda likes morning coffee.', 'Arda likes tea at night.')]
        experience.end_episode()
        for proposal, action, status in zip(proposals, ('approve', 'reject'), ('approved', 'rejected')):
            decided = self.runtime.decide_proposal(proposal['id'], action)
            self.assertEqual(decided['status'], status)
            audit = experience.get_events_by_ids([decided['decision_event_id']])[0]
            self.assertNotEqual(audit['episode_id'], source_episode)
            self.assertEqual(audit['event_class'], 'observed')
            self.assertEqual(audit['content'], f"/memory {action} {proposal['id']}")
            self.assertEqual(self.runtime.decide_proposal(proposal['id'], action), decided)
        self.assertEqual(len(self.memory.recent_records()), 1)
        self.assertIsNone(experience.get_current_episode_id(create_if_missing=False))

    def test_stale_goal_id_cannot_resume_a_different_goal(self):
        goal = self.goals.create('Keep the newer goal paused.')
        self.goals.transition(goal['id'], 'paused')
        with self.assertRaisesRegex(ValueError, 'no longer the unfinished goal'):
            main.prepare_turn('/goal resume', expected_goal_id='older')
        self.assertEqual(self.goals.get(goal['id'])['status'], 'paused')

    def test_actor_worker_uses_browser_permission_and_records_tool_activity(self):
        def actor(messages, persistent_goal_id):
            text = messages[-1]['content']
            turn = experience.start_turn(text)
            experience.record_tool_call(turn, tool_name='forget_memory')
            allowed = permissions.check_permission('forget_memory', 'example')
            experience.record_tool_result(turn, tool_name='forget_memory', result='',
                                          status='ok' if allowed else 'permission_denied')
            experience.record_assistant_message(turn, 'Permission denied.')
            return 'Permission denied.'

        pipe, worker_pipe = self.runtime._context.Pipe()
        worker = Thread(target=_actor_worker, args=(worker_pipe,), daemon=True)
        self.addCleanup(pipe.close)
        with patch.object(main, 'chat', side_effect=actor), \
                patch.object(main, 'get_latest_episode_id') as prior_episode, \
                patch('builtins.input') as terminal_prompt:
            worker.start()
            try:
                pipe.send({'message': 'Please forget the example.', 'goal_id': None})
                received = {}
                while 'completed' not in received:
                    self.assertTrue(pipe.poll(4), received)
                    kind, data = pipe.recv()
                    received[kind] = data
                    self.assertNotEqual(kind, 'failed', data)
                    if kind == 'permission':
                        pipe.send({'permission_id': data['permission_id'], 'allow': False})
                self.assertEqual(received['tool_result']['status'], 'permission_denied')
                self.assertEqual(received['tool_call']['turn_id'], received['completed']['turn_id'])
                terminal_prompt.assert_not_called()
                prior_episode.assert_not_called()
            finally:
                pipe.send(None)
                worker.join(timeout=4)
        self.assertFalse(worker.is_alive())
