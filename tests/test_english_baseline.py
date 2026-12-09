"""Checks for the frozen English conversation replay."""

import importlib.util
import json
import sys
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from isolation_support import TestTemporaryDirectory, install_guards

install_guards()
ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('run_english_baseline', ROOT / 'tools/run_english_baseline.py')
baseline = importlib.util.module_from_spec(spec)
with patch.object(sys, 'path', [str(ROOT / 'tools'), *sys.path]):
    spec.loader.exec_module(baseline)


class EnglishBaselineTests(unittest.TestCase):
    def test_draft_status_fixture_balances_single_turn_holdouts(self):
        _, manifest = baseline.evaluation.load_manifest(baseline.DRAFT_STATUS_FIXTURE)
        sessions = manifest['sessions']
        self.assertEqual(len(sessions), 6)
        for status in ('planned', 'underway', 'finished'):
            cases = [session for session in sessions if session['id'].startswith(status + '_')]
            self.assertEqual(len(cases), 2)
            for session in cases:
                self.assertEqual(session['split'], 'holdout')
                self.assertEqual(len(session['turns']), 1)
                self.assertTrue(session['criterion'])

    def test_fixture_has_one_dev_and_one_holdout_for_each_scenario(self):
        _, manifest = baseline.evaluation.load_manifest(baseline.FIXTURE)
        sessions = manifest['sessions']
        self.assertEqual(len(sessions), 8)
        self.assertEqual(Counter((item['scenario'], item['split']) for item in sessions), {
            (scenario, split): 1
            for scenario in ('correction', 'responsibility', 'measurement', 'return_to_topic')
            for split in ('dev', 'holdout')
        })
        for session in sessions:
            self.assertIn(len(session['turns']), (2, 3))
            self.assertTrue(session['criterion'])
            self.assertNotIn('initial_bridge', session)
            self.assertNotIn('memory_records', session)

    def test_holdout_dry_run_uses_exact_seed_and_never_contacts_model(self):
        with TestTemporaryDirectory() as directory:
            with (patch.object(baseline.evaluation.tempfile, 'TemporaryDirectory', TestTemporaryDirectory),
                  patch.object(baseline.evaluation, 'verified_client') as client):
                report = baseline.run(directory, split='holdout', seed=7,
                                      system_note='Evaluation-only note.', num_ctx=8192)
                client.assert_not_called()
            self.assertFalse(report['live'])
            self.assertEqual(len(report['cases']), 4)
            for record in report['cases']:
                plan = json.loads((Path(directory) / record['artifact']).read_text(encoding='utf-8'))
                self.assertFalse(plan['inference_performed'])
                self.assertEqual(plan['conditions']['actor_options']['seed'], 7)
                self.assertEqual(plan['conditions']['actor_options']['num_ctx'], 8192)
                self.assertEqual(plan['conditions']['transport_context_tokens'], 8192)
                self.assertEqual(plan['conditions']['reply_path'], 'production')
                self.assertIn('Evaluation-only note.', plan['resumed_generated_history'][0]['content'])
            self.assertFalse((Path(directory) / 'study_calls.json').exists())

    def test_summary_distinguishes_raw_tool_attempts_from_dispatch(self):
        session = {'id': 'test', 'split': 'dev', 'scenario': 'test', 'criterion': 'test',
                   'turns': [{}, {}]}
        tool = {'function': {'name': 'APERTURE_CONVERSATION', 'arguments': {}}}
        events = [
            {'event_type': 'user_message', 'event_class': 'observed', 'turn_id': 'first'},
            {'event_type': 'user_message', 'event_class': 'observed', 'turn_id': 'last'},
            {'id': 'event_id', 'event_type': 'tool_result', 'event_class': 'observed', 'turn_id': 'last',
             'metadata_json': '{"tool_name": "save_memory", "status": "ok"}', 'content': 'MEMORY_PENDING'},
        ]
        state = {
            'conditions': {'actor_model': 'test-model'},
            'host_before': {'installed_models': {'models': [{'model': 'test-model', 'digest': 'test-digest'}]}},
            'snapshot': {'databases': {'experience': {'events': events}}},
            'turns': [{'status': 'returned'}, {'status': 'returned', 'answer': 'Delivered reply.', 'tools': []}],
            'calls': [
                {'turn': 1, 'module': 'llm', 'stage': 'actor', 'status': 'returned',
                 'response': {'message': {'tool_calls': [{'function': {'name': 'earlier'}}]}}},
                {'turn': 2, 'module': 'llm', 'stage': 'actor', 'status': 'returned',
                 'response': {'message': {'tool_calls': [tool]}}},
            ],
        }
        summary = baseline._summary(session, state)
        self.assertEqual(summary['final_answer'], 'Delivered reply.')
        self.assertEqual(summary['final_turn_tool_attempts'], [tool])
        self.assertEqual(summary['final_turn_tool_dispatch_log'], [])
        self.assertEqual(summary['actor_model_digest'], 'test-digest')
        self.assertEqual(summary['final_turn_tool_events'], [
            {'id': 'event_id', 'type': 'tool_result', 'content': 'MEMORY_PENDING',
             'tool': 'save_memory', 'status': 'ok'},
        ])
        state['turns'][-1]['status'] = 'error'
        incomplete = baseline._summary(session, state)
        self.assertEqual(incomplete['status'], 'incomplete')
        self.assertFalse(incomplete['final_reply_recorded'])
        self.assertEqual(incomplete['final_turn_tool_attempts'], [tool])
        self.assertEqual(incomplete['final_turn_tool_events'], summary['final_turn_tool_events'])

        state['turns'].pop()
        self.assertEqual(baseline._summary(session, state)['final_turn_tool_attempts'], [])
