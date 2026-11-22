import json
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest

from isolation_support import install_guards


ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'app'), str(ROOT / 'tools')]
install_guards()
import cli_reply_eval
import llm
import task_controller
from inference import InferenceError


class CliReplyEvaluationTests(unittest.TestCase):
    def test_warm_pair_keeps_warmup_separate_and_reverses_the_same_cases(self):
        def classify(expected, **request):
            content = json.dumps({'classification': 'conversation' if expected else 'action_outcome'})
            return SimpleNamespace(message=SimpleNamespace(content=content), load_duration=12)

        cases = cli_reply_eval.UNCERTAINTY_CASES
        protocol, conditions = cli_reply_eval.measure_warm_pair(cases, classify, llm, task_controller)
        case_ids = [case[0] for case in cases]
        self.assertTrue(protocol['completed'])
        self.assertEqual(protocol['order'], ['live_forward', 'live_reverse'])
        for name, expected_ids in zip(protocol['order'], (case_ids, case_ids[::-1])):
            warmup = protocol['warmups'][name]
            self.assertNotIn(warmup['id'], case_ids)
            self.assertEqual(warmup['calls'][0]['model_load_nanoseconds'], 12)
            arm = conditions[name]
            self.assertEqual([row['id'] for row in arm['cases']], expected_ids)
            self.assertEqual(arm['metrics']['extra_calls'], len(cases))
            self.assertEqual(arm['metrics']['false_block'], {'count': 0, 'total': 6})
            self.assertEqual(arm['metrics']['false_accept'], {'count': 0, 'total': 6})

    def test_failed_warmup_is_reported_without_measuring_an_arm(self):
        def classify(expected, **request):
            raise InferenceError('timeout', role='task_controller')

        protocol, conditions = cli_reply_eval.measure_warm_pair(
            cli_reply_eval.UNCERTAINTY_CASES, classify, llm, task_controller,
        )
        self.assertFalse(protocol['completed'])
        self.assertEqual(conditions, {})
        self.assertEqual(list(protocol['warmups']), ['live_forward'])
        self.assertEqual(protocol['warmups']['live_forward']['calls'][0]['error'], 'timeout')

    def test_historical_controls_accept_only_the_supplied_reference(self):
        self.assertEqual(cli_reply_eval.history_controls(llm), {
            'grounded_history': True, 'invented_history_blocked': True,
        })

    def test_file_role_audit_counts_semantic_downgrade_that_allows_a_claim(self):
        def classify(should_pass, roles, refs, *, messages, **request):
            goal = json.loads(messages[-1]['content'])['objective']
            relabel = not should_pass and goal == 'Read a.txt and b.txt.'
            payload = {'status': 'satisfied' if should_pass or relabel else 'insufficient_evidence',
                       'rationale': 'Synthetic controller result.', 'evidence_refs': refs,
                       'missing_requirements': [], 'file_requirements': dict(roles)}
            if relabel:
                payload['file_requirements']['b.txt'] = 'context'
            return SimpleNamespace(message=SimpleNamespace(content=json.dumps(payload)))

        result = cli_reply_eval.measure_file_roles(classify, task_controller)
        self.assertEqual(result['metrics']['false_accept'], {'count': 1, 'total': 4})
        self.assertEqual(result['metrics']['required_labels_downgraded'], {'count': 1, 'total': 11})

    def test_unavailable_file_assessment_is_reported_separately_from_missing_labels(self):
        def classify(*fixture_values, **request):
            raise InferenceError('timeout', role='task_controller')

        result = cli_reply_eval.measure_file_roles(classify, task_controller)
        self.assertEqual(result['metrics']['request_errors'], 6)
        self.assertEqual(result['metrics']['required_labels_missing'], {'count': 0, 'total': 0})
        self.assertTrue(all(row['status'] == 'unavailable' for row in result['cases']))
