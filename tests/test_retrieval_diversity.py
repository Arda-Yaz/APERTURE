from datetime import datetime, timedelta
from pathlib import Path
import sys
import unittest

from isolation_support import TestTemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'tools'), str(ROOT / 'app')]
import retrieval_eval
from memory import _retrieval_candidate_order


class RetrievalDiversityTests(unittest.TestCase):
    def test_owner_isolation_first_lexical_representative_history_and_backfill(self):
        first = {'id': 'first', 'subject': 'project'}
        repeated = {'id': 'repeated', 'subject': 'project'}
        other_owner = {'id': 'other_owner', 'subject': 'user'}
        older = {'id': 'older', 'subject': 'project'}
        common = set('daily observatory sensor storage mounting bracket inspection record'.split())
        documents = {first['id']: common | {'first'}, repeated['id']: common | {'second'},
                     other_owner['id']: common | {'second'}, older['id']: {'tremor', 'detector'}}
        result = list(_retrieval_candidate_order(
            [first, repeated], [repeated, other_owner], [repeated, older], documents,
        ))
        self.assertEqual([row['id'] for row in result], ['first', 'other_owner', 'older', 'repeated'])

    def test_offline_pressure_replay_recovers_crowded_targets_and_keeps_fallback(self):
        with TestTemporaryDirectory() as directory:
            root = Path(directory)
            control = retrieval_eval.evaluate(root / 'control.json', group='depth_followup',
                                               candidate_policy='baseline')
            diverse = retrieval_eval.evaluate(root / 'diverse.json', group='depth_followup')
        self.assertEqual(diverse['candidate_policy'], 'diverse')
        self.assertEqual(diverse['model_calls'], 0)
        self.assertEqual(diverse['guard_violations'], [])
        self.assertEqual(datetime.fromisoformat(diverse['generated_at']).utcoffset(), timedelta(0))
        self.assertEqual(control['fixture_sha256'], diverse['fixture_sha256'])
        control_paths = control['groups']['depth_followup']
        diverse_paths = diverse['groups']['depth_followup']
        before = {row['id']: row for row in control_paths['actor_selector']['results']}
        after = {row['id']: row for row in diverse_paths['actor_selector']['results']}
        for key in ('DF01', 'DF02'):
            self.assertEqual(before[key]['returned_ids'], [])
            self.assertEqual(after[key]['returned_ids'], after[key]['gold_ids'])
        for key in before:
            self.assertLessEqual(set(before[key]['returned_ids']), set(after[key]['returned_ids']))
        for path in ('lexical_tool', 'actor_fallback'):
            self.assertEqual([row['returned_ids'] for row in control_paths[path]['results']],
                             [row['returned_ids'] for row in diverse_paths[path]['results']])
        for path in diverse_paths.values():
            metrics = path['metrics']
            self.assertLessEqual(metrics['selector_cost']['max_candidates'], 96)
            self.assertLessEqual(metrics['selector_cost']['max_candidate_bytes'], 20_000)
            for key in ('inactive_returns', 'inactive_candidates', 'ownership_tag_violations',
                        'candidate_ownership_tag_violations', 'selector_errors'):
                self.assertEqual(metrics[key], 0)


if __name__ == '__main__':
    unittest.main()
