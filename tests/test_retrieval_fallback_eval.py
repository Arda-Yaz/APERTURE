from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

from isolation_support import TestTemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'tools'))
import retrieval_eval
import retrieval_fallback_eval


class FallbackReportInputTests(unittest.TestCase):
    def test_fresh_fallback_rows_match_frozen_queries_and_labels(self):
        retrieval_eval.SCRATCH.mkdir(exist_ok=True)
        with TestTemporaryDirectory(dir=retrieval_eval.SCRATCH) as directory:
            original = Path(directory) / 'original.json'
            report = retrieval_eval.evaluate(original, group='fresh')
            rows, _ = retrieval_fallback_eval.load_groups(original, ('fresh',))
            self.assertEqual([row['id'] for row in rows], [f'F{number:02}' for number in range(1, 11)])

            changed = Path(directory) / 'changed.json'
            for field, value in (
                ('id', rows[1]['id']),
                ('query', 'A replacement question'),
                ('gold_ids', [] if rows[0]['gold_ids'] else rows[1]['gold_ids']),
            ):
                with self.subTest(field=field):
                    edited = deepcopy(report)
                    edited['groups']['fresh']['actor_fallback']['results'][0][field] = value
                    changed.write_text(json.dumps(edited), encoding='utf-8')
                    with self.assertRaisesRegex(ValueError, 'does not match frozen case F01'):
                        retrieval_fallback_eval.load_groups(changed, ('fresh',))

            edited = deepcopy(report)
            fallback = edited['groups']['fresh']['actor_fallback']
            fallback['results'].pop()
            fallback['metrics']['completed_measurements'] -= 1
            changed.write_text(json.dumps(edited), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Incomplete fallback report for fresh'):
                retrieval_fallback_eval.load_groups(changed, ('fresh',))

            edited = deepcopy(report)
            fresh_path = 'evaluations/retrieval/fresh.json'
            edited['fixture_sha256'][fresh_path] = 'stale fixture digest'
            changed.write_text(json.dumps(edited), encoding='utf-8')
            with self.assertRaisesRegex(ValueError, 'Query fixture digest mismatch for fresh'):
                retrieval_fallback_eval.load_groups(changed, ('fresh',))


if __name__ == '__main__':
    unittest.main()
