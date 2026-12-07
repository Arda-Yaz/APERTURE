import sys
import json
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'app'))
import isolation_support as safety
safety.install_guards()
import task_controller as controller


def pair(tool='read_source', status='ok', index=0, content=None):
    call = {'id': f'call{index}', 'seq': index * 2 + 1, 'turn_id': 'turn', 'episode_id': 'episode',
            'event_class': 'observed', 'event_type': 'tool_call', 'actor': 'aperture',
            'metadata': {'tool_name': tool, 'arguments': {'root': 'fixture', 'path': 'a.py', 'secret': '[REDACTED]'}}}
    result = {'id': f'result{index}', 'seq': index * 2 + 2, 'turn_id': 'turn', 'episode_id': 'episode',
              'event_class': 'observed', 'event_type': 'tool_result', 'actor': 'tool',
              'content': content if content is not None else json.dumps({'status': 'ok', 'path': 'a.py',
                   'range': {'returned_start': 2}, 'coverage': {'complete': False}, 'truncated': True,
                   'continuation': 'next', 'evidence': [{'path': 'a.py', 'line': 2, 'text': 'class Store: pass'}]}),
              'metadata': {'tool_name': tool, 'status': status}}
    return call, result


def verdict(**changes):
    value = {'status': 'satisfied', 'rationale': 'The definition is observed.',
             'evidence_refs': ['result0'], 'missing_requirements': []}
    value.update(changes)
    return json.dumps(value)


class AssessmentTests(unittest.TestCase):
    def setUp(self):
        self.evidence = controller.EvidenceBundle()
        self.evidence.add(*pair())

    def test_strict_schema_and_full_json(self):
        invalid = ['{"done":"false"}', '{"done":1}', '```json\n' + verdict() + '\n```',
                   verdict() + ' trailing', '{', 'null', '[]',
                   verdict(status=True), verdict(status=1), verdict(status='done'),
                   verdict(rationale=''), verdict(rationale='x' * 501), verdict(extra=True),
                   verdict(evidence_refs='result0'), verdict(evidence_refs=['result0', 'result0']),
                   verdict(evidence_refs=['invented']), verdict(evidence_refs=[]),
                   verdict(missing_requirements=['unfinished']), verdict(status='incomplete'),
                   verdict(status='incomplete', missing_requirements=[True]),
                   verdict(status='incomplete', missing_requirements=['x'] * 9),
                   verdict(status='incomplete', missing_requirements=['x' * 241]),
                   verdict().replace('"status": "satisfied"', '"status": "incomplete", "status": "satisfied"')]
        for output in invalid:
            with self.subTest(output=output):
                self.assertEqual(controller.parse_assessment(output, self.evidence).status, 'invalid')
        self.assertEqual(controller.parse_assessment(verdict(), self.evidence).status, 'satisfied')
        self.assertEqual(controller.parse_assessment(verdict(status='incomplete', missing_requirements=['Read remaining lines.']), self.evidence).status, 'incomplete')

    def test_ineligible_references_and_unpaired_events(self):
        for tool, status in [('checkpoint_goal', 'ok'), ('recall_recent_activity', 'ok'),
                             ('search_memory', 'ok'), ('read_source', 'error'), ('read_source', 'permission_denied')]:
            evidence = controller.EvidenceBundle()
            evidence.add(*pair(tool, status))
            self.assertEqual(controller.parse_assessment(verdict(), evidence).status, 'invalid')
        for field, value in [('event_class', 'derived'), ('event_type', 'assistant_message'),
                             ('seq', 500), ('turn_id', 'other'), ('episode_id', 'other')]:
            evidence = controller.EvidenceBundle()
            call, result = pair()
            result[field] = value
            evidence.add(call, result)
            self.assertFalse(evidence.supplied_refs)
        evidence.add(None, pair()[1])
        self.assertFalse(evidence.eligible_refs)

    def test_bounded_evidence_and_evicted_refs(self):
        for index in range(1, 20):
            self.evidence.add(*pair(index=index))
        self.assertLessEqual(len(self.evidence.entries), 12)
        self.assertLessEqual(len(json.dumps(self.evidence.entries, ensure_ascii=False)), 16000)
        self.assertEqual(controller.parse_assessment(verdict(), self.evidence).status, 'invalid')
        self.assertGreater(self.evidence.omitted, 0)

    def test_explicit_result_link_allows_interleaving_and_rejects_mismatches(self):
        call, result = pair()
        result['seq'] = call['seq'] + 3
        result['metadata']['call_event_id'] = call['id']
        evidence = controller.EvidenceBundle()
        evidence.add(call, result)
        self.assertEqual(evidence.eligible_refs, {result['id']})

        for link in (None, '', [], 'different_call'):
            with self.subTest(link=link):
                call, result = pair()
                result['metadata']['call_event_id'] = link
                evidence = controller.EvidenceBundle()
                evidence.add(call, result)
                self.assertFalse(evidence.supplied_refs)

    def test_explicit_file_target_must_match_cited_observation(self):
        self.evidence = controller.EvidenceBundle()
        self.evidence.add(*pair(content=json.dumps({'status': 'ok', 'root': str(ROOT), 'path': 'other/a.py',
                                                   'content': 'synthetic content'})))
        self.evidence.add(*pair(index=1, content=json.dumps({'status': 'ok', 'root': str(ROOT), 'path': 'nested/a.py',
                                                           'content': 'synthetic content'})))
        goal = 'Read `nested\\a.py`.'
        requirements = {'nested\\a.py': 'read'}
        self.assertEqual(controller.parse_assessment(verdict(file_requirements=requirements),
                                                     self.evidence, objective=goal).status, 'invalid')
        matching = controller.parse_assessment(verdict(evidence_refs=['result1'], file_requirements=requirements),
                                               self.evidence, objective=goal)
        self.assertEqual(matching.status, 'satisfied')

    def test_absolute_target_uses_recorded_inspection_root(self):
        self.evidence = controller.EvidenceBundle()
        for index, directory in enumerate(('other', 'wanted')):
            self.evidence.add(*pair(index=index, content=json.dumps({
                'status': 'ok', 'root': str(ROOT / directory), 'path': 'spec.txt', 'content': 'synthetic content',
            })))
        goal = f'Read `{ROOT / "wanted" / "spec.txt"}`.'
        requirements = {str(ROOT / 'wanted' / 'spec.txt'): 'read'}
        self.assertEqual(controller.parse_assessment(verdict(file_requirements=requirements),
                                                     self.evidence, objective=goal).status, 'invalid')
        matching = controller.parse_assessment(verdict(evidence_refs=['result1'], file_requirements=requirements),
                                               self.evidence, objective=goal)
        self.assertEqual(matching.status, 'satisfied')

    def test_write_requires_successful_write_evidence_for_the_file(self):
        self.evidence.add(*pair(tool='update_text', status='error', index=1))
        self.evidence.add(*pair(tool='update_text', index=2, content=json.dumps({
            'status': 'verified', 'effects': 'published', 'path': 'a.py',
            'verification': {'exact_bytes': True, 'readback': True},
        })))
        for index, expected in enumerate(('invalid', 'invalid', 'satisfied')):
            with self.subTest(index=index):
                assessment = controller.parse_assessment(
                    verdict(evidence_refs=[f'result{index}'], file_requirements={'a.py': 'write'}),
                    self.evidence, objective='Update a.py.',
                )
                self.assertEqual(assessment.status, expected)
        for refs, expected in ((['result2'], 'invalid'), (['result0', 'result2'], 'satisfied')):
            with self.subTest(refs=refs):
                assessment = controller.parse_assessment(
                    verdict(evidence_refs=refs, file_requirements={'a.py': 'read_write'}),
                    self.evidence, objective='Read and update a.py.',
                )
                self.assertEqual(assessment.status, expected)

    def test_file_requirements_must_classify_every_supplied_literal(self):
        for requirements in ({}, {'a.py': 'read'}, {'a.py': 'read', 'b.py': 'invented'},
                             {'a.py': 'read', 'b.py': 'context', 'extra.py': 'context'}):
            with self.subTest(requirements=requirements):
                assessment = controller.parse_assessment(verdict(file_requirements=requirements), self.evidence,
                                                         objective='Read a.py. Example filename is b.py.')
                self.assertEqual(assessment.status, 'invalid')
        incomplete = verdict(status='incomplete', missing_requirements=['Read b.py.'],
                             file_requirements={'a.py': 'read', 'b.py': 'read'})
        assessment = controller.parse_assessment(incomplete, self.evidence, objective='Read a.py and b.py.')
        self.assertEqual(assessment.status, 'incomplete')

    def test_labels_do_not_let_an_unrelated_file_support_an_indirect_objective(self):
        for role in ('context', 'indirect'):
            with self.subTest(role=role):
                assessment = controller.parse_assessment(verdict(file_requirements={'other.py': role}),
                                                         self.evidence, objective='Read other.py.')
                self.assertEqual(assessment.status, 'invalid')

    def test_terminal_reference_does_not_replace_missing_structured_file_evidence(self):
        self.evidence.add(*pair(tool='run_terminal', index=1, content='Exit code: 0\nOther output.'))
        assessment = controller.parse_assessment(verdict(evidence_refs=['result0', 'result1'],
                                                         file_requirements={'a.py': 'read', 'b.py': 'read'}),
                                                 self.evidence, objective='Read a.py and b.py.')
        self.assertEqual(assessment.status, 'invalid')

    def test_terminal_only_evidence_cannot_verify_direct_file_operations(self):
        self.evidence.add(*pair(tool='run_terminal', index=1, content='Exit code: 0\nOther output.'))
        for objective, role in (('Read a.py.', 'read'), ('Update a.py.', 'write'),
                                ('Read and update a.py.', 'read_write')):
            with self.subTest(role=role):
                response = SimpleNamespace(message=SimpleNamespace(content=verdict(
                    evidence_refs=['result1'], file_requirements={'a.py': role},
                )))
                with patch.object(controller, 'ollama_chat', return_value=response):
                    assessment = controller.assess_task(objective, 'Done.', self.evidence, check_file_target=True)
                self.assertEqual(assessment.status, 'invalid')

    def test_terminal_evidence_can_verify_a_non_file_task(self):
        evidence = controller.EvidenceBundle()
        evidence.add(*pair(tool='run_terminal', content='Exit code: 0\nPython 3'))
        response = SimpleNamespace(message=SimpleNamespace(content=verdict(rationale='The version is observed.')))
        with patch.object(controller, 'ollama_chat', return_value=response):
            assessment = controller.assess_task('Show the Python version', 'Python 3', evidence, check_file_target=True)
        self.assertEqual(assessment.status, 'satisfied')

    def test_partial_positive_truncation_metadata_and_model_boundary(self):
        with patch.object(controller, 'ollama_chat', return_value=SimpleNamespace(message=SimpleNamespace(content=verdict()))) as model:
            result = controller.assess_task('Locate Store definition', 'a.py:2 defines Store', self.evidence,
                                            reports={'progress': 'claimed done', 'next_action': 'verify'})
        self.assertEqual(result.status, 'satisfied')
        payload = json.loads(model.call_args.kwargs['messages'][1]['content'])
        observation = payload['evidence']['entries'][0]['evidence']
        self.assertEqual(observation['inspection']['range']['returned_start'], 2)
        self.assertFalse(observation['inspection']['coverage']['complete'])
        self.assertTrue(observation['inspection']['truncated'])
        self.assertEqual(observation['inspection']['continuation'], 'next')
        self.assertEqual(payload['unverified_reports_and_plans']['next_action'], 'verify')
        self.assertIn('Partial searches do not prove absence', model.call_args.kwargs['messages'][0]['content'])
        self.assertNotIn('secret', observation['arguments'])

    def test_inference_failure_and_missing_response_fail_closed(self):
        for value in [RuntimeError('offline'), SimpleNamespace(message=SimpleNamespace(content=None))]:
            with patch.object(controller, 'ollama_chat', **({'side_effect': value} if isinstance(value, Exception) else {'return_value': value})):
                self.assertNotEqual(controller.assess_task('goal', 'done', self.evidence).status, 'satisfied')
        with patch.object(controller, 'ollama_chat', return_value=SimpleNamespace(message=SimpleNamespace(content=verdict()))):
            self.assertFalse(controller.is_task_complete('goal', 'done', 'raw content'))


if __name__ == '__main__':
    unittest.main()
