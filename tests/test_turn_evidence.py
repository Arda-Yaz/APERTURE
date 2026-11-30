import json
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from isolation_support import TestTemporaryDirectory, install_guards

install_guards()
import experience
import llm
import memory
import permissions
from context_budget import estimate_request
from inference import InferenceError


def reply(text='', *, calls=(), reason=None):
    return SimpleNamespace(done_reason=reason, message=SimpleNamespace(
        content=text, tool_calls=[SimpleNamespace(function=SimpleNamespace(name=name, arguments=args))
                                  for name, args in calls]))


class TurnEvidenceTests(unittest.TestCase):
    def setUp(self):
        stack = ExitStack()
        self.addCleanup(stack.close)
        root = Path(stack.enter_context(TestTemporaryDirectory()))
        self.workspace = root
        self.memories = memory.MemoryStore(root / 'memory.db')
        self.events = experience.ExperienceStore(root / 'experience.db')
        for module, attr, value in [
            (memory, '_STORE', self.memories), (experience, '_STORE', self.events),
            (experience, '_CURRENT_EPISODE_ID', None),
            (llm, 'ENABLE_DYNAMIC_SELF', False), (llm, 'ENABLE_RELATIONSHIP', False),
            (llm, 'check_permission', lambda *args, **kwargs: True),
            (llm, '_postprocess_answer', lambda *args, **kwargs: None),
            (permissions, 'MODE', 'MEMORY_ASSISTANT'), (permissions, 'WORKSPACE', root),
        ]:
            stack.enter_context(patch.object(module, attr, value))
        stack.enter_context(patch('builtins.print'))

    def save(self, text, source_event_id=None):
        record = self.memories.remember(content=text, category='fact', importance=3, subject='user',
                                        evidence_event_ids=[source_event_id] if source_event_id else [])
        return self.memories.get_by_id(record['id'])

    def recent_events(self, kind):
        return [event for event in self.events.episode_events(experience.get_current_episode_id(), limit=100)
                if event['event_type'] == kind]

    def run_turn(self, user, responses, *, selected=(), require_cli_response=False):
        with patch.object(llm, '_select_memory_ids', return_value=list(selected)), \
                patch.object(llm, 'ollama_chat', side_effect=responses) as actor:
            answer = llm.chat([{'role': 'user', 'content': user}],
                              require_cli_response=require_cli_response)
        return answer, actor

    def prior_tool_result(self, tool_name='read_source', status='error'):
        experience.start_episode()
        turn_id = experience.start_turn('Perform the synthetic operation.')
        call = experience.record_tool_call(turn_id, tool_name=tool_name, arguments={
            'root': str(self.workspace), 'path': 'private-target.txt',
        })
        result = experience.record_tool_result(turn_id, tool_name=tool_name, status=status,
                                               result='Synthetic private tool output')
        experience.end_episode()
        experience.start_episode()
        return call, result

    def test_trace_links_only_supplied_memory_to_the_delivered_turn(self):
        source_turn = experience.start_turn('Synthetic private source text')
        source, = experience.get_turn_events(source_turn)
        contextual = self.save('Amethyst bicycle owner', source['id'])
        searched = self.save('Cobalt motorcycle gearbox')
        ignored = self.save('Cloudberry lantern shade')
        answer, actor = self.run_turn('Synthetic private request', [
            reply(calls=[('search_memory', {'query': 'Cobalt'})]), reply('Synthetic private answer'),
        ], selected=[contextual['id']])
        self.assertEqual(answer, 'Synthetic private answer')
        trace, = self.recent_events('turn_evidence_trace')
        assistant, = self.recent_events('assistant_message')
        result, = self.recent_events('tool_result')
        self.assertEqual(trace['turn_id'], assistant['turn_id'])
        self.assertEqual(trace['event_class'], 'derived')
        self.assertEqual(trace['content'], '')
        data = trace['metadata']
        self.assertEqual(data['assistant_event_id'], assistant['id'])
        self.assertEqual(data['retrieval_path'], 'semantic')
        context, = data['context_memory']
        self.assertEqual(context['memory_id'], contextual['id'])
        self.assertEqual(context['evidence_event_ids'], [source['id']])
        self.assertEqual(context['valid_from'], contextual['valid_from'])
        tool, = data['tool_memory']
        self.assertEqual(tool['memory_id'], searched['id'])
        self.assertEqual(tool['tool_result_event_id'], result['id'])
        self.assertEqual(tool['selection_path'], 'lexical')
        observed_input = actor.call_args.kwargs['messages']
        self.assertIn(contextual['content'], observed_input[0]['content'])
        self.assertIn(searched['content'], observed_input[-1]['content'])
        self.assertTrue(self.memories.forget(contextual['id']))
        self.assertFalse(self.memories.get_by_id(contextual['id'])['active'])
        self.assertTrue(context['active'])
        for value in [ignored['id'], contextual['content'], searched['content'], 'Synthetic private']:
            self.assertNotIn(value, json.dumps(data))

    def test_selector_timeout_records_lexical_fallback_and_actor_timeout_leaves_no_trace(self):
        fallback = self.save('Amber spindle alignment')
        prompt = [{'role': 'user', 'content': 'Amber spindle'}]
        with patch.object(llm, 'ollama_chat', side_effect=[InferenceError('timeout', role='retrieval'),
                                                          reply('Fallback answer')]):
            self.assertEqual(llm.chat(prompt), 'Fallback answer')
        with patch.object(llm, '_select_memory_ids', return_value=[fallback['id']]), \
                patch.object(llm, 'ollama_chat', side_effect=InferenceError('timeout')):
            prompt.append({'role': 'user', 'content': 'A turn timing out'})
            self.assertIn('failed', llm.chat(prompt))
        answer, _ = self.run_turn('A later unrelated turn', [reply('Later answer')])
        self.assertEqual(answer, 'Later answer')
        first, second = self.recent_events('turn_evidence_trace')
        self.assertEqual(first['metadata']['retrieval_path'], 'lexical_fallback')
        record, = first['metadata']['context_memory']
        self.assertEqual(record['memory_id'], fallback['id'])
        self.assertEqual(second['metadata']['retrieval_path'], 'semantic')
        self.assertEqual(second['metadata']['context_memory'], [])
        self.assertEqual(second['metadata']['tool_memory'], [])
        self.assertEqual(second['metadata']['historical_event_ids'], [])
        stopped, = self.recent_events('turn_stopped')
        self.assertNotIn(stopped['turn_id'], [first['turn_id'], second['turn_id']])

    def test_trace_uses_historical_source_ids_from_the_experience_lookup(self):
        previous_episode = experience.start_episode()
        earlier_turn = experience.start_turn('The pale amber spindle was a prior observation.')
        source, = experience.get_turn_events(earlier_turn)
        experience.record_event(event_type='derived_note', event_class='derived', actor='system',
                                turn_id=earlier_turn, content='An amber spindle is a derived hypothesis.')
        experience.end_episode()
        experience.start_episode()
        answer, actor = self.run_turn('Find the amber spindle', [
            reply(calls=[('search_experience', {'query': 'amber spindle'})]), reply('Historical answer'),
        ])
        self.assertEqual(answer, 'Historical answer')
        self.assertIn(llm.search_experience, actor.call_args.kwargs['tools'])
        self.assertEqual(self.recent_events('task_assessment'), [])
        trace, = self.recent_events('turn_evidence_trace')
        result, = self.recent_events('tool_result')
        match, = json.loads(result['content'])['matches']
        self.assertEqual(match['episode_id'], previous_episode)
        self.assertEqual(trace['metadata']['historical_event_ids'], [source['id']])
        self.assertEqual(trace['metadata']['historical_details'], [
            {'event_id': source['id'], 'source': 'experience_search', 'tool_result_event_id': result['id']},
        ])
        self.assertNotIn('amber spindle', json.dumps(trace['metadata']))

    def test_cli_accepts_a_supplied_historical_result_and_keeps_current_state_unverified(self):
        _, previous_result = self.prior_tool_result()
        old_reference = f"{llm.ACTION_STATUS_PREFIX} {previous_result['id']}"
        answer, actor = self.run_turn('What happened in the earlier read?', [
            reply(calls=[('search_experience', {'query': 'read_source', 'speaker': 'tool'})]),
            reply(old_reference),
        ], require_cli_response=True)
        self.assertEqual(answer, ('Earlier tool observation (current state unverified): '
                                  f"read_source: tool error (result {previous_result['id']})"))
        self.assertNotIn('private', actor.call_args.kwargs['messages'][-1]['content'])
        self.assertEqual(self.recent_events('task_assessment'), [])
        trace, = self.recent_events('turn_evidence_trace')
        self.assertIn(previous_result['id'], trace['metadata']['historical_event_ids'])

        fresh, _ = self.run_turn('Can you verify the file now?', [reply(old_reference)],
                                 require_cli_response=True)
        self.assertEqual(fresh, llm.UNVERIFIED_ACTION)

    def test_cli_rejects_call_ids_filtered_tool_results_and_nonsupplied_references(self):
        prior_call, prior_result = self.prior_tool_result()
        _, unauthorized = self.prior_tool_result('run_terminal', 'ok')
        for query, reference in [
            ('read_source', prior_call['id']),
            ('read_source', 'invented_result_id'),
            ('read_source', prior_result['id'] + '\nSynthetic extra claim'),
            ('run_terminal', unauthorized['id']),
            ('unmatched tool', prior_result['id']),
        ]:
            with self.subTest(query=query, reference=reference):
                answer, _ = self.run_turn('What happened earlier?', [
                    reply(calls=[('search_experience', {'query': query, 'speaker': 'tool'})]),
                    reply(f'{llm.ACTION_STATUS_PREFIX} {reference}'),
                ], require_cli_response=True)
                self.assertEqual(answer, llm.UNVERIFIED_ACTION)
        self.assertEqual(self.recent_events('task_assessment'), [])

    def test_bounded_retry_traces_the_budgeted_final_input(self):
        record = self.save('Publisher agreement requires a named witness')
        prepare = llm.prepare_actor_messages
        attempt = 0

        def tighter_retry(messages, tools):
            nonlocal attempt
            attempt += 1
            prepared = prepare(messages, tools)
            if attempt == 1:
                self.assertIn(record['content'], prepared[0]['content'])
                return prepared
            budget = estimate_request(prepared, tools) + llm.ACTOR_OPTIONS['num_predict'] - 1
            return prepare(messages, tools, dict(llm.ACTOR_OPTIONS, num_ctx=budget))

        with patch.object(llm, 'prepare_actor_messages', side_effect=tighter_retry):
            answer, actor = self.run_turn('Explain the agreement', [
                reply('Incomplete', reason='length', calls=[('search_memory', {'query': 'witness'})]),
                reply('Delivered answer'),
            ], selected=[record['id']])
        self.assertEqual(answer, 'Delivered answer')
        self.assertNotIn(record['content'], actor.call_args.kwargs['messages'][0]['content'])
        self.assertEqual(self.recent_events('tool_result'), [])
        trace, = self.recent_events('turn_evidence_trace')
        self.assertIsNone(trace['metadata']['retrieval_path'])
        self.assertEqual(trace['metadata']['context_memory'], [])

    def test_trace_storage_failure_preserves_observed_answer(self):
        def record(**kwargs):
            if kwargs.get('event_type') == 'turn_evidence_trace':
                raise OSError('Synthetic trace write failure')
            return experience.record_event(**kwargs)

        with patch.object(llm, 'record_event', side_effect=record):
            answer, _ = self.run_turn('Explain a simple example', [reply('Delivered answer')])
        self.assertEqual(answer, 'Delivered answer')
        self.assertEqual(self.recent_events('turn_evidence_trace'), [])
        assistant, = self.recent_events('assistant_message')
        self.assertEqual(assistant['content'], answer)


if __name__ == '__main__':
    unittest.main()
