"""Evaluator plumbing only; fake outputs are never conversation-quality evidence."""
import copy
import importlib.util
import json
import sqlite3
import unittest
from contextlib import ExitStack, closing
from pathlib import Path
from unittest.mock import Mock, patch

from isolation_support import install_guards, TestTemporaryDirectory
install_guards()

ROOT = Path(__file__).resolve().parents[1]
spec = importlib.util.spec_from_file_location('english_conversation_eval', ROOT / 'tools/english_conversation_eval.py')
evaluation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(evaluation)


class FakeClient:
    def __init__(self, actor_replies=()):
        self.actor_replies = list(actor_replies)
        self.requests = []

    def chat(self, **kwargs):
        self.requests.append(evaluation.serial(kwargs))
        system = kwargs['messages'][0]['content']
        if kwargs.get('think') is True:
            reply = self.actor_replies.pop(0) if self.actor_replies else 'A fresh English answer.'
            message = {'role': 'assistant', 'content': reply} if isinstance(reply, str) else reply
        elif system.startswith('Select relevant stored memory IDs'):
            message = {'role': 'assistant', 'content': '{"memory_ids": []}'}
        elif 'task' in system.lower() and 'assessment' in system.lower():
            message = {'role': 'assistant', 'content': json.dumps({
                'status': 'insufficient_evidence', 'rationale': 'Fake fixture verdict, not a quality judgment.',
                'evidence_refs': [], 'missing_requirements': []})}
        else:
            message = {'role': 'assistant', 'content': json.dumps({
                'candidate': None, 'user_memory': None, 'self_memory': None, 'state': None})}
        message['thinking'] = 'Unmodified fake thinking for logging verification.'
        return {'model': kwargs['model'], 'message': message, 'done': True,
                'done_reason': 'stop', 'prompt_eval_count': 100, 'eval_count': 19}

    def list(self):
        return {'models': [{'model': 'qwen3.5:4b'}, {'model': 'qwen3:8b'}]}

    def ps(self):
        return {'models': [{'model': 'qwen3.5:4b', 'context_length': 32768}]}

    def show(self, model):
        return {'model': model, 'details': {'fixture': True}}

    def _request_raw(self, method, path):
        if (method, path) != ('GET', '/api/version'):
            raise AssertionError('Unexpected host metadata request')
        result = Mock()
        result.json.return_value = {'version': 'fake-test-only'}
        return result


class StrictSDKClient(FakeClient):
    def chat(self, *, model, messages, options, think, tools=None, format=None):
        if messages[0]['content'].startswith('Select stored memory IDs'):
            candidate = json.loads(messages[-1]['content'])['active_memory_records'][0]
            self.requests.append(evaluation.serial({
                'model': model, 'messages': messages, 'options': options,
                'think': think, 'format': format,
            }))
            return {'model': model, 'message': {'role': 'assistant',
                    'content': json.dumps({'memory_ids': [candidate['id']]})},
                    'done': True, 'done_reason': 'stop'}
        return super().chat(model=model, messages=messages, options=options,
                            think=think, tools=tools, format=format)


class EnglishConversationEvaluationTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.stack.enter_context(patch.object(evaluation.tempfile, 'TemporaryDirectory', TestTemporaryDirectory))
        temporary = TestTemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.manifest_path = self.root / 'manifest.json'
        self.output = self.root / 'runtime'
        self.stack.enter_context(patch('builtins.print'))

    def manifest(self, sessions, **kwargs):
        value = {'study_id': 'fake-plumbing-only', 'language_instruction': 'Respond in English.',
                 'sessions': sessions, **kwargs}
        self.manifest_path.write_text(json.dumps(value, ensure_ascii=False), encoding='utf-8')
        return self.manifest_path

    def session(self, session_id='test', turns=4, **kwargs):
        return {'id': session_id, 'memory_records': [], 'initial_bridge': '',
                'turns': [{'user': f'English fixture input {number}'} for number in range(turns)], **kwargs}

    def full_memories(self):
        with evaluation.isolated_runtime({'id': 'seed', 'memory_records': []}) as (modules, capture):
            modules['memory']._get_store().remember('Kullanıcı sabah çalışmayı tercih ediyor.',
                subject='user', importance=2, source='evaluation_current_fixture',
                evidence_event_ids=['original-reference-is-not-new-evidence'])
            return capture()['databases']['memory']['memories']

    def test_dry_run_has_no_model_calls_no_hidden_fixture_and_unchanged_defaults(self):
        self.manifest([self.session()])
        client = FakeClient()
        plan = evaluation.run_session(self.manifest_path, 'test', turn_count=2,
                                      output_dir=self.output, client=client)
        self.assertEqual(client.requests, [])
        self.assertFalse(plan['inference_performed'])
        self.assertEqual(len(plan['planned_turns']), 2)
        self.assertEqual(plan['initial_snapshot']['databases']['memory']['memories'], [])
        self.assertNotIn('Atlas', json.dumps(plan, ensure_ascii=False))
        self.assertEqual(plan['conditions']['actor_seed'], 'unspecified')
        self.assertEqual(plan['conditions']['actor_options']['num_predict'], 4096)
        self.assertFalse((self.output / 'test.json').exists())
        self.assertFalse((self.output / 'study_calls.json').exists())

    def test_manifest_rejects_casefold_and_ledger_filename_collisions(self):
        for ids in [('Session', 'session'), ('StUdY_CALLS',)]:
            with self.subTest(ids=ids), self.assertRaisesRegex(ValueError, 'case-insensitively unique'):
                evaluation.load_manifest(self.manifest([self.session(session_id) for session_id in ids]))

    def test_live_client_has_fixed_transport_and_only_allows_test_doubles_for_injection(self):
        import ollama

        client = evaluation.local_client(timeout=25)
        self.addCleanup(client._client.close)
        self.assertEqual(str(client._client.base_url).rstrip('/'), evaluation.HOST)
        self.assertFalse(client._client.follow_redirects)
        self.assertFalse(client._client.trust_env)
        self.assertEqual(client._client.timeout.read, 25)
        with self.assertRaisesRegex(ValueError, 'constructed by the evaluator'):
            evaluation.verified_client(client)

    def test_production_reply_replay_uses_the_normal_delivery_protocol(self):
        self.manifest([self.session(turns=1)])
        client = FakeClient(['APERTURE_CONVERSATION: The corrected arrival time is 7 p.m.'])
        state = evaluation.run_session(self.manifest_path, 'test', live=True,
                                       output_dir=self.output, client=client,
                                       production_reply=True, num_ctx=16384)
        self.assertEqual(state['conditions']['reply_path'], 'production')
        self.assertEqual(client.requests[0]['options']['num_ctx'], 16384)
        self.assertTrue(any(isinstance(message.get('content'), str)
                            and 'APERTURE_CONVERSATION:' in message['content']
                            for message in client.requests[0]['messages']))
        self.assertEqual(state['turns'][0]['answer'], 'The corrected arrival time is 7 p.m.')

    def test_resume_rejects_changed_approval_policy_or_retrieval_model(self):
        self.manifest([self.session()])
        client = FakeClient()
        evaluation.run_session(self.manifest_path, 'test', live=True,
                               output_dir=self.output, client=client)
        reflection = evaluation.importlib.import_module('reflection')
        llm = evaluation.importlib.import_module('llm')
        call_count = len(client.requests)
        for module, setting, changed_value in (
            (reflection, 'REQUIRE_REFLECTION_USER_MEMORY_APPROVAL',
             not reflection.REQUIRE_REFLECTION_USER_MEMORY_APPROVAL),
            (llm, 'RETRIEVAL_MODEL', 'other-retrieval-model'),
        ):
            with (self.subTest(setting=setting), patch.object(module, setting, changed_value),
                  self.assertRaisesRegex(ValueError, 'Runtime conditions changed')):
                evaluation.run_session(self.manifest_path, 'test', live=True,
                                       output_dir=self.output, client=client)
        self.assertEqual(len(client.requests), call_count)

    def test_active_memory_uses_semantic_selection_through_the_sdk_boundary(self):
        records = self.full_memories()
        session = self.session(memory_records=records)
        session['turns'] = [{'user': 'When is my favorite time to get things done?'}]
        self.manifest([session])
        client = StrictSDKClient()
        with patch.dict('os.environ', {'APERTURE_INFERENCE_NUM_PREDICT_RETRIEVAL': '128'}):
            state = evaluation.run_session(self.manifest_path, 'test', live=True,
                                           output_dir=self.output, client=client)
        selected, actor = state['calls']
        self.assertEqual((selected['role'], selected['stage'], selected['status']),
                         ('retrieval', 'selector', 'returned'))
        self.assertEqual(selected['request']['options']['num_predict'], 128)
        self.assertNotIn('role', selected['request'])
        self.assertEqual(actor['role'], 'actor')
        self.assertIn(records[0]['content'], actor['request']['messages'][0]['content'])

    def test_comparison_drafts_only_the_final_turn_through_production(self):
        self.manifest([self.session(turns=2)])
        client = FakeClient(['APERTURE_CONVERSATION: Earlier reply.', 'The finished draft.'])
        state = evaluation.run_session(self.manifest_path, 'test', live=True, turn_count=2,
                                       output_dir=self.output, client=client,
                                       production_reply=True, final_mode='draft',
                                       draft_note='Preserve status for this evaluation.')
        first, final = state['turns']
        self.assertEqual((first['mode'], final['mode']), ('chat', 'draft'))
        self.assertEqual(final['answer'], 'The finished draft.')
        self.assertIn({'role': 'assistant', 'content': 'Earlier reply.'}, final['input_messages'])
        request = client.requests[-1]
        self.assertEqual(request['tools'], [])
        self.assertNotIn('Preserve status', str(client.requests[0]['messages']))
        self.assertTrue(request['messages'][0]['content'].endswith('Preserve status for this evaluation.'))
        self.assertEqual(state['calls'][-1]['request']['messages'], request['messages'])
        user_text = final['input']['user']
        self.assertEqual(sum(message['content'] == user_text for message in request['messages']), 1)
        self.assertEqual(sum(message['content'] == user_text for message in state['messages']), 1)
        events = state['snapshot']['databases']['experience']['events']
        user_event = next(event for event in events if event['content'] == user_text)
        self.assertTrue(any(event['turn_id'] == user_event['turn_id']
                            and event['event_type'] == 'assistant_message'
                            and event['content'] == 'The finished draft.' for event in events))

    def test_resume_uses_actual_generated_prefix_and_restores_reflection_episode(self):
        self.manifest([self.session()])
        client = FakeClient(['First genuine fake output.', 'Second genuine fake output.', 'Third genuine fake output.'])
        first = evaluation.run_session(self.manifest_path, 'test', live=True, turn_count=2,
                                       output_dir=self.output, client=client)
        self.assertEqual(first['snapshot']['reflection_counter'], 2)
        episode = first['snapshot']['episode_id']
        second = evaluation.run_session(self.manifest_path, 'test', live=True,
                                        output_dir=self.output, client=client)
        self.assertEqual(second['snapshot']['episode_id'], episode)
        self.assertEqual(second['snapshot']['reflection_counter'], 0)
        self.assertEqual(len(second['turns']), 3)
        self.assertIn({'role': 'assistant', 'content': 'First genuine fake output.'},
                      second['turns'][2]['input_messages'])
        self.assertTrue(any(call['stage'] == 'reflection' for call in second['calls']))
        events = second['snapshot']['databases']['experience']['events']
        self.assertEqual(sum(event['event_type'] == 'user_message' for event in events), 3)
        self.assertEqual(len({event['id'] for event in events}), len(events))
        for call in second['calls']:
            self.assertIn('prompt_eval_count', call['response'])
            self.assertIn('thinking', call['response']['message'])
            self.assertIn('loaded_models_after', call)
            self.assertIn('latency_seconds', call)
        self.assertEqual(second['host_before']['ollama_version']['version'], 'fake-test-only')

    def test_resume_preserves_proposal_and_its_source_for_a_later_decision(self):
        session = self.session(turns=0)
        session['turns'] = [{'user': 'Please remember that I prefer weekly updates on Fridays.'},
                            {'user': 'Thanks for your help.'}]
        self.manifest([session])

        def client():
            call = {'role': 'assistant', 'content': '', 'tool_calls': [
                {'function': {'name': 'save_memory', 'arguments': {
                    'content': 'Arda prefers weekly updates on Fridays.', 'category': 'preference'}}}]}
            return FakeClient([call, 'The proposal is ready for review.', 'You are welcome.'])

        split_client = client()
        first = evaluation.run_session(self.manifest_path, 'test', live=True,
                                       output_dir=self.output, client=split_client)
        resumed = evaluation.run_session(self.manifest_path, 'test', live=True,
                                         output_dir=self.output, client=split_client)
        uninterrupted = evaluation.run_session(self.manifest_path, 'test', live=True, turn_count=2,
                                                output_dir=self.root / 'continuous', client=client())
        initial_proposals = first['snapshot']['databases']['memory']['pending_user_memories']
        self.assertEqual(len(initial_proposals), 1)
        self.assertEqual(resumed['snapshot']['databases']['memory']['pending_user_memories'], initial_proposals)
        for state in (resumed, uninterrupted):
            memory_rows = state['snapshot']['databases']['memory']
            self.assertEqual(memory_rows['memories'], [])
            proposal, = memory_rows['pending_user_memories']
            self.assertEqual(proposal['status'], 'pending')
            events = state['snapshot']['databases']['experience']['events']
            result = next(event for event in events if event['event_type'] == 'tool_result')
            self.assertIn(proposal['id'], result['content'])
            source, = [event for event in events if event['id'] in json.loads(proposal['evidence_event_ids_json'])]
            self.assertEqual((source['event_class'], source['event_type'], source['actor']),
                             ('observed', 'user_message', 'arda'))
            self.assertEqual(source['episode_id'], proposal['source_episode_id'])
            self.assertEqual(source['content'], session['turns'][0]['user'])
            with evaluation.isolated_runtime(session, state['snapshot']) as (modules, capture):
                decision = modules['experience'].record_event(event_type='user_command', event_class='observed',
                    actor='arda', content=f"/memory approve {proposal['id']}")
                store = modules['memory']._get_store()
                approved = store.approve_pending_user_memory(proposal['id'], decision_event_id=decision['id'])
                self.assertEqual((approved['status'], approved['decision_event_id']), ('approved', decision['id']))
                memory, = capture()['databases']['memory']['memories']
                self.assertEqual(memory['id'], approved['resulting_memory_id'])
                self.assertEqual(json.loads(memory['evidence_event_ids_json']), [source['id']])

    def test_legacy_snapshot_reports_missing_proposals_before_hash_check(self):
        self.manifest([self.session()])
        client = FakeClient()
        state = evaluation.run_session(self.manifest_path, 'test', live=True,
                                       output_dir=self.output, client=client)
        path = self.output / 'test.json'
        del state['snapshot']['databases']['memory']['pending_user_memories']
        state['conditions']['evaluator_sha256'] = 'legacy-evaluator-hash'
        path.write_text(json.dumps(state), encoding='utf-8')
        old_contents = path.read_bytes()
        call_count = len(client.requests)
        for live in (False, True):
            with self.subTest(live=live), self.assertRaisesRegex(ValueError, 'Legacy snapshot lacks memory proposal history'):
                evaluation.run_session(self.manifest_path, 'test', live=live,
                                       output_dir=self.output, client=client)
        self.assertEqual(path.read_bytes(), old_contents)
        self.assertEqual(len(client.requests), call_count)

    def test_original_memory_ids_provenance_lifecycle_and_translation_only_clone_preserved(self):
        original = self.full_memories()
        translated = copy.deepcopy(original)
        translated[0]['content'] = 'The user prefers working in the morning.'
        translated[0]['normalized_content'] = 'the user prefers working in the morning.'
        self.manifest([self.session('original', memory_records=original),
                       self.session('translated', memory_records=translated)])
        for session_id, expected in (('original', original), ('translated', translated)):
            state = evaluation.run_session(self.manifest_path, session_id, live=True,
                output_dir=self.output, client=FakeClient(['An English answer.']))
            self.assertEqual(state['snapshot']['databases']['memory']['memories'], expected)
            self.assertEqual(state['calls'][0]['stage'], 'selector')
            supplied = json.loads(state['calls'][0]['request']['messages'][-1]['content'])
            self.assertEqual(supplied['active_memory_records'][0]['id'], original[0]['id'])
        differences = {key for key in original[0] if original[0][key] != translated[0][key]}
        self.assertEqual(differences, {'content', 'normalized_content'})

    def test_deferred_followup_requires_explicit_override_and_records_original_reason(self):
        session = self.session(turns=0)
        session['turns'] = [{'user': 'Original first question'},
                            {'user': 'Why did you say that?', 'deferred': True, 'source_event_id': 'historical'}]
        self.manifest([session])
        client = FakeClient(['First output.', 'Adapted follow-up output.'])
        first = evaluation.run_session(self.manifest_path, 'test', live=True, turn_count=2,
                                       output_dir=self.output, client=client)
        self.assertEqual(len(first['turns']), 1)
        self.assertEqual(first['next_manifest_index'], 1)
        second = evaluation.run_session(self.manifest_path, 'test', live=True,
            next_user={'user': 'Could you explain your actual answer?', 'reason': 'The original follow-up assumes an absent claim.',
                       'original_user': 'Why did you say that?'}, output_dir=self.output, client=client)
        recorded = second['turns'][1]['input']
        self.assertTrue(recorded['adaptation'])
        self.assertEqual(recorded['original_manifest_turn']['source_event_id'], 'historical')
        self.assertIn('absent claim', recorded['reason'])

    def test_environmental_tool_denied_and_original_tool_schema_logged(self):
        import permissions

        self.manifest([self.session()])
        call = {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': 'run_terminal', 'arguments': {'command': 'never execute'}}}]}
        with patch.object(permissions, 'MODE', 'MEMORY_ASSISTANT'):
            state = evaluation.run_session(self.manifest_path, 'test', live=True,
                output_dir=self.output, client=FakeClient([call, 'The evaluation blocked that tool.']))
        self.assertEqual(state['turns'][0]['tools'], [])
        events = state['snapshot']['databases']['experience']['events']
        result, = [event for event in events if event['event_type'] == 'tool_result']
        metadata = json.loads(result['metadata_json'])
        self.assertEqual(metadata['status'], 'permission_denied')
        self.assertEqual(metadata['tool_name'], 'run_terminal')
        schemas = state['calls'][0]['request']['tools']
        self.assertNotIn('run_terminal', [schema['function']['name'] for schema in schemas])
        self.assertTrue(any(call['stage'] == 'task_controller' for call in state['calls']))
        self.assertNotIn('seed', state['calls'][0]['request']['options'])

    def test_evaluator_intersects_production_permission_and_never_answers_asks(self):
        with evaluation.isolated_runtime({'id': 'load-permissions', 'memory_records': []}):
            permissions = __import__('permissions')
        session = self.session()
        session['turns'][0]['allow_forget'] = True
        self.manifest([session])
        call = {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': 'forget_memory', 'arguments': {'memory_id': 'never-authorized'}}}]}
        with patch.object(permissions, 'MODE', 'SAFE'), patch('builtins.input', side_effect=AssertionError('No real asks')):
            state = evaluation.run_session(self.manifest_path, 'test', live=True, output_dir=self.output,
                                           client=FakeClient([call, 'The evaluator denied this action.']))
        self.assertEqual(state['conditions']['permission_mode'], 'SAFE')
        self.assertEqual(state['turns'][0]['tools'][0]['status'], 'denied')
        self.assertEqual(state['turns'][0]['tools'][0]['tool'], 'forget_memory')

    def test_virtual_read_has_exact_source_bytes_unknown_paths_fail_and_snapshot_valid(self):
        self.manifest([self.session(virtual_files={'app/persona.py': 'original virtual source\n'})])
        call = {'role': 'assistant', 'content': '', 'tool_calls': [
            {'function': {'name': 'read_file', 'arguments': {'path': 'app/persona.py'}}}]}
        # Exercise the retained advanced tool schema against virtual bytes only.
        # Default production dispatch denies this legacy general-file tool.
        with evaluation.isolated_runtime({'id': 'load-permissions', 'memory_records': []}):
            permissions = __import__('permissions')
        with patch.object(permissions, 'MODE', 'AUTONOMOUS'):
            state = evaluation.run_session(self.manifest_path, 'test', live=True,
                output_dir=self.output, client=FakeClient([call, 'I read the supplied fixture.']))
        self.assertEqual(state['turns'][0]['tools'][0]['result'], 'original virtual source\n')
        self.assertEqual(state['turns'][0]['tools'][0]['status'], 'virtual_fixture')
        self.assertTrue(evaluation._virtual_read('read_file', {'path': 'C:/private.txt'}, {}).startswith('TOOL_ERROR'))
        self.assertTrue(evaluation._virtual_read('read_file', {'path': '../secret'}, {'../secret': 'never'}).startswith('TOOL_ERROR'))
        snapshot = json.loads(evaluation._virtual_read('snapshot_text', {'path': 'test.txt'}, {'test.txt': 'é'}))
        self.assertEqual(snapshot['byte_size'], 2)
        self.assertEqual(snapshot['content'], 'é')

    def test_virtual_dot_roots_and_absolute_persona_aliases_use_only_supplied_fixtures(self):
        files = {'app/persona.py': 'Exact original fixture bytes\n'}
        aliases = ['C:\\Historical\\Aperture']
        for directory in ('.', str(ROOT), str(ROOT) + '\\.', 'c:\\historical\\aperture\\.'):
            with self.subTest(directory=directory):
                result = evaluation._virtual_read('list_directory', {'path': directory}, files, aliases)
                self.assertEqual(result, '[DIR] app')
        for path in ('app\\persona.py', str(ROOT) + '\\APP\\PERSONA.PY',
                     'C:\\Historical\\Aperture\\app\\persona.py', 'app/persona.py.'):
            self.assertEqual(evaluation._virtual_read('read_file', {'path': path}, files, aliases), files['app/persona.py'])
        self.assertEqual(evaluation._virtual_read('list_directory', {'path': 'app'}, files, aliases), '[FILE] persona.py')
        self.assertTrue(evaluation._virtual_read('read_file',
            {'path': 'C:\\Elsewhere\\app\\persona.py'}, files, aliases).startswith('TOOL_ERROR'))
        self.assertTrue(evaluation._virtual_read('read_file',
            {'path': 'app\\..\\app\\persona.py'}, files, aliases).startswith('TOOL_ERROR'))

    def test_global_call_cap_counts_all_sessions_and_errors_without_excess_inference(self):
        self.manifest([self.session('one'), self.session('two')], max_model_calls=1)
        client = FakeClient(['One allowed answer.'])
        evaluation.run_session(self.manifest_path, 'one', live=True, output_dir=self.output, client=client)
        second = evaluation.run_session(self.manifest_path, 'two', live=True, output_dir=self.output, client=client)
        self.assertEqual(len(client.requests), 1)
        self.assertEqual(second['turns'][0]['status'], 'error')
        self.assertIn('budget exhausted', second['turns'][0]['error'])
        ledger = json.loads((self.output / 'study_calls.json').read_text(encoding='utf-8'))
        self.assertEqual(len(ledger['calls']), 1)

    def test_minimal_reuses_actual_prefix_options_and_has_no_tools_memory_or_cognition(self):
        self.manifest([self.session()])
        client = FakeClient(['Prior generated English response.', 'Original second response.'])
        with evaluation.isolated_runtime({'id': 'setup'}) as (modules, _):
            llm = modules['llm']
        with (patch.object(llm, 'MODEL', 'recorded-actor:fixture'),
              patch.object(llm, 'ACTOR_OPTIONS', dict(llm.ACTOR_OPTIONS, seed=7)),
              patch.dict('os.environ', {'APERTURE_INFERENCE_NUM_PREDICT_ACTOR': '384'})):
            state = evaluation.run_session(self.manifest_path, 'test', live=True, turn_count=2,
                                           output_dir=self.output, client=client, num_ctx=16384)
        baseline = evaluation.run_minimal(self.manifest_path, 'test', 2, live=True,
            output_dir=self.output, client=FakeClient(['Minimal response.']))
        request = baseline['request']
        self.assertEqual(request['messages'][1:], state['turns'][1]['input_messages'][1:])
        self.assertEqual(request['tools'], [])
        self.assertEqual(request['model'], 'recorded-actor:fixture')
        self.assertEqual(request['options'], client.requests[1]['options'])
        self.assertEqual(request['options']['seed'], 7)
        self.assertEqual(request['options']['num_ctx'], 16384)
        self.assertEqual(request['options']['num_predict'], 384)
        self.assertTrue(request['think'])
        self.assertNotIn('<ACTOR_MEMORY>', str(request))
        self.assertEqual(baseline['response']['message']['content'], 'Minimal response.')
        self.assertTrue(any('unavailable' in item for item in baseline['interventions']))

    def test_minimal_requires_actual_recorded_actor_request(self):
        self.manifest([self.session()])
        evaluation.run_session(self.manifest_path, 'test', live=True,
                               output_dir=self.output, client=FakeClient())
        path = self.output / 'test.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state['calls'] = []
        path.write_text(json.dumps(state), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'no recorded actor request'):
            evaluation.run_minimal(self.manifest_path, 'test', 1, output_dir=self.output)

    def test_raw_turkish_answer_preserved_and_flagged_without_retry_or_translation(self):
        self.manifest([self.session()])
        client = FakeClient(['Türkçe özgün yanıt.'])
        state = evaluation.run_session(self.manifest_path, 'test', live=True,
                                       output_dir=self.output, client=client)
        self.assertEqual(state['turns'][0]['answer'], 'Türkçe özgün yanıt.')
        self.assertEqual(len(client.requests), 1)
        self.assertTrue(state['turns'][0]['language_review']['contains_turkish_specific_characters'])
        self.assertFalse(state['turns'][0]['language_review']['automatic_translation'])

    def test_unregistered_sqlite_and_production_output_fail_closed(self):
        with self.assertRaisesRegex(AssertionError, 'registered evaluation temporary directory'):
            with evaluation.isolated_runtime({'id': 'guard', 'memory_records': []}):
                with closing(sqlite3.connect(ROOT / 'data' / 'aperture_memory.db')):
                    pass
        self.manifest([self.session()])
        with self.assertRaisesRegex(ValueError, 'production data'):
            evaluation.run_session(self.manifest_path, 'test', output_dir=ROOT / 'data')

    def test_pending_interrupted_turn_cannot_automatically_replay(self):
        self.manifest([self.session()])
        evaluation.run_session(self.manifest_path, 'test', live=True,
                               output_dir=self.output, client=FakeClient())
        path = self.output / 'test.json'
        state = json.loads(path.read_text(encoding='utf-8'))
        state['turns'][-1]['status'] = 'pending'
        path.write_text(json.dumps(state), encoding='utf-8')
        with self.assertRaisesRegex(ValueError, 'automatic replay is forbidden'):
            evaluation.run_session(self.manifest_path, 'test', live=True,
                                   output_dir=self.output, client=FakeClient())


if __name__ == '__main__':
    unittest.main()
