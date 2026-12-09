"""Serial, resumable English conversations through the actual APERTURE actor.

No application imports or inference occur at import time. Only --live sends
requests, exclusively to the existing localhost Ollama service. Tool schemas
stay unchanged; environmental dispatch is denied or serves explicit virtual
fixtures. Results are observations for manual review, never model self-grades.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib
import json
import os
import sqlite3
import sys
import tempfile
import time
from contextlib import ExitStack, closing, contextmanager, nullcontext
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
HOST = 'http://127.0.0.1:11434'
MAX_CALLS = 180
MAX_TURNS = 8
TABLES = {'memory': ('memories', 'pending_user_memories'), 'experience': ('episodes', 'events'),
          'goals': ('goals', 'actions')}
SAFE_MEMORY_TOOLS = {'save_memory', 'save_self_memory', 'search_memory',
                     'forget_memory', 'recall_recent_activity'}
VIRTUAL_READ_TOOLS = {'read_file', 'list_directory', 'read_source', 'snapshot_text'}


def digest(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True).encode('utf-8')).hexdigest()


def serial(value):
    if isinstance(value, str):
        return str(value)
    if hasattr(value, 'model_dump'):
        return serial(value.model_dump(mode='json', exclude_none=True))
    if isinstance(value, dict):
        return {str(key): serial(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [serial(item) for item in value]
    if callable(value):
        from ollama._utils import convert_function_to_tool
        return serial(convert_function_to_tool(value))
    if hasattr(value, '__dict__'):
        return serial(vars(value))
    return value


def save_json(path, value):
    # The coordinator serializes runs; a study lock additionally prevents two
    # processes from spending the same model-call allowance concurrently.
    temporary = path.with_suffix(path.suffix + '.pending')
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    temporary.replace(path)


def load_manifest(path):
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data.get('study_id'), str) or not data['study_id']:
        raise ValueError('Manifest requires study_id.')
    if data.get('language_instruction', 'Respond in English.') != 'Respond in English.':
        raise ValueError('The uniform evaluation instruction must be Respond in English.')
    sessions = data.get('sessions', [])
    if not isinstance(sessions, list) or not 1 <= len(sessions) <= 24:
        raise ValueError('Manifest requires 1–24 session definitions.')
    ids = [item.get('id') if isinstance(item, dict) else None for item in sessions]
    if any(not isinstance(item, str) or not item
           or any(character not in 'abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789_-' for character in item)
           for item in ids):
        raise ValueError('Session IDs must be unique safe filenames.')
    folded_ids = {item.casefold() for item in ids}
    if len(folded_ids) != len(ids) or 'study_calls' in folded_ids:
        raise ValueError('Session IDs must be case-insensitively unique and cannot be study_calls.')
    limit = data.get('max_model_calls', MAX_CALLS)
    if type(limit) is not int or not 1 <= limit <= MAX_CALLS:
        raise ValueError('Study model-call limit must be 1–180.')
    return path, data


@contextmanager
def study_files(manifest_path, session_id, output_dir=None):
    manifest_path, manifest = load_manifest(manifest_path)
    session = next((item for item in manifest['sessions'] if item['id'] == session_id), None)
    if session is None:
        raise ValueError('Unknown session ID.')
    output = Path(output_dir).resolve() if output_dir else manifest_path.parent / 'runtime'
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Evaluation output under production data is forbidden.')
    output.mkdir(parents=True, exist_ok=True)
    lock = output / 'study.lock'
    handle = os.open(lock, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    os.close(handle)
    try:
        ledger_path = output / 'study_calls.json'
        ledger = json.loads(ledger_path.read_text(encoding='utf-8')) if ledger_path.exists() else {
            'study_id': manifest['study_id'], 'calls': []}
        if ledger.get('study_id') != manifest['study_id']:
            raise ValueError('Output directory belongs to a different study.')
        yield manifest_path, manifest, session, output, ledger_path, ledger
    finally:
        lock.unlink()


def _insert_records(connection, table, records):
    allowed = {row[1] for row in connection.execute(f'PRAGMA table_info({table})')}
    for original in records:
        record = {key: value for key, value in original.items() if key in allowed or key == 'rowid'}
        if table == 'memories' and 'evidence_event_ids_json' not in record and 'evidence_event_ids' in original:
            record['evidence_event_ids_json'] = json.dumps(original['evidence_event_ids'], ensure_ascii=False)
        # Full records must supply their original identity/lifecycle/provenance.
        if table == 'memories' and allowed - set(record):
            raise ValueError('Memory fixture must contain complete original database rows: ' + str(sorted(allowed - set(record))))
        columns = list(record)
        connection.execute(f'INSERT INTO {table} ({", ".join(columns)}) VALUES ({", ".join("?" for _ in columns)})',
                           [record[column] for column in columns])


@contextmanager
def isolated_runtime(session, snapshot=None):
    """Install guards before importing app modules; all stores are temporary."""
    if snapshot is not None and 'pending_user_memories' not in snapshot['databases']['memory']:
        raise ValueError(
            'Legacy snapshot lacks memory proposal history. Start the evaluation in a fresh output directory.'
        )
    with tempfile.TemporaryDirectory(prefix='aperture-english-eval-') as directory, ExitStack() as stack:
        directory = Path(directory).resolve()
        if directory.is_relative_to((ROOT / 'data').resolve()):
            raise ValueError('Temporary fixture cannot be production data.')
        original_connect, original_mkdir = sqlite3.connect, Path.mkdir
        violations = []

        def connect(database, *args, **kwargs):
            value = os.fsdecode(os.fspath(database))
            if value == ':memory:' or value.startswith('file:') or kwargs.get('uri') or not Path(value).resolve().is_relative_to(directory):
                violations.append('SQLite access outside registered evaluation temporary directory: ' + value)
                raise AssertionError(violations[-1])
            return original_connect(database, *args, **kwargs)

        def mkdir(path, *args, **kwargs):
            if path.resolve().is_relative_to((ROOT / 'data').resolve()):
                violations.append('Production data directory initialization blocked')
                raise AssertionError(violations[-1])
            return original_mkdir(path, *args, **kwargs)

        stack.enter_context(patch.object(sqlite3, 'connect', connect))
        stack.enter_context(patch.object(sqlite3.dbapi2, 'connect', connect))
        stack.enter_context(patch.object(Path, 'mkdir', mkdir))
        stack.enter_context(patch.object(sys, 'dont_write_bytecode', True))
        sys.path.insert(0, str(ROOT / 'app'))
        stack.callback(sys.path.remove, str(ROOT / 'app'))
        modules = {name: importlib.import_module(name) for name in (
            'memory', 'experience', 'goals', 'llm', 'reflection', 'self_state', 'relationship', 'task_controller')}
        stores = {name: getattr(modules[name], {'memory': 'MemoryStore', 'experience': 'ExperienceStore',
                                              'goals': 'GoalStore'}[name])(directory / (name + '.db'))
                  for name in TABLES}
        for name, store in stores.items():
            stack.enter_context(patch.object(modules[name], '_STORE', store))
        if snapshot:
            for name, tables in TABLES.items():
                with closing(sqlite3.connect(stores[name].db_path)) as connection, connection:
                    for table in tables:
                        _insert_records(connection, table, snapshot['databases'][name][table])
        else:
            with closing(sqlite3.connect(stores['memory'].db_path)) as connection, connection:
                _insert_records(connection, 'memories', session.get('memory_records', []))
        episode = snapshot['episode_id'] if snapshot else None
        stack.enter_context(patch.object(modules['experience'], '_CURRENT_EPISODE_ID', episode))
        stack.enter_context(patch.object(modules['reflection'], '_casual_turns_since_reflection',
                                        snapshot['reflection_counter'] if snapshot else 0))
        for name, factory in (('self_state', 'empty_self_state'), ('relationship', 'empty_relationship_state')):
            state = snapshot[name] if snapshot else getattr(modules[name], factory)()
            stack.enter_context(patch.object(modules[name], '_CURRENT_STATE', copy.deepcopy(state)))
        if not snapshot:
            modules['experience'].start_episode(metadata={'evaluation': 'english_conversation',
                'session_id': session['id'], 'memory_fixture': 'current-state reconstruction, not historical snapshot',
                'model': modules['llm'].MODEL})

        def capture():
            databases = {}
            for name, tables in TABLES.items():
                with closing(sqlite3.connect(stores[name].db_path)) as connection:
                    connection.row_factory = sqlite3.Row
                    databases[name] = {table: [dict(row) for row in connection.execute(
                        f'SELECT rowid, * FROM {table} ORDER BY rowid')] for table in tables}
            return {'databases': databases, 'episode_id': modules['experience']._CURRENT_EPISODE_ID,
                    'reflection_counter': modules['reflection']._casual_turns_since_reflection,
                    'self_state': copy.deepcopy(modules['self_state']._CURRENT_STATE),
                    'relationship': copy.deepcopy(modules['relationship']._CURRENT_STATE)}
        yield modules, capture
        if violations:
            raise AssertionError('Evaluation isolation violations: ' + '; '.join(violations))


def runtime_conditions(modules):
    from config import INFERENCE_ROLES, resolve_inference_settings

    llm = modules['llm']
    inference = {role: resolve_inference_settings(role) for role in INFERENCE_ROLES}
    return {'actor_model': llm.MODEL, 'actor_options': copy.deepcopy(llm.ACTOR_OPTIONS),
            'actor_think': True, 'actor_seed': llm.ACTOR_OPTIONS.get('seed', 'unspecified'),
            'retrieval_model': llm.RETRIEVAL_MODEL,
            'reflection_requires_approval': modules['reflection'].REQUIRE_REFLECTION_USER_MEMORY_APPROVAL,
            'permission_mode': importlib.import_module('permissions').MODE,
            'flags': {name: getattr(llm, name) for name in (
                'ENABLE_DYNAMIC_SELF', 'ENABLE_RELATIONSHIP', 'ENABLE_SELF_CONSOLIDATION')},
            'module_models': {name: module.MODEL for name, module in modules.items() if hasattr(module, 'MODEL')},
            'inference_limits': {role: {'num_predict': settings.num_predict, 'retries': settings.retries}
                                 for role, settings in inference.items()},
            'evaluator_sha256': hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            'source_sha256': {str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
                              for path in sorted((ROOT / 'app').glob('*.py'))},
            'language_instruction': 'Respond in English.',
            'context_estimation': 'production conservative UTF-8 byte estimate, not exact tokenization',
            'virtual_read_limitations': 'read_source uses virtual text line pagination; no production filesystem cursor or source-change verification',
            'tool_intervention': 'original schemas; only temporary memory/experience and explicit virtual reads; other dispatch denied'}


def _virtual_read(name, args, files, root_aliases=None):
    path = str(args.get('path', ''))
    root = str(args.get('root', ''))
    def normalize(value):
        parts = []
        for part in str(value).replace('\\', '/').split('/'):
            if not part or part == '.':
                continue
            if part.rstrip(' ') == '..':
                raise ValueError('path traversal')
            part = part.rstrip(' .')
            if not part:
                raise ValueError('ambiguous dot path')
            parts.append(part.casefold())
        return '/'.join(parts)
    try:
        aliases = sorted({normalize(alias) for alias in [str(ROOT)] + list(root_aliases or [])}, key=len, reverse=True)
        def relative(value):
            normalized = normalize(value)
            for alias in aliases:
                if normalized == alias:
                    return ''
                if normalized.startswith(alias + '/'):
                    return normalized[len(alias) + 1:]
            if str(value).replace('\\', '/').startswith('/') or (len(normalized) > 1 and normalized[1] == ':'):
                raise ValueError('unmapped absolute root')
            return normalized
        normalized_files = {relative(key): key for key in files}
        requested = relative(path)
        if root:
            base = relative(root)
            requested = (base + '/' + requested).strip('/')
        key = normalized_files.get(requested)
    except ValueError:
        return 'TOOL_ERROR: Evaluation rejects traversal or an unmapped absolute root.'
    if name == 'list_directory':
        prefix = requested + '/' if requested else ''
        children = {}
        for item in normalized_files:
            if item.startswith(prefix):
                remainder = item[len(prefix):]
                if remainder:
                    child, _, rest = remainder.partition('/')
                    children[child] = 'DIR' if rest else 'FILE'
        if not children:
            return 'TOOL_ERROR: No explicitly mapped virtual directory.'
        return '\n'.join(f'[{children[item]}] {item}' for item in sorted(children))
    if key is None:
        return 'TOOL_ERROR: Evaluation has no virtual fixture for this exact path.'
    value = files[key]
    content = value['content'] if isinstance(value, dict) else value
    if not isinstance(content, str):
        return 'TOOL_ERROR: Invalid virtual fixture content.'
    if name == 'read_file':
        limit = max(1, min(int(args.get('max_chars', 50000)), 50000))
        return content[:limit] + ('\n[EVALUATION_VIRTUAL_READ_TRUNCATED]' if len(content) > limit else '')
    if name == 'snapshot_text':
        raw = content.encode('utf-8')
        if len(raw) > 4096:
            return 'TOOL_ERROR: Virtual snapshot exceeds production text byte bound.'
        return json.dumps({'tool': name, 'status': 'ok', 'effects': 'none', 'complete': True,
            'root': root or 'evaluation_virtual_root', 'path': path, 'content': content,
            'encoding': 'utf-8', 'byte_size': len(raw), 'fingerprint': hashlib.sha256(raw).hexdigest(),
            'fingerprint_algorithm': 'sha256'}, ensure_ascii=False)
    lines = content.splitlines(keepends=True)
    start, count = max(1, int(args.get('start_line', 1))), max(1, min(int(args.get('line_count', 100)), 200))
    end = min(len(lines), start - 1 + count)
    return json.dumps({'tool': name, 'status': 'ok', 'root': root or 'evaluation_virtual_root', 'path': path,
        'content': ''.join(lines[start - 1:end]), 'range': {'start_line': start, 'end_line': end},
        'coverage': {'complete': end == len(lines), 'eof': end == len(lines)},
        'continuation': None if end == len(lines) else {'start_line': end + 1},
        'evaluation_virtual_fixture': True}, ensure_ascii=False)


@contextmanager
def safe_tools(llm, session, turn, log):
    originals = dict(llm.TOOL_MAP)
    original_permission = llm.check_permission
    permissions = importlib.import_module('permissions')
    files = session.get('virtual_files', {})
    allowed = SAFE_MEMORY_TOOLS | VIRTUAL_READ_TOOLS
    if not turn.get('allow_forget', False):
        allowed = allowed - {'forget_memory'}
    def permission(name, target='', *, arguments=None):
        # The evaluator only narrows production authority. Interactive asks are
        # denied rather than answered on the user's behalf.
        ok = name in allowed and original_permission(name, target, arguments=arguments)
        if not ok:
            log.append({'tool': name, 'target': target, 'status': 'denied',
                        'reason': 'evaluation sandbox; any production user-denial wording is a safety intervention'})
        return ok
    def wrapper(name):
        def invoke(**args):
            record = {'tool': name, 'arguments': serial(args)}
            log.append(record)
            if name not in allowed:
                result = 'TOOL_ERROR: Evaluation sandbox denies this dispatch.'
                record['status'] = 'denied'
            else:
                result = (_virtual_read(name, args, files, session.get('virtual_root_aliases')) if name in VIRTUAL_READ_TOOLS
                          else originals[name](**args))
                record['status'] = 'virtual_fixture' if name in VIRTUAL_READ_TOOLS else 'temporary_store'
            record['result'] = str(result)
            return result
        return invoke
    with patch.dict(llm.TOOL_MAP, {name: wrapper(name) for name in originals}), \
         patch.object(permissions, 'ask', return_value=False), \
         patch.object(llm, 'check_permission', side_effect=permission):
        yield


def local_client(*, timeout=120):
    import ollama
    client = ollama.Client(host=HOST, timeout=timeout, follow_redirects=False, trust_env=False)
    if str(client._client.base_url).rstrip('/') != HOST:
        raise ValueError('Only the fixed 127.0.0.1 Ollama endpoint is permitted.')
    return client


def verified_client(client=None):
    import ollama
    if client is None:
        return local_client()
    if isinstance(client, ollama.Client):
        raise ValueError('Live Ollama transport must be constructed by the evaluator. Inject a test double for isolated tests.')
    return client


def host_metadata(client, models):
    result = {'host': HOST, 'timeout_seconds': 120}
    for key, invoke in (
        ('installed_models', lambda: client.list()),
        ('loaded_models', lambda: client.ps()),
        ('model_info', lambda: {model: serial(client.show(model)) for model in sorted(set(models))}),
        ('ollama_version', lambda: client._request_raw('GET', '/api/version').json()),
    ):
        try:
            result[key] = serial(invoke())
        except Exception as exc:
            result[key + '_error'] = f'{type(exc).__name__}: {exc}'
    return result


@contextmanager
def captured_inference(client, state, ledger, persist, max_calls, *, num_ctx=None, draft_note=''):
    import inference
    import ollama

    send = client.chat

    def unexpected(*args, **kwargs):
        raise AssertionError('Uncaptured model inference is forbidden.')

    class RecordingClient:
        def __init__(self, role):
            self.role = role

        def chat(self, **kwargs):
            if len(ledger['calls']) >= max_calls:
                raise RuntimeError('Study model-call budget exhausted before inference.')
            if num_ctx is not None:
                kwargs['options'] = dict(kwargs.get('options') or {}, num_ctx=num_ctx)
            if draft_note and self.role == 'actor' and state['turns'][-1]['mode'] == 'draft':
                system, *turn_history = kwargs['messages']
                kwargs['messages'] = [
                    {**system, 'content': system['content'] + '\n\n' + draft_note}, *turn_history,
                ]
            stage = 'selector' if self.role == 'retrieval' else self.role
            module_name = 'llm' if self.role in {'actor', 'retrieval'} else self.role
            record = {'id': len(ledger['calls']) + 1, 'session_id': state['session_id'],
                'turn': len(state['turns']), 'module': module_name, 'stage': stage,
                'role': self.role, 'request': serial(kwargs), 'positional_arguments': [], 'status': 'pending'}
            ledger['calls'].append({'id': record['id'], 'session_id': state['session_id'], 'stage': stage})
            state['calls'].append(record)
            persist()
            started = time.perf_counter()
            try:
                response = send(**kwargs)
                if isinstance(response, dict):
                    response = ollama.ChatResponse.model_validate(response)
                record['response'] = serial(response)
                record['status'] = 'returned'
                return response
            except Exception as exc:
                record['status'] = 'error'
                record['error'] = f'{type(exc).__name__}: {exc}'
                raise
            finally:
                record['latency_seconds'] = round(time.perf_counter() - started, 4)
                try:
                    record['loaded_models_after'] = serial(client.ps())
                except Exception as exc:
                    record['loaded_models_after_error'] = f'{type(exc).__name__}: {exc}'
                persist()

    with ExitStack() as stack:
        stack.enter_context(patch.object(ollama, 'chat', side_effect=unexpected))
        stack.enter_context(patch.object(ollama.Client, 'chat', side_effect=unexpected))
        stack.enter_context(patch.object(ollama.AsyncClient, 'chat', side_effect=unexpected))
        stack.enter_context(patch.object(
            inference, '_open_client', side_effect=lambda settings, role: nullcontext(RecordingClient(role))))
        yield


def _next_turn(session, index, override=None):
    originals = session.get('turns', [])
    original = originals[index] if index < len(originals) else None
    if override is not None:
        data = copy.deepcopy(override)
        if isinstance(data, str):
            data = {'user': data}
        data['original_manifest_turn'] = original
        if original is not None and data.get('user') != (original.get('user') if isinstance(original, dict) else original):
            data['adaptation'] = True
        return data
    if original is None:
        return None
    return {'user': original} if isinstance(original, str) else copy.deepcopy(original)


def run_session(manifest_path, session_id, *, live=False, next_user=None, turn_count=1,
                output_dir=None, client=None, production_reply=False, num_ctx=None, system_note='',
                final_mode='chat', draft_note=''):
    """Run N NEW turns, or one explicit adapted input; never invent follow-ups."""
    if type(turn_count) is not int or not 1 <= turn_count <= MAX_TURNS:
        raise ValueError('turn_count must be 1–8 new turns.')
    if next_user is not None and turn_count != 1:
        raise ValueError('next_user overrides exactly one next turn.')
    if num_ctx is not None and (type(num_ctx) is not int or not 4096 <= num_ctx <= 32768):
        raise ValueError('Context override must be 4096..32768 tokens.')
    if final_mode not in {'chat', 'draft'} or (final_mode == 'draft' and not production_reply):
        raise ValueError('Draft comparison requires the production reply path.')
    if draft_note and final_mode != 'draft':
        raise ValueError('A draft note requires the final draft mode.')
    with study_files(manifest_path, session_id, output_dir) as (manifest_path, manifest, session, output, ledger_path, ledger):
        path = output / (session_id + '.json')
        state = json.loads(path.read_text(encoding='utf-8')) if path.exists() else None
        if state and state['fixture_sha256'] != digest(session):
            raise ValueError('Session fixture changed; use a new session ID instead of rewriting history.')
        if state and any(turn.get('status') == 'pending' for turn in state['turns']):
            raise ValueError('Interrupted pending turn requires coordinator reconciliation; automatic replay is forbidden.')
        with (isolated_runtime(session, state.get('snapshot') if state else None) as (modules, capture),
              ExitStack() as settings):
            if num_ctx is not None:
                actor = modules['llm']
                settings.enter_context(patch.object(
                    actor, 'ACTOR_OPTIONS', dict(actor.ACTOR_OPTIONS, num_ctx=num_ctx)))
            conditions = runtime_conditions(modules)
            conditions['reply_path'] = 'production' if production_reply else 'direct_actor'
            conditions['transport_context_tokens'] = num_ctx
            conditions['system_note_sha256'] = digest(system_note)
            conditions['draft_note_sha256'] = digest(draft_note)
            conditions['final_mode'] = final_mode
            if state and state['conditions'] != conditions:
                raise ValueError('Runtime conditions changed during resumed session.')
            if state is None:
                messages = importlib.import_module('main').initial_messages(use_previous_episode=False)
                system = messages[0]['content']
                if system_note:
                    system += '\n\n' + system_note
                if session.get('initial_bridge'):
                    system += '\n\n' + session['initial_bridge']
                system += '\n\nRespond in English.'
                messages[0]['content'] = system
                state = {'study_id': manifest['study_id'], 'session_id': session_id,
                    'fixture_sha256': digest(session), 'fixture': session, 'conditions': conditions,
                    'memory_fixture_scope': 'current-state reconstruction, not original historical snapshot',
                    'initial_bridge_scope': 'provided fixture' if session.get('initial_bridge') else 'empty; fresh start',
                    'messages': messages, 'next_manifest_index': 0,
                    'turns': [], 'calls': [], 'snapshot': capture(), 'live': live}
            if len(state['turns']) + turn_count > MAX_TURNS:
                raise ValueError('Per-session eight-turn limit would be exceeded.')
            if not live:
                planned = []
                for offset in range(turn_count):
                    turn = _next_turn(session, state['next_manifest_index'] + offset, next_user if offset == 0 else None)
                    if turn is None or (turn.get('deferred') and next_user is None):
                        break
                    planned.append(turn)
                plan = {'live': False, 'inference_performed': False, 'conditions': conditions,
                        'session_id': session_id, 'planned_turns': planned,
                        'resumed_generated_history': state['messages'], 'initial_snapshot': capture()}
                save_json(output / (session_id + '.dryrun.json'), plan)
                return plan
            state['injected_client'] = client is not None
            client = verified_client(client)
            # Normal CLI and web turns call this same main.chat adapter after
            # adding the current user message. Keep direct actor replay available.
            chat = importlib.import_module('main').chat if production_reply else modules['llm'].chat
            state.setdefault('host_before', host_metadata(client, conditions['module_models'].values()))
            def persist():
                state['snapshot'] = capture()
                save_json(path, state)
                save_json(ledger_path, ledger)
            persist()
            with captured_inference(client, state, ledger, persist,
                                    manifest.get('max_model_calls', MAX_CALLS),
                                    num_ctx=num_ctx, draft_note=draft_note):
                for offset in range(turn_count):
                    turn = _next_turn(session, state['next_manifest_index'], next_user if offset == 0 else None)
                    if turn is None:
                        break
                    if turn.get('deferred') and next_user is None:
                        state['continuation_requires_review'] = 'Next historical follow-up is deferred; supply an explicit next-user file.'
                        persist()
                        break
                    if not isinstance(turn.get('user'), str) or not turn['user'].strip():
                        raise ValueError('Every actual turn requires nonempty English user text.')
                    mode = final_mode if state['next_manifest_index'] == len(session['turns']) - 1 else 'chat'
                    user_message = {'role': 'user', 'content': turn['user']}
                    record = {'index': len(state['turns']) + 1, 'input': turn,
                              'input_messages': copy.deepcopy([*state['messages'], user_message]),
                              'mode': mode, 'tools': [],
                              'first_call_id': len(ledger['calls']) + 1, 'status': 'pending'}
                    state['turns'].append(record)
                    persist()
                    try:
                        with safe_tools(modules['llm'], session, turn, record['tools']):
                            if mode == 'draft':
                                answer = importlib.import_module('main').execute_turn(
                                    state['messages'], turn['user'], None, mode=mode)
                            else:
                                state['messages'].append(user_message)
                                answer = chat(state['messages'])
                        record['answer'] = answer
                        record['status'] = 'returned'
                        record['language_review'] = {'requested': 'English', 'automatic_translation': False,
                            'manual_review_required': True,
                            'contains_turkish_specific_characters': any(character in answer for character in 'çğıöşüÇĞİÖŞÜ')}
                    except Exception as exc:
                        record['status'] = 'error'
                        record['error'] = f'{type(exc).__name__}: {exc}'
                    finally:
                        record['last_call_id'] = len(ledger['calls'])
                        state['next_manifest_index'] += 1
                        state['snapshot'] = capture()
                        try:
                            state['loaded_models_after'] = serial(client.ps())
                            record['loaded_models_after'] = state['loaded_models_after']
                        except Exception as exc:
                            state['loaded_models_after_error'] = f'{type(exc).__name__}: {exc}'
                        persist()
                    if record['status'] == 'error':
                        break
            return state


def run_minimal(manifest_path, source_session, turn_index, *, live=False, output_dir=None, client=None):
    """One model call over the exact generated prefix, without APERTURE context."""
    with study_files(manifest_path, source_session, output_dir) as (_, manifest, _, output, ledger_path, ledger):
        source_path = output / (source_session + '.json')
        source = json.loads(source_path.read_text(encoding='utf-8'))
        if type(turn_index) is not int or not 1 <= turn_index <= len(source['turns']):
            raise ValueError('Minimal turn index must identify an existing actual turn (1-based).')
        prefix = source['turns'][turn_index - 1]['input_messages']
        actor_request = next((call.get('request') for call in source.get('calls', ())
                              if call.get('turn') == turn_index and call.get('stage') == 'actor'), None)
        if (not isinstance(actor_request, dict) or not actor_request.get('model')
                or not isinstance(actor_request.get('options'), dict)):
            raise ValueError('The source turn has no recorded actor request with model and options.')
        options = copy.deepcopy(actor_request['options'])
        with isolated_runtime({'id': 'minimal', 'memory_records': []}) as (modules, _):
            llm = modules['llm']
            messages = [{'role': 'system', 'content': 'You are a helpful assistant. Respond in English.'}]
            messages += copy.deepcopy([message for message in prefix if message.get('role') != 'system'])
            request = {'model': actor_request['model'],
                       'messages': llm.prepare_actor_messages(messages, tools=[], options=options),
                       'tools': [], 'think': actor_request.get('think'), 'options': options}
            record = {'session_id': source_session, 'source_turn': turn_index,
                      'source_prefix_sha256': digest(prefix), 'request': serial(request), 'live': live,
                      'interventions': ['brief system replaces APERTURE system/persona', 'no tools; tool absence changes available evidence',
                                        'no memory or cognition; recall of unavailable information is not graded'],
                      'automatic_translation': False, 'manual_language_review_required': True}
            path = output / f'{source_session}.minimal-{turn_index}.json'
            if live:
                if path.exists():
                    raise ValueError('Minimal result already exists; preserve it instead of silently rerunning.')
                record['injected_client'] = client is not None
                client = verified_client(client)
                if len(ledger['calls']) >= manifest.get('max_model_calls', MAX_CALLS):
                    raise RuntimeError('Study model-call budget exhausted before inference.')
                record['id'] = len(ledger['calls']) + 1
                ledger['calls'].append({'id': record['id'], 'session_id': source_session, 'stage': 'minimal', 'turn': turn_index})
                save_json(path, record)
                save_json(ledger_path, ledger)
                started = time.perf_counter()
                try:
                    record['response'] = serial(client.chat(**request))
                except Exception as exc:
                    record['error'] = f'{type(exc).__name__}: {exc}'
                finally:
                    record['latency_seconds'] = round(time.perf_counter() - started, 4)
                    try:
                        record['loaded_models_after'] = serial(client.ps())
                    except Exception as exc:
                        record['loaded_models_after_error'] = str(exc)
                    save_json(path, record)
            else:
                save_json(path.with_suffix('.dryrun.json'), record)
            return record


def main():
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf-8', errors='backslashreplace')
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', required=True, type=Path)
    parser.add_argument('--session', required=True)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--output-dir', type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument('--next-user', type=Path)
    group.add_argument('--turn-count', type=int, default=1)
    group.add_argument('--minimal-turn', type=int)
    args = parser.parse_args()
    if args.minimal_turn is not None:
        result = run_minimal(args.manifest, args.session, args.minimal_turn,
                             live=args.live, output_dir=args.output_dir)
    else:
        override = None
        if args.next_user:
            raw = args.next_user.read_text(encoding='utf-8')
            try:
                override = json.loads(raw)
            except ValueError:
                override = {'user': raw, 'reason': 'coordinator supplied explicit next-user file'}
        result = run_session(args.manifest, args.session, live=args.live, next_user=override,
                             turn_count=args.turn_count, output_dir=args.output_dir)
    print(json.dumps({'session': args.session, 'live': args.live,
                      'turns': len(result.get('turns', result.get('planned_turns', []))),
                      'calls': len(result.get('calls', []))}, ensure_ascii=True))


if __name__ == '__main__':
    main()
