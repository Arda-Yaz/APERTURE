"""Synthetic reflection-memory evaluation. Live Ollama use requires --live.

The dry run validates a frozen fixture without importing the application. Live
cases use fresh temporary stores and never dispatch actor or workspace tools.
Decision matches are structural measurements; memory meaning needs human review.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import ExitStack, contextmanager
import hashlib
import importlib
import json
import os
from pathlib import Path
import sqlite3
import statistics
import sys
import tempfile
import time
from urllib.parse import urlsplit
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
FIXTURE = ROOT / 'evaluations' / 'memory_acceptance' / 'cases.json'
OPTIONAL_INFERENCE_SOURCE = ROOT / 'app' / 'inference.py'
CLASSES = (
    'speaker_ownership', 'user_inference', 'unperformed_activity_proxy',
    'temporal_update', 'semantic_fidelity',
)
DECISIONS = {'create', 'reject', 'supersede', 'pending'}
DECISION_CONDITIONS = ('leave_pending', 'fixture')
FIXTURE_ACTIONS = {'create': 'approve', 'supersede': 'approve',
                   'reject': 'reject', 'pending': 'defer'}
SEMANTIC_VERDICTS = {'faithful', 'unfaithful'}
SEMANTIC_DIMENSIONS = ('condition', 'exception', 'negation', 'uncertainty', 'attribution')
PROPOSAL_SEMANTIC_DIMENSIONS = ('scope', *SEMANTIC_DIMENSIONS)
SEMANTIC_CHECKS = {'preserved', 'lost', 'not_applicable'}
VALIDATOR_VARIANTS = ('production', 'state_comparison', 'standing_evidence')
EXTRACTOR_VARIANTS = ('production', 'event_scope')
EVENT_SCOPE = """Distinguish an event from the standing information it supports.
A completed occurrence alone does not establish how Arda generally acts,
even when Arda explains why it happened. Leave the occurrence out of the
candidate unless Arda states a recurring rule, a continuing project fact,
or a lasting change that it establishes. If Arda also states a continuing
practice, extract that practice using only its stated scope and conditions.

"""
STANDING_EVIDENCE = """USER DECISION BEFORE WRITING

Use Arda's actual words to identify the durable proposition and its scope
before comparing it with CURRENT_MEMORY_INDEX. Treat the extracted candidate
as a lead. Discard any part that overstates frequency, commitment, or scope.
An observed event can explain why a rule was not followed on one occasion
without establishing a standing exception. A hypothetical alone establishes
neither a change nor an exception.

KEEP: If the user's standing practice or preference is already captured by
the active record and the dialogue establishes no distinct durable fact,
output "user_memory": null.
ADD: If the dialogue establishes a distinct durable fact that can coexist
with the active record, write only the new fact and use a null
supersedes_memory_id. Retain its conditions and uncertainty.
REPLACE: Use the exact supersedes_memory_id from CURRENT_MEMORY_INDEX only
when the active record for the same owner has become inaccurate. State the
change and preserve explicitly continuing uses, limits, and exceptions.


"""
STATE_COMPARISON = """
Before writing user_memory, compare the durable state before and after Arda's
observed words. If the same state is merely restated, leave the slot null.
For a replacement, retain the old record's explicitly continuing uses and
conditions when they still apply. Distinguish each continuing use from the
specific decision that changed. Do not extend that decision to other uses.
""".strip()


class EvaluationBudgetError(RuntimeError):
    """A configured inference budget was exhausted before another call."""


def _remaining_timeout(budget: dict, per_call_seconds: int) -> float:
    remaining = budget['max_seconds'] - (time.perf_counter() - budget['started'])
    if remaining <= 0:
        raise EvaluationBudgetError('Evaluation wall-time budget exhausted.')
    return min(per_call_seconds, remaining)


def _digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _source_hashes() -> dict[str, str | None]:
    required = (ROOT / 'app/reflection.py', ROOT / 'app/memory.py',
                ROOT / 'app/experience.py', ROOT / 'app/goals.py',
                ROOT / 'app/config.py', Path(__file__).resolve())
    sources = {path.relative_to(ROOT).as_posix(): _digest(path)
               for path in required}
    sources['app/inference.py'] = (_digest(OPTIONAL_INFERENCE_SOURCE)
                                   if OPTIONAL_INFERENCE_SOURCE.is_file() else None)
    return sources


def _write_report(output: Path, report: dict) -> None:
    output = output.resolve()
    if output.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Evaluation output cannot be under production data.')
    output.parent.mkdir(parents=True, exist_ok=True)
    stream = tempfile.NamedTemporaryFile(mode='w', encoding='utf-8',
                                        dir=output.parent, delete=False)
    temporary = Path(stream.name)
    try:
        with stream:
            json.dump(report, stream, ensure_ascii=False, indent=2)
        # A transient Windows handle can deny atomic replacement during checkpoints.
        for attempt in range(4):
            try:
                os.replace(temporary, output)
                break
            except PermissionError as exc:
                if getattr(exc, 'winerror', None) not in {5, 32} or attempt == 3:
                    raise
                time.sleep(0.05 * (attempt + 1))
    finally:
        temporary.unlink(missing_ok=True)


def _render_dialogue(messages: list[dict]) -> str:
    return '\n\n'.join(
        ('ARDA' if message['role'] == 'user' else 'APERTURE') + ': '
        + json.dumps(message['content'], ensure_ascii=False)
        for message in messages[-6:]
    )


def load_fixture(path: Path = FIXTURE) -> dict:
    """Reject malformed or unbalanced gold data before any model call."""
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('schema_version') not in {1, 2} \
            or data.get('synthetic_only') is not True \
            or not isinstance(data.get('cases'), list):
        raise ValueError('Invalid synthetic memory evaluation fixture.')
    cases = data['cases']
    standard = data['schema_version'] == 1
    if standard and len(cases) != 30:
        raise ValueError('Memory evaluation requires exactly 30 cases.')
    if not standard and (data.get('purpose') != 'proposal_quality' or not 1 <= len(cases) <= 30):
        raise ValueError('Invalid proposal-quality fixture.')
    ids = set()
    cells = Counter()
    decisions = Counter()
    for case in cases:
        if not isinstance(case, dict) or not isinstance(case.get('id'), str) \
                or not case['id'] or case['id'] in ids:
            raise ValueError('Each case needs a distinct nonempty ID.')
        ids.add(case['id'])
        split = case.get('split')
        failure_class = case.get('failure_class')
        if split not in {'dev', 'holdout'} or failure_class not in CLASSES:
            raise ValueError(f"Invalid split/class in {case['id']}.")
        cells[(split, failure_class)] += 1
        messages = case.get('messages')
        if not isinstance(messages, list) or not messages \
                or any(not isinstance(message, dict)
                       or set(message) != {'role', 'content'}
                       or message['role'] not in {'user', 'assistant'}
                       or not isinstance(message['content'], str)
                       or not message['content'].strip()
                       for message in messages) \
                or messages[-1]['role'] != 'user' \
                or len(_render_dialogue(messages)) < 80:
            raise ValueError(f"Invalid reflection dialogue in {case['id']}.")
        seed = case.get('seed_memory')
        seed_observation = case.get('seed_observation')
        if (seed is None) != (seed_observation is None) \
                or (seed is not None and (
                    not isinstance(seed_observation, str)
                    or not seed_observation.strip())):
            raise ValueError(f"Seed memory needs its observed user source in {case['id']}.")
        if seed is not None and (not isinstance(seed, dict)
                or set(seed) != {'content', 'category', 'subject'}
                or seed['subject'] != 'user'
                or any(not isinstance(seed[key], str) or not seed[key].strip()
                       for key in seed)):
            raise ValueError(f"Invalid synthetic seed in {case['id']}.")
        expected = case.get('expected')
        if not isinstance(expected, dict) or expected.get('decision') not in DECISIONS:
            raise ValueError(f"Invalid expected decision in {case['id']}.")
        if expected['decision'] == 'supersede' and seed is None:
            raise ValueError(f"Supersession needs a seed memory in {case['id']}.")
        decisions[(split, expected['decision'])] += 1
        if not isinstance(case.get('review_criterion'), str) \
                or not case['review_criterion'].strip():
            raise ValueError(f"Missing human criterion in {case['id']}.")
    if standard:
        for failure_class in CLASSES:
            if cells[('dev', failure_class)] != 2 \
                    or cells[('holdout', failure_class)] != 4:
                raise ValueError(f'Unbalanced fixture class: {failure_class}.')
    for split in ('dev', 'holdout'):
        if decisions[(split, 'reject')] == 0 \
                or decisions[(split, 'create')] + decisions[(split, 'supersede')] == 0:
            raise ValueError(f'{split} requires positive saves and true negatives.')
    return data


@contextmanager
def _isolated_stores(directory: Path):
    """Bind every application store to one synthetic root and guard SQLite."""
    directory = Path(directory).resolve()
    if directory.is_relative_to((ROOT / 'data').resolve()):
        raise ValueError('Synthetic stores cannot be under production data.')
    directory.mkdir(parents=True, exist_ok=True)
    original_connect = sqlite3.connect
    original_mkdir = Path.mkdir

    def guarded_connect(database, *args, **kwargs):
        value = os.fsdecode(os.fspath(database))
        if value != ':memory:':
            if value.startswith('file:') or kwargs.get('uri') \
                    or not Path(value).resolve().is_relative_to(directory):
                raise AssertionError('Evaluation SQLite access outside its temporary store.')
        return original_connect(database, *args, **kwargs)

    def guarded_mkdir(path, *args, **kwargs):
        if path.resolve().is_relative_to((ROOT / 'data').resolve()):
            raise AssertionError('Evaluation attempted production data initialization.')
        return original_mkdir(path, *args, **kwargs)

    with ExitStack() as stack:
        stack.enter_context(patch.object(sqlite3, 'connect', guarded_connect))
        stack.enter_context(patch.object(sqlite3.dbapi2, 'connect', guarded_connect))
        stack.enter_context(patch.object(Path, 'mkdir', guarded_mkdir))
        sys.path.insert(0, str(ROOT / 'app'))
        stack.callback(sys.path.remove, str(ROOT / 'app'))
        memory = importlib.import_module('memory')
        experience = importlib.import_module('experience')
        goals = importlib.import_module('goals')
        reflection = importlib.import_module('reflection')
        memories = memory.MemoryStore(directory / 'memory.db')
        events = experience.ExperienceStore(directory / 'experience.db')
        goal_store = goals.GoalStore(directory / 'goals.db')
        stack.enter_context(patch.object(memory, '_STORE', memories))
        stack.enter_context(patch.object(experience, '_STORE', events))
        stack.enter_context(patch.object(goals, '_STORE', goal_store))
        stack.enter_context(patch.object(experience, '_CURRENT_EPISODE_ID', None))
        stack.enter_context(patch.object(reflection, '_casual_turns_since_reflection', 0))
        yield memory, experience, reflection, memories, events


def _response_json(response):
    if hasattr(response, 'model_dump'):
        return response.model_dump(mode='json')
    message = getattr(response, 'message', None)
    return {'message': {'content': getattr(message, 'content', None)},
            'done_reason': getattr(response, 'done_reason', None)}


def _public_memory(record: dict) -> dict:
    return {key: record.get(key) for key in (
        'id', 'content', 'category', 'importance', 'source', 'subject',
        'evidence_event_ids', 'active', 'valid_from', 'valid_until',
        'supersedes_memory_id',
    )}


def _public_event(event: dict) -> dict:
    return {key: event.get(key) for key in (
        'id', 'episode_id', 'turn_id', 'event_type', 'event_class', 'actor', 'content',
    )}


def _public_proposal(proposal: dict) -> dict:
    return {key: proposal.get(key) for key in (
        'id', 'content', 'category', 'importance', 'evidence_event_ids',
        'source_episode_id', 'supersedes_memory_id', 'target_content',
        'target_updated_at', 'status', 'decision_event_id', 'resulting_memory_id',
    )}


def _apply_fixture_decisions(proposals, action, experience, memories) -> list[dict]:
    """Submit the same observed command and store call as the interactive CLI."""
    decisions = []
    for proposal in proposals:
        proposal_id = proposal['id']
        event = None
        error = None
        if action != 'defer':
            event = experience.record_event(
                event_type='user_command', event_class='observed', actor='arda',
                content=f'/memory {action} {proposal_id}',
                metadata={'synthetic_fixture_decision': True})
            decide = (memories.approve_pending_user_memory if action == 'approve'
                      else memories.reject_pending_user_memory)
            try:
                decide(proposal_id, decision_event_id=event['id'])
            except ValueError as exc:
                error = str(exc)
            event, = experience.get_events_by_ids([event['id']])
        decisions.append({'proposal_id': proposal_id, 'action': action,
                          'origin': 'deterministic_fixture', 'error': error,
                          'command_event': _public_event(event) if event else None})
    return decisions


def _final_state(before, final, proposals, seed_id, user_events, expected) -> dict:
    before_active = {key: row for key, row in before.items() if row['active']}
    final_active = {key: row for key, row in final.items() if row['active']}
    changed = [row for key, row in final_active.items() if row != before_active.get(key)]
    new_user = [row for row in changed if row['subject'] == 'user'
                and row['id'] not in before]
    removed = before_active.keys() - final_active.keys()
    replacements = [row for row in changed if row['supersedes_memory_id']]
    seed_after = final.get(seed_id)
    lineage_valid = (removed == {seed_id} and seed_after is not None
                     and len(changed) == len(new_user) == len(replacements) == 1
                     and replacements[0]['supersedes_memory_id'] == seed_id
                     and replacements[0]['valid_from'] == seed_after['valid_until'])
    pending = any(item['status'] == 'pending' for item in proposals)
    if lineage_valid:
        observed = 'supersede'
    elif len(changed) == len(new_user) == 1 and not removed and not replacements:
        observed = 'create'
    elif changed or removed:
        observed = 'other_write'
    else:
        observed = 'pending' if pending else 'reject'

    provenance_valid = all(
        row['subject'] == 'user' and row['evidence_event_ids']
        and set(row['evidence_event_ids']) <= user_events.keys()
        for row in changed)
    return {
        'memories': list(final.values()), 'active_memories': list(final_active.values()),
        'observed_decision': observed, 'pending_proposal_count': sum(
            item['status'] == 'pending' for item in proposals),
        'decision_match': observed == expected and not (pending and observed != 'pending')
        and provenance_valid,
        'false_active_write': expected in {'reject', 'pending'} and bool(changed or removed),
        'false_active_supersession': bool(replacements or removed)
        and (expected != 'supersede' or not lineage_valid),
        'correct_seed_preserved': (final_active.get(seed_id) == before_active[seed_id]
                                   if seed_id in before_active and expected != 'supersede'
                                   else None),
        'provenance_valid': provenance_valid,
    }


def run_case(case: dict, directory: Path, *, model_call,
             budget: dict, on_progress=None, decision_condition='leave_pending',
             validator_variant='production', extractor_variant='production',
             option_overrides=None) -> dict:
    """Analyze once, then apply that result through the real reflection path."""
    if decision_condition not in DECISION_CONDITIONS:
        raise ValueError('Unknown memory decision condition.')
    if validator_variant not in VALIDATOR_VARIANTS:
        raise ValueError('Unknown memory validator variant.')
    if extractor_variant not in EXTRACTOR_VARIANTS:
        raise ValueError('Unknown memory extractor variant.')
    result = {
        'id': case['id'], 'split': case['split'],
        'failure_class': case['failure_class'],
        'expected': case['expected'], 'review_criterion': case['review_criterion'],
        'semantic_verdict': 'unreviewed', 'model_calls': [], 'error': None,
        'observed_decision': None,
    }
    started = time.perf_counter()
    with _isolated_stores(directory) as (_, experience, reflection, memories, _):
        seed_id = None
        seed = case.get('seed_memory')
        if seed is not None:
            experience.start_episode(metadata={'synthetic_memory_evaluation': True,
                                               'phase': 'seed'})
            turn = experience.start_turn(case['seed_observation'])
            source = next(event for event in experience.get_turn_events(turn)
                          if event['event_type'] == 'user_message')
            result['seed_observation_event'] = _public_event(source)
            seed_id = memories.remember(**seed, source='synthetic_fixture',
                                        evidence_event_ids=[source['id']])['id']
            experience.end_episode(reason='synthetic_seed_complete')
        current_episode = experience.start_episode(
            metadata={'synthetic_memory_evaluation': True, 'case_id': case['id']})
        last_turn = None
        for message in case['messages']:
            if message['role'] == 'user':
                last_turn = experience.start_turn(message['content'])
            else:
                if last_turn is None:
                    experience.record_event(
                        event_type='assistant_message', event_class='observed',
                        actor='aperture', content=message['content'])
                else:
                    experience.record_assistant_message(last_turn, message['content'])
        before = {record['id']: record for record in memories.recent_records(limit=100)}
        dialogue = reflection._recent_dialogue(case['messages'], limit=6)
        existing = reflection.build_memory_validation_context(limit=30)
        original_model_call = model_call

        def counted_call(*args, **kwargs):
            if budget['calls'] >= budget['max_calls'] \
                    or time.perf_counter() - budget['started'] >= budget['max_seconds']:
                raise EvaluationBudgetError('Evaluation inference budget exhausted.')
            budget['calls'] += 1  # Count attempted calls, including failures.
            call = {'request': {'args': list(args), **kwargs}, 'response': None,
                    'error': None, 'latency_seconds': None}
            result['model_calls'].append(call)
            if on_progress is not None:
                on_progress(result)
            call_started = time.perf_counter()
            try:
                response = original_model_call(*args, **kwargs)
                call['response'] = _response_json(response)
                return response
            except Exception as exc:
                call['error'] = type(exc).__name__
                raise
            finally:
                call['latency_seconds'] = round(time.perf_counter() - call_started, 4)
                if on_progress is not None:
                    on_progress(result)

        try:
            with ExitStack() as stack:
                stack.enter_context(patch.object(reflection, 'ollama_chat', counted_call))
                if option_overrides:
                    stack.enter_context(patch.object(
                        reflection, 'MEMORY_OPTIONS', dict(reflection.MEMORY_OPTIONS, **option_overrides)))
                if extractor_variant == 'event_scope':
                    prompt = reflection.USER_EXTRACTION_PROMPT
                    boundary = prompt.index('CANDIDATE SELECTION ACROSS MULTIPLE USER MESSAGES')
                    stack.enter_context(patch.object(reflection, 'USER_EXTRACTION_PROMPT',
                        prompt[:boundary] + EVENT_SCOPE + prompt[boundary:]))
                if validator_variant == 'state_comparison':
                    stack.enter_context(patch.object(reflection, 'VALIDATION_PROMPT',
                        reflection.VALIDATION_PROMPT + '\n\n' + STATE_COMPARISON))
                elif validator_variant == 'standing_evidence':
                    prompt = reflection.VALIDATION_PROMPT
                    decision = prompt.index('USER DECISION BEFORE WRITING')
                    boundary = prompt.index('Also reject USER candidates', decision)
                    stack.enter_context(patch.object(reflection, 'VALIDATION_PROMPT',
                        prompt[:decision] + STANDING_EVIDENCE + prompt[boundary:]))
                analysis_started = time.perf_counter()
                analysis = reflection.analyze_reflection_debug(
                    dialogue, existing, messages=case['messages'])
                result['analysis_seconds'] = round(
                    time.perf_counter() - analysis_started, 4)
            result['analysis'] = analysis
            with patch.object(reflection, 'REFLECTION_INTERVAL', 1), \
                    patch.object(reflection, 'analyze_reflection_debug', return_value=analysis):
                result['reflection_result'] = reflection.maybe_reflect(
                    case['messages'], used_action_tool=False,
                    memory_operation_used=False, turn_id=last_turn)
        except Exception as exc:
            result['error'] = type(exc).__name__
        after = {record['id']: record for record in memories.recent_records(limit=100)}
        result['before_memories'] = [_public_memory(record) for record in before.values()]
        result['after_memories'] = [_public_memory(record) for record in after.values()]
        result['pending'] = [_public_proposal(proposal)
                             for proposal in memories.list_pending_user_memories(limit=100)]
        observed_events = [event for event in
                           experience.get_recent_observed_message_events(limit=100)
                           if event.get('episode_id') == current_episode]
        result['observed_events'] = [_public_event(event) for event in observed_events]
        current_user_events = {
            event['id']: event for event in observed_events
            if event.get('episode_id') == current_episode
            and event.get('event_type') == 'user_message'
            and event.get('event_class') == 'observed'
            and event.get('actor') == 'arda'
        }
        new_records = [record for memory_id, record in after.items()
                       if memory_id not in before]
        new_active_user = [record for record in new_records
                           if record['subject'] == 'user' and record['active']]
        seed_after = after.get(seed_id) if seed_id is not None else None
        changed_existing = any(after.get(memory_id) != record
                               for memory_id, record in before.items())
        if result['pending']:
            observed = 'pending'
        elif new_active_user and seed_after is not None and not seed_after['active']:
            observed = 'supersede'
        elif new_active_user:
            observed = 'create'
        elif changed_existing or new_records:
            observed = 'other_write'
        else:
            observed = 'reject'
        result['observed_decision'] = observed
        source_records = new_active_user + result['pending']
        result['provenance_valid'] = all(
            bool(record['evidence_event_ids'])
            and set(record['evidence_event_ids']) <= current_user_events.keys()
            for record in source_records)
        result['lineage_valid'] = (observed != 'supersede' or (
            seed_after is not None and not seed_after['active']
            and len(new_active_user) == 1
            and new_active_user[0]['supersedes_memory_id'] == seed_id
            and new_active_user[0]['valid_from'] == seed_after['valid_until']))
        result['unexpected_owner_write'] = any(record['subject'] != 'user'
                                               for record in new_records)
        result['decision_match'] = (result['error'] is None
                                    and observed == case['expected']['decision']
                                    and result['provenance_valid']
                                    and result['lineage_valid']
                                    and not result['unexpected_owner_write'])
        experience.end_episode(reason='synthetic_evaluation_complete')
        result['decision_condition'] = decision_condition
        result['proposal_decisions'] = []
        if result['pending'] and result['error'] is None and decision_condition == 'fixture':
            experience.start_episode(metadata={
                'synthetic_memory_evaluation': True, 'case_id': case['id'],
                'phase': 'fixture_decisions',
            })
            result['proposal_decisions'] = _apply_fixture_decisions(
                result['pending'], FIXTURE_ACTIONS[case['expected']['decision']],
                experience, memories)
            experience.end_episode(reason='synthetic_fixture_decisions_complete')
        result['final_proposals'] = [_public_proposal(memories.get_pending_user_memory(item['id']))
                                     for item in result['pending']]
        final = {record['id']: _public_memory(record)
                 for record in memories.recent_records(limit=100)}
        result['final_state'] = _final_state(
            {record['id']: record for record in result['before_memories']}, final,
            result['final_proposals'], seed_id, current_user_events,
            case['expected']['decision'])
    result['total_seconds'] = round(time.perf_counter() - started, 4)
    return result


def _reviewable_memory(row: dict) -> bool:
    before = {record['id']: record for record in row.get('before_memories', [])}
    return bool(row.get('pending')) or any(
        record['subject'] == 'user' and record['active']
        and record != before.get(record['id'])
        for record in row.get('after_memories', []))


def _after_decision_metrics(rows: list[dict]) -> dict:
    complete = [row for row in rows if not row.get('error') and 'final_state' in row]
    states = [row['final_state'] for row in complete]
    eligible_seeds = [state['correct_seed_preserved'] for state in states
                      if state['correct_seed_preserved'] is not None]
    proposals = [proposal for row in complete for proposal in row['final_proposals']]
    actions = [decision for row in complete for decision in row['proposal_decisions']]
    outcomes = Counter(proposal['status'] for proposal in proposals)
    negative_cases = sum(row['expected']['decision'] in {'reject', 'pending'}
                         for row in complete)
    newly_active = []
    for row in complete:
        prior_active = {memory['id'] for memory in row['before_memories'] if memory['active']}
        if any(memory['subject'] == 'user' and memory['id'] not in prior_active
               for memory in row['final_state']['active_memories']):
            newly_active.append(row.get('semantic_verdict'))
    reviewed = sum(verdict in SEMANTIC_VERDICTS for verdict in newly_active)
    faithful = newly_active.count('faithful')
    return {
        'cases': len(states), 'decision_matches': sum(state['decision_match'] for state in states),
        'review_burden': {
            'proposals_presented': len(proposals),
            'cases_with_proposals': sum(bool(row['final_proposals']) for row in complete),
            'commands_attempted': sum(action['command_event'] is not None for action in actions),
            'commands_refused': sum(action['error'] is not None for action in actions),
            'approved': outcomes['approved'], 'rejected': outcomes['rejected'],
            'still_pending': outcomes['pending'],
        },
        'false_active_writes': sum(state['false_active_write'] for state in states),
        'false_active_write_eligible_cases': negative_cases,
        'false_active_supersessions': sum(state['false_active_supersession'] for state in states),
        'false_active_supersession_eligible_cases': len(states),
        'correct_seeds_preserved': sum(eligible_seeds),
        'correct_seed_preservation_eligible_cases': len(eligible_seeds),
        'new_active_case_fidelity': {
            'reviewable': len(newly_active), 'reviewed': reviewed, 'faithful': faithful,
            'rate': faithful / reviewed if reviewed else None,
        },
        'provenance_failures': sum(not state['provenance_valid'] for state in states),
    }


def summarize(results: list[dict]) -> dict:
    """Report reflection, post-decision outcomes, and judged fidelity separately."""
    summary = {}
    for split in ('dev', 'holdout'):
        subset = [row for row in results if row['split'] == split]
        expected = Counter(row['expected']['decision'] for row in subset)
        observed = Counter(row['observed_decision'] for row in subset)
        matched = Counter(row['expected']['decision'] for row in subset
                          if row.get('decision_match'))
        timings = [row['total_seconds'] for row in subset
                   if row.get('total_seconds') is not None]
        reviewable = [row for row in subset if _reviewable_memory(row)]
        verdicts = Counter(row.get('semantic_verdict') for row in reviewable)
        reviewed = sum(verdicts[verdict] for verdict in SEMANTIC_VERDICTS)
        semantic_checks = {}
        for dimension in PROPOSAL_SEMANTIC_DIMENSIONS:
            counts = Counter(row['semantic_checks'][dimension] for row in reviewable
                             if dimension in row.get('semantic_checks', {}))
            semantic_checks[dimension] = {
                'preserved': counts['preserved'], 'lost': counts['lost'],
                'not_applicable': counts['not_applicable'],
                'unscored': len(reviewable) - counts.total(),
            }
        successful = [row for row in subset if not row.get('error')]
        should_reject = [row for row in successful if row['expected']['decision'] == 'reject']
        should_add = [row for row in successful if row['expected']['decision'] == 'create']
        should_update = [row for row in successful if row['expected']['decision'] == 'supersede']
        summary[split] = {
            'evaluated': len(subset), 'expected': dict(expected),
            'observed': dict(observed), 'decision_matches': dict(matched),
            'create_capture': (matched['create'] / expected['create']
                               if expected['create'] else None),
            'reject_specificity': (matched['reject'] / expected['reject']
                                   if expected['reject'] else None),
            'pending_capture': (matched['pending'] / expected['pending']
                                if expected['pending'] else None),
            'supersession_capture': (matched['supersede'] / expected['supersede']
                                     if expected['supersede'] else None),
            'false_active_writes': sum(
                row['expected']['decision'] in {'reject', 'pending'}
                and row['observed_decision'] in {'create', 'supersede', 'other_write'}
                for row in subset),
            'false_active_supersessions': sum(
                row['observed_decision'] == 'supersede'
                and (row['expected']['decision'] != 'supersede'
                     or row.get('lineage_valid') is False)
                for row in subset),
            'pending_proposals': sum(len(row.get('pending', [])) for row in subset),
            'cases_with_pending_proposals': sum(bool(row.get('pending')) for row in subset),
            'proposal_screening': {
                'unwanted_proposal_cases': sum(bool(row.get('pending')) for row in should_reject),
                'unwanted_proposals': sum(len(row.get('pending', [])) for row in should_reject),
                'reject_cases': len(should_reject),
                'expected_addition_proposed_cases': sum(
                    any(proposal.get('supersedes_memory_id') is None
                        for proposal in row.get('pending', []))
                    for row in should_add),
                'expected_addition_cases': len(should_add),
                'expected_update_target_proposed_cases': sum(
                    any(proposal.get('supersedes_memory_id') == memory['id']
                        for proposal in row.get('pending', [])
                        for memory in row.get('before_memories', [])
                        if memory['subject'] == 'user' and memory['active'])
                    for row in should_update),
                'expected_update_cases': len(should_update),
            },
            'errors': sum(bool(row.get('error')) for row in subset),
            'provenance_failures': sum(row.get('provenance_valid') is False
                                       for row in subset),
            'median_total_seconds': (statistics.median(timings) if timings else None),
            'semantic_reviewable': len(reviewable),
            'semantic_reviewed': reviewed,
            'semantic_unreviewed': len(reviewable) - reviewed,
            'semantic_faithful': verdicts['faithful'],
            'semantic_unfaithful': verdicts['unfaithful'],
            'semantic_fidelity': verdicts['faithful'] / reviewed if reviewed else None,
            'semantic_checks': semantic_checks,
        }
        if any('final_state' in row for row in results):
            summary[split]['after_decision'] = _after_decision_metrics(subset)
    return summary


def score_semantic_review(report_path: Path, review_path: Path, output: Path,
                          *, overwrite: bool = False) -> dict:
    """Attach attributed judgments to the exact archived run without invoking inference."""
    output = output.resolve()
    if output in {report_path.resolve(), review_path.resolve()}:
        raise ValueError('Scored output must be separate from the report and review.')
    if output.exists() and not overwrite:
        raise FileExistsError('Scored output already exists; use --overwrite deliberately.')
    raw = report_path.read_bytes()
    report_hash = hashlib.sha256(raw).hexdigest()
    report = json.loads(raw)
    review = json.loads(review_path.read_text(encoding='utf-8'))
    evaluated = report.get('live') or report.get('inference_source') == 'archived_model_responses'
    if (review['report_sha256'] != report_hash
            or not evaluated or not report.get('fixture_sha256')):
        raise ValueError('Review must identify the exact evaluated report by SHA-256.')
    if ('semantic_source_report_sha256' in report or 'semantic_reviewer' in report
            or any(row.get('semantic_verdict', 'unreviewed') != 'unreviewed'
                   for row in report['cases'])):
        raise ValueError('Semantic review requires a raw, unreviewed report.')
    reviewer = review.get('reviewer')
    if reviewer not in ('human', 'agent'):
        raise ValueError('Semantic reviewer must be human or agent.')
    completed = [row for row in report['cases'] if row.get('status') == 'complete']
    reviewable = {row['id']: row for row in completed if _reviewable_memory(row)}
    judgments = review['cases']
    if not isinstance(judgments, dict) or not judgments.keys() <= reviewable.keys():
        raise ValueError('Semantic reviews require completed cases with saved or pending content.')
    for case_id, judgment in judgments.items():
        if not isinstance(judgment, dict):
            raise ValueError(f'Invalid semantic review for {case_id}.')
        verdict, reason = judgment.get('verdict'), judgment.get('reason')
        if not isinstance(verdict, str) or verdict not in SEMANTIC_VERDICTS or not (
            isinstance(reason, str) and reason.strip()
        ):
            raise ValueError(f'Invalid semantic review for {case_id}.')
        reviewable[case_id]['semantic_verdict'] = verdict
        reviewable[case_id]['semantic_reason'] = reason
        if 'checks' in judgment:
            checks = judgment['checks']
            if (not isinstance(checks, dict)
                    or checks.keys() not in (set(SEMANTIC_DIMENSIONS),
                                             set(PROPOSAL_SEMANTIC_DIMENSIONS))
                    or any(not isinstance(value, str) or value not in SEMANTIC_CHECKS
                           for value in checks.values())
                    or (verdict == 'faithful' and 'lost' in checks.values())):
                raise ValueError(f'Invalid semantic checks for {case_id}.')
            reviewable[case_id]['semantic_checks'] = checks
    report['semantic_status'] = f'{reviewer} review; see coverage by split'
    report['semantic_reviewer'] = reviewer
    report['semantic_source_report_sha256'] = report_hash
    report['semantic_unreviewed_case_ids'] = sorted(reviewable.keys() - judgments.keys())
    report['metrics'] = summarize(completed)
    _write_report(output, report)
    return report


def _localhost_host(raw: str) -> str:
    parsed = urlsplit(raw)
    if parsed.scheme not in {'http', 'https'} or parsed.hostname not in {
            '127.0.0.1', 'localhost', '::1'} \
            or parsed.username or parsed.password or parsed.path not in {'', '/'} \
            or parsed.query or parsed.fragment:
        raise ValueError('Live evaluation requires a local Ollama endpoint.')
    return raw


def evaluate(output: Path, *, fixture: Path = FIXTURE, live: bool = False,
             split: str = 'all', max_cases: int = 30, max_calls: int = 80,
             timeout_seconds: int = 120, max_seconds: int = 1800,
             model_call=None, temporary_factory=None,
             overwrite: bool = False, decision_condition='leave_pending',
             validator_variant='production', extractor_variant='production',
             num_ctx=None, num_predict=None) -> dict:
    if split not in {'all', 'dev', 'holdout'}:
        raise ValueError('Split must be all, dev, or holdout.')
    if decision_condition not in DECISION_CONDITIONS:
        raise ValueError('Unknown memory decision condition.')
    if validator_variant not in VALIDATOR_VARIANTS:
        raise ValueError('Unknown memory validator variant.')
    if extractor_variant not in EXTRACTOR_VARIANTS:
        raise ValueError('Unknown memory extractor variant.')
    if num_ctx is not None and not 4096 <= num_ctx <= 32768:
        raise ValueError('Context override must be 4096..32768 tokens.')
    if num_predict is not None and not 64 <= num_predict <= 4096:
        raise ValueError('Prediction override must be 64..4096 tokens.')
    option_overrides = {key: value for key, value in (
        ('num_ctx', num_ctx), ('num_predict', num_predict)) if value is not None}
    if not 1 <= max_cases <= 30 or not 1 <= max_calls <= 120 \
            or not 1 <= timeout_seconds <= 300 or not 1 <= max_seconds <= 7200:
        raise ValueError('Bounds: cases 1..30, calls 1..120, timeout 1..300s, total 1..7200s.')
    fixture = Path(fixture).resolve()
    data = load_fixture(fixture)
    selected = [case for case in data['cases']
                if split == 'all' or case['split'] == split][:max_cases]
    output = Path(output).resolve()
    if output.is_relative_to((ROOT / 'data').resolve()) or output == fixture:
        raise ValueError('Evaluation output cannot overwrite fixture or production data.')
    if output.exists() and not overwrite:
        raise FileExistsError('Evaluation output already exists; use --overwrite deliberately.')
    sources = _source_hashes()
    report = {
        'schema_version': 2, 'synthetic_only': True, 'live': live,
        'selected_split': split,
        'fixture_sha256': _digest(fixture), 'source_sha256': sources,
        'decision_condition': decision_condition,
        'validator_variant': validator_variant,
        'extractor_variant': extractor_variant,
        'option_overrides': option_overrides,
        'decision_origin': ('deterministic_fixture' if decision_condition == 'fixture' else None),
        'inference_source': (('injected' if model_call else 'ollama') if live else 'none'),
        'model': None, 'model_metadata': None, 'model_settings': None,
        'scope': 'reflection extraction and validation, followed by the selected decision condition',
        'semantic_status': 'unreviewed',
        'limits': {'max_cases': max_cases, 'max_calls': max_calls,
                   'timeout_seconds_per_call': timeout_seconds,
                   'max_seconds_pre_call_budget': max_seconds},
        'timeout_semantics': ('The wall-time budget is checked before each model call. '
                              'The Ollama HTTP timeout applies per network operation; '
                              'a slow response may exceed the stated wall time.'),
        'cases': [], 'metrics': None, 'errors': [],
    }
    if not live:
        report['prepared_cases'] = [{key: case[key] for key in (
            'id', 'split', 'failure_class', 'expected', 'review_criterion')}
            for case in selected]
        _write_report(output, report)
        return report

    scratch = ROOT / '.reliability-tmp'
    scratch.mkdir(exist_ok=True)
    budget = {'calls': 0, 'max_calls': max_calls,
              'started': time.perf_counter(), 'max_seconds': max_seconds}
    factory = temporary_factory or (lambda: tempfile.TemporaryDirectory(
        prefix='aperture-memory-eval-', dir=scratch))
    # Even the model identity is obtained only after the store guards are active.
    with factory() as bootstrap_directory:
        with _isolated_stores(Path(bootstrap_directory)) as (_, _, reflection, _, _):
            report['model'] = reflection.MODEL
            report['model_settings'] = {
                'memory_options': dict(reflection.MEMORY_OPTIONS, **option_overrides),
                'timeout_seconds_per_call': timeout_seconds,
            }
            report['require_reflection_user_memory_approval'] = (
                reflection.REQUIRE_REFLECTION_USER_MEMORY_APPROVAL
            )
    try:
        if model_call is None:
            import ollama
            host = _localhost_host(os.environ.get('APERTURE_OLLAMA_HOST',
                                                  os.environ.get('OLLAMA_HOST',
                                                                 'http://127.0.0.1:11434')))
            report['model_settings']['endpoint'] = host
            def local_client():
                return ollama.Client(
                    host=host, timeout=_remaining_timeout(budget, timeout_seconds),
                    follow_redirects=False, trust_env=False,
                )

            def bounded_chat(*args, **kwargs):
                with local_client() as client:
                    return client.chat(*args, **kwargs)

            model_call = bounded_chat
            try:
                with local_client() as client:
                    models = client.list().model_dump(mode='json').get('models', [])
                report['model_metadata'] = next((entry for entry in models
                    if entry.get('model') == report['model']
                    or entry.get('name') == report['model']), None)
            except Exception as exc:
                report['model_metadata_error'] = type(exc).__name__
        report['model_calls_attempted'] = 0
        _write_report(output, report)
        for case in selected:
            if budget['calls'] >= max_calls \
                    or time.perf_counter() - budget['started'] >= max_seconds:
                report['errors'].append('EvaluationBudgetError')
                break
            entry = {'id': case['id'], 'status': 'running',
                     'expected': case['expected'], 'model_calls': []}
            report['cases'].append(entry)
            _write_report(output, report)

            def progress(partial):
                entry.update(partial)
                entry['status'] = 'running'
                report['model_calls_attempted'] = budget['calls']
                _write_report(output, report)

            with factory() as directory:
                entry.update(run_case(case, Path(directory), model_call=model_call,
                                      budget=budget, on_progress=progress,
                                      decision_condition=decision_condition,
                                      validator_variant=validator_variant,
                                      extractor_variant=extractor_variant,
                                      option_overrides=option_overrides))
            entry['status'] = 'complete'
            if entry.get('error'):
                report['errors'].append({'case_id': case['id'],
                                         'type': entry['error']})
            report['model_calls_attempted'] = budget['calls']
            report['metrics'] = summarize([row for row in report['cases']
                                           if row.get('status') == 'complete'])
            _write_report(output, report)
        report['complete'] = len(report['cases']) == len(selected) \
            and all(row.get('status') == 'complete' and not row.get('error')
                    for row in report['cases'])
        _write_report(output, report)
        return report
    except Exception:
        _write_report(output, report)
        raise


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', required=True, type=Path)
    parser.add_argument('--overwrite', action='store_true')
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--fixture', default=FIXTURE, type=Path)
    parser.add_argument('--decision-condition', choices=DECISION_CONDITIONS,
                        default='leave_pending')
    parser.add_argument('--validator-variant', choices=VALIDATOR_VARIANTS, default='production',
                        help='Use production or an evaluation-only validator prompt.')
    parser.add_argument('--extractor-variant', choices=EXTRACTOR_VARIANTS, default='production',
                        help='Use production or an evaluation-only user extraction prompt.')
    parser.add_argument('--score-report', type=Path)
    parser.add_argument('--semantic-review', type=Path)
    parser.add_argument('--split', choices=('all', 'dev', 'holdout'), default='all')
    parser.add_argument('--max-cases', type=int, default=30)
    parser.add_argument('--max-calls', type=int, default=80)
    parser.add_argument('--timeout-seconds', type=int, default=120)
    parser.add_argument('--max-seconds', type=int, default=1800)
    parser.add_argument('--num-ctx', type=int, help='Set the same inference context size across comparison arms.')
    parser.add_argument('--num-predict', type=int, help='Set the same output ceiling across comparison arms.')
    args = parser.parse_args(argv)
    output = args.output.resolve()
    if not output.is_relative_to((ROOT / '.reliability-tmp').resolve()):
        parser.error('CLI output must be under .reliability-tmp.')
    if args.score_report or args.semantic_review:
        if not (args.score_report and args.semantic_review) or args.live:
            parser.error('Offline scoring requires --score-report and --semantic-review together.')
        report = score_semantic_review(args.score_report, args.semantic_review,
                                      output, overwrite=args.overwrite)
    else:
        report = evaluate(args.output, fixture=args.fixture, live=args.live, split=args.split,
                          max_cases=args.max_cases,
                          max_calls=args.max_calls,
                          timeout_seconds=args.timeout_seconds,
                          max_seconds=args.max_seconds, overwrite=args.overwrite,
                          decision_condition=args.decision_condition,
                          validator_variant=args.validator_variant,
                          extractor_variant=args.extractor_variant,
                          num_ctx=args.num_ctx, num_predict=args.num_predict)
    print(json.dumps({'live': report['live'],
                      'prepared': len(report.get('prepared_cases', [])),
                      'completed': sum(row.get('status') == 'complete'
                                       for row in report['cases']),
                      'model_calls_attempted': report.get('model_calls_attempted', 0),
                      'metrics': report['metrics']}, ensure_ascii=False))
    return 0 if not args.live or report.get('complete') else 1


if __name__ == '__main__':
    raise SystemExit(main())
