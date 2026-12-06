"""Run and summarize the frozen, synthetic English actor sessions serially."""

import argparse
import json
from contextlib import contextmanager
from pathlib import Path
from unittest.mock import patch

import english_conversation_eval as evaluation


FIXTURE = evaluation.ROOT / 'evaluations/english_conversation/baseline.json'


def _summary(session, state):
    turns = state['turns']
    final = turns[-1] if turns else {}
    calls = [call for call in state['calls'] if call['turn'] == len(turns)]
    completed = (
        len(turns) == len(session['turns']) and final.get('status') == 'returned'
        and any(call['stage'] == 'actor' and call['status'] == 'returned' for call in calls)
    )
    attempts = [
        tool
        for call in calls
        if call['module'] == 'llm'
        for tool in call.get('response', {}).get('message', {}).get('tool_calls', [])
    ]
    events = state['snapshot']['databases']['experience']['events']
    user_turns = [event['turn_id'] for event in events if event['event_type'] == 'user_message'
                  and event['event_class'] == 'observed']
    final_turn_id = user_turns[len(turns) - 1] if completed and len(user_turns) >= len(turns) else None
    tool_events = []
    if final_turn_id:
        for event in events:
            if (event['turn_id'] != final_turn_id or event['event_class'] != 'observed'
                    or event['event_type'] not in ('tool_call', 'tool_result')):
                continue
            metadata = json.loads(event['metadata_json'])
            tool_events.append({
                'id': event['id'], 'type': event['event_type'], 'content': event['content'],
                'tool': metadata.get('tool_name'), 'status': metadata.get('status'),
            })
    actor_model = state['conditions']['actor_model']
    installed = state.get('host_before', {}).get('installed_models', {}).get('models', [])
    digest = next((model.get('digest') for model in installed if model.get('model') == actor_model), None)
    return {
        'id': session['id'],
        'split': session['split'],
        'scenario': session['scenario'],
        'criterion': session['criterion'],
        'artifact': session['id'] + '.json',
        'actor_model': actor_model,
        'actor_model_digest': digest,
        'status': 'completed' if completed else 'incomplete',
        'final_answer': final.get('answer') if completed else None,
        'final_turn_tool_attempts': attempts if completed else [],
        'final_turn_tool_dispatch_log': final.get('tools', []) if completed else [],
        'final_turn_tool_events': tool_events,
        'inference_errors': [call.get('error') for call in state['calls'] if call['status'] == 'error'],
        'calls': len(state['calls']),
    }


def run(output, *, live=False, split='all', seed=42, timeout=25, system_note='', num_ctx=None):
    """Preserve full turns and raw requests via the existing actor evaluator."""
    if not 1 <= timeout <= 120:
        raise ValueError('Timeout must be between 1 and 120 seconds.')
    output = Path(output).resolve()
    _, manifest = evaluation.load_manifest(FIXTURE)
    sessions = [item for item in manifest['sessions'] if split in ('all', item['split'])]
    if not sessions:
        raise ValueError('Select all, dev, or holdout.')
    if output.exists() and any(output.iterdir()):
        raise ValueError('Use a new output directory for each run.')
    original_runtime = evaluation.isolated_runtime
    original_prompt = evaluation.initial_system_prompt
    original_metadata = evaluation.host_metadata
    original_local_client = evaluation.local_client

    @contextmanager
    def seeded_runtime(*args, **kwargs):
        with original_runtime(*args, **kwargs) as (modules, capture):
            actor = modules['llm']
            with patch.object(actor, 'ACTOR_OPTIONS', dict(actor.ACTOR_OPTIONS, seed=seed)):
                yield modules, capture

    report = {
        'study_id': manifest['study_id'],
        'live': live,
        'split': split,
        'actor_seed': seed,
        'timeout_seconds': timeout,
        'context_tokens': num_ctx,
        'reply_path': 'production',
        'system_note': system_note,
        'cases': [],
    }
    with (
        patch.object(evaluation, 'isolated_runtime', seeded_runtime),
        patch.object(evaluation, 'initial_system_prompt',
                     side_effect=lambda: original_prompt() + ('\n\n' + system_note if system_note else '')),
        patch.object(evaluation, 'local_client', side_effect=lambda: original_local_client(timeout=timeout)),
        patch.object(evaluation, 'host_metadata',
                     side_effect=lambda *args: dict(original_metadata(*args), timeout_seconds=timeout)),
    ):
        for session in sessions:
            state = evaluation.run_session(FIXTURE, session['id'], output_dir=output,
                                           live=live, turn_count=len(session['turns']),
                                           production_reply=True, num_ctx=num_ctx)
            if live:
                report['cases'].append(_summary(session, state))
            else:
                report['cases'].append({
                    'id': session['id'], 'status': 'planned', 'turns': len(state['planned_turns']),
                    'artifact': session['id'] + '.dryrun.json',
                })
            evaluation.save_json(output / 'summary.json', report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--live', action='store_true')
    parser.add_argument('--split', choices=('all', 'dev', 'holdout'), default='all')
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--timeout', type=float, default=25)
    parser.add_argument('--num-ctx', type=int, help='Use one context size for every inference role.')
    parser.add_argument('--system-note-file', type=Path, help='Optional evaluation-only addition to the system prompt.')
    args = parser.parse_args()
    note = args.system_note_file.read_text(encoding='utf-8').strip() if args.system_note_file else ''
    report = run(args.output_dir, live=args.live, split=args.split, seed=args.seed,
                 timeout=args.timeout, system_note=note, num_ctx=args.num_ctx)
    for case in report['cases']:
        print(case['id'], case['status'])
    raise SystemExit(int(any(case['status'] == 'incomplete' or case.get('inference_errors')
                             for case in report['cases'])))


if __name__ == '__main__':
    main()
