"""Carry structured exposure references alongside actor text until delivery."""

import json


class MemoryEvidenceText(str):
    def __new__(cls, text, *, selection_path=None, memory_references=()):
        value = super().__new__(cls, text)
        value.selection_path = selection_path
        value.memory_references = tuple(memory_references)
        return value


def memory_reference(memory):
    source = memory.get('source')
    return {
        'memory_id': memory['id'],
        'subject': memory.get('subject'),
        'memory_source': (source if source in {'conversation', 'reflection', 'self',
                                               'user_approved_reflection'} else None),
        'active': bool(memory.get('active')),
        'valid_from': memory.get('valid_from'),
        'valid_until': memory.get('valid_until'),
        'evidence_event_ids': list(memory.get('evidence_event_ids', ())),
    }


class ToolEvidenceText(str):
    def __new__(cls, text, *, result_event_id=None, memory_references=(), selection_path=None,
                historical_event_ids=(), historical_tool_results=()):
        value = super().__new__(cls, text)
        value.result_event_id = result_event_id
        value.selection_path = selection_path
        value.memory_references = tuple(memory_references)
        value.historical_event_ids = tuple(historical_event_ids)
        value.historical_tool_results = tuple(historical_tool_results)
        return value


def annotate_tool_result(tool_name, result, result_event_id):
    if tool_name == 'search_memory' and isinstance(result, MemoryEvidenceText):
        return ToolEvidenceText(result, result_event_id=result_event_id,
                                selection_path=result.selection_path,
                                memory_references=result.memory_references)
    if tool_name == 'search_experience':
        try:
            data = json.loads(result)
        except (TypeError, ValueError):
            return result
        if isinstance(data, dict) and data.get('status') == 'ok' and isinstance(data.get('matches'), list):
            matches = [match for match in data['matches'] if isinstance(match, dict)
                       and isinstance(match.get('event_id'), str) and match['event_id']]
            tool_results = [
                {'result_event_id': match['event_id'], 'tool': match['tool_name'],
                 'status': match['tool_status']}
                for match in matches
                if match.get('event_type') == 'tool_result' and match.get('speaker') == 'tool'
                and isinstance(match.get('tool_name'), str) and isinstance(match.get('tool_status'), str)
            ]
            return ToolEvidenceText(result, result_event_id=result_event_id,
                                    historical_event_ids=dict.fromkeys(match['event_id'] for match in matches),
                                    historical_tool_results=tool_results)
    return result


def supplied_historical_tool_results(messages):
    for message in messages:
        content = message.get('content')
        if (message.get('role') == 'tool' and message.get('tool_name') == 'search_experience'
                and isinstance(content, ToolEvidenceText)):
            yield from content.historical_tool_results


def supplied_evidence(messages):
    trace = {'schema_version': 1, 'retrieval_path': None, 'context_memory': [],
             'tool_memory': [], 'historical_event_ids': [], 'historical_details': [],
             'memory_searches': []}
    for message in messages:
        content = message.get('content')
        role = message.get('role')
        if role == 'system' and isinstance(content, MemoryEvidenceText):
            trace['retrieval_path'] = content.selection_path
            trace['context_memory'] = list(content.memory_references)
        if role == 'tool' and isinstance(content, ToolEvidenceText):
            if content.selection_path is not None:
                trace['memory_searches'].append({'tool_result_event_id': content.result_event_id,
                                                 'selection_path': content.selection_path})
            for reference in content.memory_references:
                trace['tool_memory'].append(dict(reference, tool_result_event_id=content.result_event_id,
                                                 selection_path=content.selection_path))
            for event_id in content.historical_event_ids:
                trace['historical_details'].append({'event_id': event_id, 'source': 'experience_search',
                                                    'tool_result_event_id': content.result_event_id})
    trace['historical_event_ids'] = list(dict.fromkeys(
        reference['event_id'] for reference in trace['historical_details']))
    return trace
