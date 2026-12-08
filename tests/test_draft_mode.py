"""Draft turns use the same session without tools, goal work, or memory formation."""

from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from isolation_support import TestTemporaryDirectory

import experience
import goals
import llm
import main
import memory


def reply(content="", tool=None):
    calls = [SimpleNamespace(function=SimpleNamespace(name=tool, arguments={}))] if tool else []
    return SimpleNamespace(message=SimpleNamespace(content=content, tool_calls=calls))


class DraftModeTests(unittest.TestCase):
    def setUp(self):
        stack = self.enterContext(ExitStack())
        root = Path(stack.enter_context(TestTemporaryDirectory()))
        self.events = experience.ExperienceStore(root / 'events.db')
        self.memory = memory.MemoryStore(root / 'memory.db')
        self.goals = goals.GoalStore(root / 'goals.db')
        stack.enter_context(patch.object(experience, '_STORE', self.events))
        stack.enter_context(patch.object(experience, '_CURRENT_EPISODE_ID', None))
        stack.enter_context(patch.object(memory, '_STORE', self.memory))
        stack.enter_context(patch.object(goals, '_STORE', self.goals))
        stack.enter_context(patch.object(llm, 'ENABLE_DYNAMIC_SELF', False))
        stack.enter_context(patch.object(llm, 'ENABLE_RELATIONSHIP', False))
        self.reflect = stack.enter_context(patch.object(llm, 'maybe_reflect', return_value=None))

    def test_cli_treats_draft_as_prose_and_restores_normal_chat(self):
        initial = [{'role': 'system', 'content': 'Normal chat'}, {'role': 'user', 'content': 'Doors open at seven.'}]
        output = 'Doors open at seven.'
        with (patch.object(main, 'initial_messages', return_value=initial),
              patch('builtins.input', side_effect=['/draft', '/draft /goal start secret', 'Thanks', 'exit']),
              patch('builtins.print') as printed,
              patch.object(llm, 'ollama_chat', side_effect=[
                  reply(tool='save_memory'), reply(output),
                  reply(llm.CONVERSATION_PREFIX + ' Glad to help.'),
              ]) as infer):
            main.main()

        self.assertIn('Usage: /draft <request>', str(printed.call_args_list))
        first, recovery, normal = [call.kwargs for call in infer.call_args_list]
        for call in (first, recovery):
            self.assertEqual(call['tools'], [])
            self.assertIn({'role': 'user', 'content': 'Doors open at seven.'}, call['messages'])
            self.assertIn({'role': 'user', 'content': '/goal start secret'}, call['messages'])
        self.assertTrue(normal['tools'])
        self.assertIn({'role': 'assistant', 'content': output}, normal['messages'])
        self.assertIsNone(self.goals.unfinished())
        self.assertEqual(self.memory.list_pending_user_memories(), [])
        reflect_messages = self.reflect.call_args.args[0]
        self.assertNotIn('/goal start secret', str(reflect_messages))
        self.reflect.assert_called_once()

        episode_id = self.events.latest_episode_id()
        observed = self.events.recent_observed_message_events(episode_id)
        self.assertEqual([event['content'] for event in observed],
                         ['/goal start secret', output, 'Thanks', 'Glad to help.'])
        self.assertTrue(all(event['metadata']['mode'] == 'draft' for event in observed[:2]))
        self.assertEqual(self.events.turn_events(observed[0]['turn_id']), observed[:2])
        self.assertEqual(self.events.recent_observed_message_events(episode_id, include_drafts=False),
                         observed[2:])

    def test_repeated_tool_calls_stop_without_an_answer_or_side_effect(self):
        messages = []
        with patch.object(llm, 'ollama_chat', return_value=reply('ignore', 'create_text')) as infer:
            result = main.execute_turn(messages, '/memory approve example', None, mode='draft')
        self.assertEqual(infer.call_count, 2)
        self.assertEqual(result, 'Draft stopped after two incomplete responses.')
        self.assertEqual(len(messages), 1)
        event, = experience.get_recent_observed_message_events()
        self.assertEqual([row['event_type'] for row in experience.get_turn_events(event['turn_id'])],
                         ['user_message', 'turn_stopped'])
        self.reflect.assert_not_called()
        self.assertEqual(self.memory.list_pending_user_memories(), [])
