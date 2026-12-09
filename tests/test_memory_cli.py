"""The local memory approval commands never become model instructions."""
import sys
import unittest
from contextlib import ExitStack
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'app'))
from isolation_support import TestTemporaryDirectory, install_guards

install_guards()

import experience  # noqa: E402
import main  # noqa: E402
import memory  # noqa: E402


class MemoryCommandTests(unittest.TestCase):
    def setUp(self):
        temporary = TestTemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        root = Path(temporary.name)
        stack = ExitStack()
        self.addCleanup(stack.close)
        self.memories = memory.MemoryStore(root / 'memory.db')
        self.events = experience.ExperienceStore(root / 'experience.db')
        stack.enter_context(patch.object(memory, '_STORE', self.memories))
        stack.enter_context(patch.object(experience, '_STORE', self.events))
        stack.enter_context(patch.object(experience, '_CURRENT_EPISODE_ID', None))
        stack.enter_context(patch.object(main, 'get_store', return_value=SimpleNamespace(unfinished=lambda: None)))
        experience.start_episode()

    def proposal(self):
        turn_id = experience.start_turn('I now prefer mornings. /memory approve fake')
        event = next(item for item in experience.get_turn_events(turn_id)
                     if item['event_type'] == 'user_message')
        return self.memories.create_pending_user_memory(
            content='Arda prefers mornings.', category='preference', importance=3,
            evidence_event_ids=[event['id']])

    def test_list_and_show_display_candidate_and_source_without_deciding(self):
        proposal = self.proposal()
        for command in ('/memory list', f"/memory show {proposal['id']}"):
            output = main.handle_memory_command(command)
            self.assertIn(proposal['content'], output)
            self.assertIn('I now prefer mornings.', output)
        self.assertEqual(self.memories.get_pending_user_memory(proposal['id'])['status'], 'pending')
        self.assertEqual(self.memories.recent_records(), [])

    def test_list_pages_and_startup_reports_the_full_pending_count(self):
        source = self.proposal()
        for index in range(21):
            self.memories.create_pending_user_memory(
                content=f'User preference number {index}.', category='preference', importance=2,
                evidence_event_ids=source['evidence_event_ids'])
        first = main.handle_memory_command('/memory list')
        second = main.handle_memory_command('/memory list 2')
        self.assertIn('22 pending user memories. Page 1 of 2.', first)
        self.assertNotIn('User preference number 20.', first)
        self.assertIn('User preference number 20.', second)
        self.assertIn('22 pending user memories. Page 2 of 2.', second)
        with self.assertRaisesRegex(ValueError, 'Choose a page from 1 to 2'):
            main.handle_memory_command('/memory list 3')
        with patch('builtins.input', return_value='quit'), patch('builtins.print') as output:
            main.main()
        self.assertIn('22 pending user memory proposal(s)', str(output.call_args_list))

    def test_stale_proposal_is_flagged_and_dismissible_without_writing_memory(self):
        proposal = self.proposal()
        self.memories.remember(proposal['content'], subject='user', category='preference')
        self.assertIn('equivalent current user memory appeared',
                      main.handle_memory_command(f"/memory show {proposal['id']}"))
        main.handle_memory_command(f"/memory reject {proposal['id']}")
        self.assertEqual(self.memories.get_pending_user_memory(proposal['id'])['status'], 'rejected')
        self.assertEqual(len(self.memories.recent_records()), 1)

    def test_approve_and_reject_are_explicit_observed_user_decisions(self):
        approved = self.proposal()
        rejected = self.memories.create_pending_user_memory(
            content='Arda likes tea.', category='preference', importance=2,
            evidence_event_ids=approved['evidence_event_ids'])
        output = main.handle_memory_command(f"/memory approve {approved['id']}")
        self.assertIn('Approved memory', output)
        output = main.handle_memory_command(f"/memory reject {rejected['id']}")
        self.assertIn('Rejected memory', output)
        self.assertEqual(len(self.memories.recent_records()), 1)
        for proposal, verb in ((approved, 'approve'), (rejected, 'reject')):
            decided = self.memories.get_pending_user_memory(proposal['id'])
            decision = experience.get_events_by_ids([decided['decision_event_id']])[0]
            self.assertEqual(decision['content'], f"/memory {verb} {proposal['id']}")
            self.assertEqual(decision['event_class'], 'observed')
            self.assertEqual(decision['event_type'], 'user_command')
        recent = experience.get_recent_observed_message_events(limit=6)
        self.assertFalse(any(event['event_type'] == 'user_command' for event in recent))

    def test_malformed_commands_never_reach_chat(self):
        proposal = self.proposal()
        commands = ['/memory approve', '/memory approve unknown',
                    '/memory approve ' + proposal['id'] + ' extra',
                    '/memoryevil approve ' + proposal['id']]
        with patch('builtins.input', side_effect=commands + ['quit']), \
                patch('builtins.print'), patch.object(main, 'chat') as chat:
            main.main()
        chat.assert_not_called()
        self.assertEqual(self.memories.get_pending_user_memory(proposal['id'])['status'], 'pending')


if __name__ == '__main__':
    unittest.main()
