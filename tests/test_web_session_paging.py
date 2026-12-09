"""Check SQL pages and the memory/experience read boundary on synthetic data."""

from contextlib import closing
from pathlib import Path
import sqlite3
import unittest
from unittest.mock import patch

from isolation_support import TestTemporaryDirectory
from memory_panel_demo import create_demo_files
from web_data import WorkspaceData, session_page, session_row


class WebSessionPagingTests(unittest.TestCase):
    def test_pages_preserve_total_order_and_search_preview(self):
        directory = Path(self.enterContext(TestTemporaryDirectory()))
        memory_db, experience_db = create_demo_files(directory)
        with (patch('memory_panel_data._memory_snapshot', side_effect=AssertionError('unrelated memory query')),
              patch.object(WorkspaceData, '_read_sessions', side_effect=AssertionError('unrelated session list'))):
            view = WorkspaceData(memory_db, experience_db)
            self.assertTrue(view.turns('session-new'))
        recent = session_page(experience_db, '', 1, 0)
        earlier = session_page(experience_db, '', 1, 1)
        self.assertEqual(recent['total'], 2)
        self.assertEqual(earlier['total'], 2)
        self.assertEqual([recent['items'][0]['id'], earlier['items'][0]['id']],
                         ['session-new', 'session-old'])
        self.assertEqual(session_row(experience_db, 'session-new'), recent['items'][0])
        matches = session_page(experience_db, 'PAZAR', 1, 0)
        self.assertEqual(matches['total'], 1)
        self.assertIn('pazar', matches['items'][0]['preview'].casefold())
        id_match = session_page(experience_db, 'SESSION-OLD', 1, 0)
        self.assertEqual(id_match['total'], 1)
        self.assertEqual(id_match['items'][0]['id'], 'session-old')
        self.assertIsNone(id_match['items'][0]['preview'])
        self.assertIsNone(session_row(experience_db, 'absent'))

    def test_legacy_event_only_store_still_lists_conversations(self):
        directory = Path(self.enterContext(TestTemporaryDirectory()))
        path = directory / 'legacy.db'
        with closing(sqlite3.connect(path)) as db, db:
            db.execute('CREATE TABLE events (id TEXT, episode_id TEXT, turn_id TEXT, event_type TEXT, content TEXT)')
            db.execute("INSERT INTO events VALUES ('one', 'legacy', 'turn', 'user_message', 'Old note')")
        self.assertEqual(session_page(path, 'note', 20, 0),
                         {'items': [{'id': 'legacy', 'started_at': None, 'preview': 'Old note', 'metadata': {}}],
                          'total': 1, 'available': True})
