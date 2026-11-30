"""Fictional fixture built only in the caller's temporary demo directory."""

from contextlib import closing
import json
import sqlite3


EARLIER = "2026-01-01T10:00:00+00:00"
LATER = "2026-01-02T10:00:00+00:00"


def create_demo_files(directory):
    memory_db = directory / "demo-memory.db"
    experience_db = directory / "demo-conversation.db"
    earlier_content = "Kullanıcı, odaklanma işleri için sabahları tercih ediyor."
    later_content = "Kullanıcı, odaklanma işleri için artık öğleden sonrayı tercih ediyor."
    pending_content = "Kullanıcı, haftalık planını pazar akşamları hazırlıyor."
    with closing(sqlite3.connect(memory_db)) as db, db:
        db.executescript("""
            CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT, subject TEXT,
                category TEXT, source TEXT, active INTEGER, valid_from TEXT, valid_until TEXT,
                supersedes_memory_id TEXT, updated_at TEXT, evidence_event_ids_json TEXT);
            CREATE TABLE pending_user_memories (id TEXT PRIMARY KEY, content TEXT, status TEXT,
                created_at TEXT, decided_at TEXT, decision_event_id TEXT, resulting_memory_id TEXT,
                source_episode_id TEXT, supersedes_memory_id TEXT, evidence_event_ids_json TEXT);
        """)
        db.executemany("INSERT INTO memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            ("memory-old", earlier_content, "user", "preference", "reflection", 0, EARLIER, LATER,
             None, LATER, '["source-old"]'),
            ("memory-new", later_content, "user", "preference", "user_approved_reflection", 1, LATER, None,
             "memory-old", LATER, '["source-new"]'),
            ("memory-forgotten", "Kullanıcı daha önce çalışma listesi için Ada adını kullanıyordu.",
             "user", "fact", "reflection", 0, EARLIER, None, None, LATER, '[]'),
        ))
        db.executemany("INSERT INTO pending_user_memories VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            ("proposal-approved", later_content, "approved", LATER, LATER, "approval-event", "memory-new",
             "session-new", "memory-old", '["source-new"]'),
            ("proposal-waiting", pending_content, "pending", LATER, None, None, None,
             "session-new", None, '["source-pending"]'),
            ("proposal-rejected", "Kullanıcı, haftalık planını cumartesi akşamları hazırlıyor.",
             "rejected", LATER, LATER, "rejection-event", None, "session-new", None, '["source-pending"]'),
        ))

    def trace(reply_id, references=(), historic=()):
        return json.dumps({"schema_version": 1, "assistant_event_id": reply_id,
                           "retrieval_path": "semantic", "context_memory": list(references),
                           "tool_memory": [], "historical_event_ids": list(historic),
                           "historical_details": [{"source": "experience_search", "event_id": event,
                                                   "tool_result_event_id": "result-recall"} for event in historic]})

    context = {"memory_id": "memory-old", "active": True, "valid_from": EARLIER, "valid_until": None,
               "subject": "user", "memory_source": "reflection", "evidence_event_ids": ["source-old"]}
    prior_search = json.dumps({"status": "ok", "matches": [
        {"event_id": "source-old", "speaker": "user", "created_at": EARLIER,
         "snippet": "Odaklanmam gereken işlere sabah başlarım."},
        {"event_id": "source-tool", "speaker": "tool", "created_at": EARLIER,
         "snippet": "read_source [ok]", "tool_status": "ok"},
    ]}, ensure_ascii=False)
    with closing(sqlite3.connect(experience_db)) as db, db:
        db.executescript("""
            CREATE TABLE episodes (id TEXT PRIMARY KEY, started_at TEXT);
            CREATE TABLE events (seq INTEGER PRIMARY KEY, id TEXT UNIQUE, episode_id TEXT, turn_id TEXT,
                event_class TEXT, event_type TEXT, actor TEXT, content TEXT, metadata_json TEXT, created_at TEXT);
        """)
        db.executemany("INSERT INTO episodes VALUES (?, ?)", (("session-old", EARLIER), ("session-new", LATER)))
        db.executemany("INSERT INTO events VALUES (NULL, ?, ?, ?, ?, ?, ?, ?, ?, ?)", (
            ("source-old", "session-old", "turn-no-trace", "observed", "user_message", "arda",
             "Odaklanmam gereken işlere sabah başlarım.", "{}", EARLIER),
            ("source-tool", "session-old", "turn-no-trace", "observed", "tool_result", "tool",
             "İncelenen notun ham içeriği burada kayıtlı.", '{"tool_name":"read_source","status":"ok"}', EARLIER),
            ("reply-no-trace", "session-old", "turn-no-trace", "observed", "assistant_message", "aperture",
             "Anladım, odaklanmak için sabahları tercih ediyorsun.", "{}", EARLIER),
            ("message-recall", "session-new", "turn-recall", "observed", "user_message", "arda",
             "Odaklanma işlerini günün hangi bölümüne ayırıyordum?", "{}", LATER),
            ("result-recall", "session-new", "turn-recall", "observed", "tool_result", "tool",
             prior_search, '{"tool_name":"search_experience","status":"ok"}', LATER),
            ("reply-recall", "session-new", "turn-recall", "observed", "assistant_message", "aperture",
             "Daha önce bu işleri sabah yaptığını söylemiştin.", "{}", LATER),
            ("trace-recall", "session-new", "turn-recall", "derived", "turn_evidence_trace", "system",
             "", trace("reply-recall", [context], ["source-old", "source-tool"]), LATER),
            ("source-new", "session-new", "turn-new", "observed", "user_message", "arda",
             "Artık odaklanmak için öğleden sonrayı tercih ediyorum.", "{}", LATER),
            ("reply-new", "session-new", "turn-new", "observed", "assistant_message", "aperture",
             "Yeni tercihin öğleden sonra.", "{}", LATER),
            ("trace-empty", "session-new", "turn-new", "derived", "turn_evidence_trace", "system",
             "", trace("reply-new"), LATER),
            ("approval-event", "session-new", None, "observed", "user_command", "arda",
             "/memory approve proposal-approved", "{}", LATER),
            ("source-pending", "session-new", "turn-pending", "observed", "user_message", "arda",
             "Haftalık planımı pazar akşamları yaparım.", "{}", LATER),
            ("rejection-event", "session-new", None, "observed", "user_command", "arda",
             "/memory reject proposal-rejected", "{}", LATER),
        ))
    return memory_db, experience_db
