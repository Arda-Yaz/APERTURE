"""Read-only persistence adapter for the standalone APERTURE memory panel."""

from __future__ import annotations

from collections import Counter, defaultdict
from contextlib import closing
from datetime import datetime, timezone
from functools import cached_property
import json
import math
from pathlib import Path
import sqlite3


DATA_DIR = Path(__file__).resolve().parent.parent / "data"
MEMORY_DB = DATA_DIR / "aperture_memory.db"
EXPERIENCE_DB = DATA_DIR / "aperture_experience.db"
EXPERIENCE_VIEW_COLUMNS = {"id", "episode_id", "turn_id", "event_type", "content"}


def _decode(value):
    try:
        return json.loads(value)
    except (ValueError, TypeError):
        return None


def _ids(values) -> list[str]:
    if not isinstance(values, list):
        return []
    return list(dict.fromkeys(value for value in values if isinstance(value, str) and value))


def _date(value) -> datetime | None:
    if not isinstance(value, str):
        return None
    try:
        result = datetime.fromisoformat(value)
    except ValueError:
        return None
    return result if result.tzinfo else result.replace(tzinfo=timezone.utc)


def _memory_status(active, valid_from, valid_until, has_successor, now):
    if active == 0:
        if has_successor:
            return "superseded"
        return "expired" if valid_until else "forgotten"
    if active != 1:
        return "unknown"
    start, end = _date(valid_from), _date(valid_until)
    if start and now < start:
        return "future"
    if end and now >= end:
        return "expired"
    return "active"


class ReadOnlyDatabase:
    def __init__(self, path: Path):
        self.path = Path(path)
        self.issue = ""

    def connect(self):
        connection = sqlite3.connect(f"{self.path.resolve().as_uri()}?mode=ro", uri=True, timeout=1)
        try:
            connection.execute("PRAGMA query_only = ON")
        except sqlite3.Error:
            connection.close()
            raise
        connection.row_factory = sqlite3.Row
        return connection

    def read(self, operation, default):
        self.issue = ""
        try:
            with closing(self.connect()) as connection:
                return operation(connection)
        except (OSError, sqlite3.Error):
            self.issue = ("Database could not be read." if self.path.is_file()
                          else "Database file unavailable.")
            return default


def _columns(connection, table):
    return {row["name"] for row in connection.execute(f"PRAGMA table_info({table})")}


def _projection(columns, fields):
    return ", ".join(field if field in columns else f"NULL AS {field}" for field in fields)


def _memory_snapshot(connection):
    columns = _columns(connection, "memories")
    if not {"id", "content"} <= columns:
        return None, None, columns

    fields = _projection(columns, ("id", "content", "subject", "source", "active", "category",
                                   "valid_from", "valid_until", "supersedes_memory_id",
                                   "created_at", "updated_at", "evidence_event_ids_json"))
    result = {}
    for row in connection.execute(f"SELECT {fields} FROM memories ORDER BY updated_at DESC, id"):
        record = dict(row)
        record["event_ids"] = _ids(_decode(record["evidence_event_ids_json"]))
        result[record["id"]] = record

    pending_columns = _columns(connection, "pending_user_memories")
    proposals = None
    if {"id", "status"} <= pending_columns:
        fields = _projection(pending_columns, ("id", "status", "content", "created_at", "decided_at",
                                               "decision_event_id", "resulting_memory_id", "source_episode_id",
                                               "supersedes_memory_id", "evidence_event_ids_json"))
        proposals = [dict(row) for row in connection.execute(
            f"SELECT {fields} FROM pending_user_memories ORDER BY (status = 'pending') DESC, created_at DESC, id")]
        for proposal in proposals:
            proposal["event_ids"] = _ids(_decode(proposal["evidence_event_ids_json"]))
    return result, proposals, columns


EVENT_FIELDS = ("id", "episode_id", "turn_id", "event_class", "event_type", "actor", "content",
                "metadata_json", "created_at", "seq")


def _event(row):
    result = dict(row)
    metadata = _decode(result.pop("metadata_json"))
    result["metadata"] = metadata if isinstance(metadata, dict) else {}
    return result


def _select_trace(events, reply_id):
    for event in reversed(events):
        if event["event_type"] != "turn_evidence_trace" or event["event_class"] != "derived":
            continue
        trace = event["metadata"]
        if (trace.get("assistant_event_id") == reply_id and type(trace.get("schema_version")) is int
                and trace["schema_version"] == 1):
            required = ("context_memory", "tool_memory", "historical_event_ids")
            if (all(isinstance(trace.get(key), list) for key in required)
                    and all(_valid_trace_ref(ref) for key in required[:2] for ref in trace[key])
                    and len(_ids(trace["historical_event_ids"])) == len(trace["historical_event_ids"])):
                return trace
    return None


def _valid_trace_ref(ref):
    if not isinstance(ref, dict) or not isinstance(ref.get("memory_id"), str) or not ref["memory_id"]:
        return False
    text_fields = ("valid_from", "valid_until", "subject", "memory_source", "selection_path", "tool_result_event_id")
    if any(ref.get(key) is not None and not isinstance(ref[key], str) for key in text_fields):
        return False
    if ref.get("active") is not None and type(ref["active"]) is not bool:
        return False
    return ("evidence_event_ids" not in ref or isinstance(ref["evidence_event_ids"], list))


def historical_search_matches(events, reply_id, trace):
    """Recover the excerpts supplied by this reply's linked historical searches."""
    details = trace.get("historical_details")
    if not isinstance(details, list):
        return {}
    originals = set(trace["historical_event_ids"])
    linked = defaultdict(set)
    for detail in details:
        if not isinstance(detail, dict) or detail.get("source") != "experience_search":
            continue
        source_id, result_id = detail.get("event_id"), detail.get("tool_result_event_id")
        if isinstance(source_id, str) and source_id in originals and isinstance(result_id, str):
            linked[result_id].add(source_id)

    matches = defaultdict(list)
    for event in events:
        if event["id"] == reply_id:
            break
        if (event["id"] not in linked or event["event_class"] != "observed"
                or event["event_type"] != "tool_result" or event["actor"] != "tool"
                or event["metadata"].get("tool_name") != "search_experience"
                or event["metadata"].get("status") != "ok"):
            continue
        result = _decode(event["content"])
        if (not isinstance(result, dict) or result.get("status") != "ok"
                or not isinstance(result.get("matches"), list)):
            continue
        for match in result["matches"]:
            if not isinstance(match, dict) or not isinstance(match.get("snippet"), str):
                continue
            source_id = match.get("event_id")
            if isinstance(source_id, str) and source_id in linked[event["id"]]:
                matches[source_id].append((event["id"], match))
    return matches


class PanelData:
    def __init__(self, memory_db: Path = MEMORY_DB, experience_db: Path = EXPERIENCE_DB):
        self.memory_db = ReadOnlyDatabase(memory_db)
        self.experience_db = ReadOnlyDatabase(experience_db)
        self.now = datetime.now(timezone.utc)

    @cached_property
    def _memory(self):
        return self.memory_db.read(_memory_snapshot, (None, None, set()))

    @property
    def memories(self):
        return self._memory[0]

    @property
    def proposals(self):
        return self._memory[1]

    @property
    def memory_columns(self):
        return self._memory[2]

    @cached_property
    def event_columns(self):
        return self.experience_db.read(lambda db: _columns(db, "events"), set())

    @property
    def experience_available(self):
        return EXPERIENCE_VIEW_COLUMNS <= self.event_columns

    @cached_property
    def sessions(self):
        if not self.experience_available:
            return None
        return self.experience_db.read(self._read_sessions, None)

    @cached_property
    def proposals_by_id(self):
        return {proposal["id"]: proposal for proposal in self.proposals or []}

    @cached_property
    def successors(self):
        successors = defaultdict(list)
        for record in (self.memories or {}).values():
            if record["supersedes_memory_id"]:
                successors[record["supersedes_memory_id"]].append(record["id"])
        return successors

    @cached_property
    def approvals(self):
        approvals = defaultdict(list)
        for proposal in self.proposals or []:
            if (proposal["status"] == "approved" and proposal["resulting_memory_id"]
                    and proposal["decision_event_id"]):
                approvals[proposal["resulting_memory_id"]].append(proposal)
        return approvals

    def _read_sessions(self, connection):
        episode_columns = _columns(connection, "episodes")
        if "id" in episode_columns:
            fields = _projection(episode_columns, ("id", "started_at"))
            return [dict(row) for row in connection.execute(
                f"SELECT {fields} FROM episodes ORDER BY started_at DESC, id")]
        started_at = "MIN(created_at)" if "created_at" in self.event_columns else "NULL"
        return [dict(row) for row in connection.execute(
            f"SELECT episode_id AS id, {started_at} AS started_at FROM events "
            "GROUP BY episode_id ORDER BY started_at DESC, id")]

    def _events(self, connection, condition, arguments):
        fields = _projection(self.event_columns, EVENT_FIELDS)
        order = ("seq" if "seq" in self.event_columns else
                 "created_at, id" if "created_at" in self.event_columns else "id")
        return [_event(row) for row in connection.execute(
            f"SELECT {fields} FROM events WHERE {condition} ORDER BY {order}", arguments)]

    def turns(self, episode_id):
        if not self.experience_available:
            return []

        def read(connection):
            fields = _projection(self.event_columns, ("id", "turn_id", "created_at"))
            order = "seq" if "seq" in self.event_columns else "created_at, id"
            return [dict(row) for row in connection.execute(
                f"SELECT {fields}, SUBSTR(content, 1, 160) AS content FROM events "
                "WHERE episode_id = ? AND turn_id IS NOT NULL AND event_type = 'user_message' "
                f"ORDER BY {order}", (episode_id,))]

        return self.experience_db.read(read, [])

    def turn(self, episode_id, turn_id):
        if not self.experience_available:
            return [], []
        events = self.experience_db.read(lambda db: self._events(
            db, "episode_id = ? AND turn_id = ?", (episode_id, turn_id)), [])
        replies = [(event, _select_trace(events, event["id"])) for event in events
                   if event["event_type"] == "assistant_message"
                   and event["event_class"] in (None, "observed")]
        return events, replies

    def events_by_id(self, event_ids, *, content=True):
        ids = _ids(list(event_ids))
        if "id" not in self.event_columns or not ids:
            return {}

        def read(connection):
            found = {}
            for start in range(0, len(ids), 500):
                group = ids[start:start + 500]
                condition = f"id IN ({', '.join('?' for _ in group)})"
                if content and self.experience_available:
                    found.update((event["id"], event) for event in self._events(
                        connection, condition, group))
                else:
                    found.update((row["id"], None) for row in connection.execute(
                        f"SELECT id FROM events WHERE {condition}", group))
            return found

        return self.experience_db.read(read, {})

    def current_status(self, memory_id):
        if self.memories is None:
            return "unavailable"
        record = self.memories.get(memory_id)
        if record is None:
            return "missing"
        return _memory_status(record["active"], record["valid_from"], record["valid_until"],
                              bool(self.successors.get(memory_id)), self.now)

    def approval_events(self, memory_id):
        """Return recorded approval links, resolving only matching observed user commands."""
        approvals = self.approvals.get(memory_id, [])
        events = self.events_by_id(item["decision_event_id"] for item in approvals)
        return [(approval, self._checked_decision(approval, events)) for approval in approvals]

    def decision_event(self, proposal):
        return self._checked_decision(proposal, self.events_by_id([proposal["decision_event_id"]]))

    @staticmethod
    def _checked_decision(proposal, events):
        action = {"approved": "approve", "rejected": "reject"}.get(proposal["status"])
        event = events.get(proposal["decision_event_id"])
        if (action and event and event["event_class"] == "observed"
                and event["event_type"] == "user_command" and event["actor"] == "arda"):
            words = (event["content"] or "").split()
            if (len(words) == 3 and [word.casefold() for word in words[:2]] == ["/memory", action]
                    and words[2] == proposal["id"]):
                return event
        return None

    def health(self):
        records = list((self.memories or {}).values())
        found = self.events_by_id((event_id for record in records for event_id in record["event_ids"]),
                                  content=False)
        provenance = None
        if (self.memories is not None and "evidence_event_ids_json" in self.memory_columns
                and "id" in self.event_columns and not self.experience_db.issue):
            provenance = {
                "records_with_sources": sum(bool(record["event_ids"]) for record in records),
                "fully_resolved_records": sum(bool(record["event_ids"]) and
                                              all(event_id in found for event_id in record["event_ids"])
                                              for record in records),
                "total_records": len(records),
                "resolved_links": sum(event_id in found for record in records
                                      for event_id in record["event_ids"]),
                "total_links": sum(len(record["event_ids"]) for record in records),
            }
        return {
            "total": len(records) if self.memories is not None else None,
            "status": Counter(self.current_status(record["id"]) for record in records),
            "owners": Counter(record["subject"] for record in records),
            "proposals": (Counter(record["status"] for record in self.proposals)
                          if self.proposals is not None else None),
            "provenance": provenance,
        }


_EVALUATION_GROUPS = {
    "historical": "Historical records", "fresh": "Fresh examples", "independent": "Independent examples",
    "pressure": "Candidate pressure", "depth": "Retrieval depth", "depth_followup": "Retrieval depth follow-up",
    "tune": "Tuning examples", "held_out": "Held-out examples",
}
_EVALUATION_PATHS = {
    "actor_selector": "Memory Selection", "mocked_selector_contract": "Memory Selection",
    "actor_fallback": "Lexical fallback", "actor_context_fallback": "Lexical fallback",
    "lexical_tool": "Memory tool lexical search",
}
_SELECTOR_MODES = {"live": "Live local model selection", "gold_id_mock": "Expected-ID mock"}
_CANDIDATE_POLICIES = {"baseline": "Baseline policy", "diverse": "Diversity experiment"}
_OTHER_METRICS = {"coverage": "Coverage", "samples": "Sample count", "completed_measurements": "Completed measurements",
                  "failed_turns": "Failed turns", "active_records": "Active records", "cases": "Case count"}


def _number(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _rate_line(metric, *, show_count=False):
    if not isinstance(metric, dict) or not _number(metric.get("denominator")):
        return None
    denominator = metric["denominator"]
    if denominator == 0:
        return "No samples (0 queries)"
    rate = metric.get("rate")
    if not _number(rate) or not 0 <= rate <= 1 or denominator < 0:
        return None
    percent = f"{rate * 100:.1f}".rstrip("0").rstrip(".")
    if show_count and _number(metric.get("numerator")):
        return f"{percent}% ({metric['numerator']} / {denominator} queries)"
    return f"{percent}% ({denominator} queries with expected records)"


def _retrieval_summary(report):
    records = defaultdict(dict)
    groups = report.get("groups")
    if isinstance(groups, dict):
        for group, paths in groups.items():
            if isinstance(paths, dict):
                records[group].update({path: value for path, value in paths.items()
                                       if path in _EVALUATION_PATHS and isinstance(value, dict)})
    aggregates = report.get("aggregates")
    if isinstance(aggregates, dict):
        for path, groups in aggregates.items():
            if path in _EVALUATION_PATHS and isinstance(groups, dict):
                for group, value in groups.items():
                    if isinstance(value, dict):
                        records[group].setdefault(path, value)

    display = []
    for group, paths in records.items():
        label = _EVALUATION_GROUPS.get(group, group)
        for path in _EVALUATION_PATHS:
            if path not in paths:
                continue
            metrics = paths[path].get("metrics", paths[path])
            if not isinstance(metrics, dict):
                continue
            lines = []
            for title, key, alternate, count in (
                ("Candidate coverage", "candidate_gold_coverage", None, False),
                ("Recall@5", "recall_at_5", "macro_recall_at_5", False),
                ("False positives on no-answer queries", "no_answer_false_positive_rate", None, True),
            ):
                result = _rate_line(metrics.get(key, metrics.get(alternate)), show_count=count)
                if result is not None:
                    lines.append(f"{title} · {result}")
            if not lines:
                continue
            if path in ("actor_selector", "mocked_selector_contract"):
                mode = report.get("actor_selector_mode") if path == "actor_selector" else "gold_id_mock"
                name = _SELECTOR_MODES.get(mode) if isinstance(mode, str) else None
                lines.insert(0, f"Selection mode · {name or 'Unavailable in report'}")
            if _number(metrics.get("selector_errors")) and metrics["selector_errors"]:
                lines.append(f"Selection errors · {metrics['selector_errors']}")
            display.append((f"{label} · {_EVALUATION_PATHS[path]}", "\n".join(lines)))
    if display:
        display.insert(0, ("Evaluation scope", "Memory retrieval"))
        policy = report.get("candidate_policy")
        if isinstance(policy, str) and policy in _CANDIDATE_POLICIES:
            display.insert(1, ("Candidate policy", _CANDIDATE_POLICIES[policy]))
    return display


def load_evaluation(path: Path):
    """Read aggregate evaluation metrics and describe how the report was dated."""
    path = Path(path)
    with path.open(encoding="utf-8-sig") as source:
        report = json.load(source)
    if not isinstance(report, dict):
        raise ValueError("Report must be a JSON object.")

    def other_summary(node, names, max_depth):
        if not isinstance(node, dict):
            return
        metrics = node.get("metrics", node)
        if isinstance(metrics, dict):
            lines = [f"{title} · {metrics[key]}" for key, title in _OTHER_METRICS.items()
                     if _number(metrics.get(key))]
            if lines:
                yield " · ".join(names), "\n".join(lines)
        if max_depth and node is metrics:
            for name, value in node.items():
                if name not in {"results", "rows", "records", "errors"}:
                    yield from other_summary(value, (*names, name), max_depth - 1)

    groups = _retrieval_summary(report)
    if not groups:
        for key, label in (("groups", "Groups"), ("aggregates", "Aggregates"),
                           ("metrics", "Metrics"), ("summary", "Summary")):
            groups.extend(other_summary(report.get(key), (label,), 2))

    date = next((parsed for key in ("generated_at", "completed_at", "finished_at", "run_date",
                                   "created_at", "started_at", "date", "timestamp")
                 if (parsed := _date(report.get(key)))), None)
    date_kind = "Report date"
    if date is None:
        date = datetime.fromtimestamp(path.stat().st_mtime, tz=timezone.utc)
        date_kind = "File modification date"
    return date_kind, date, groups
