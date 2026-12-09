"""Read models for the local web workspace."""

from collections import Counter
from datetime import datetime, timezone
from hashlib import sha256
import json
import math
from pathlib import Path
from threading import Lock
from typing import Any

from pydantic import BaseModel, Field
from memory import _normalize, proposal_stale_reason, proposal_target_stale_reason

from memory_panel_data import (
    EVENT_FIELDS, EXPERIENCE_VIEW_COLUMNS, PanelData, ReadOnlyDatabase, _columns, _decode, _event, _ids, _memory_status, _projection,
    historical_search_matches,
)


class Event(BaseModel):
    id: str
    episode_id: str
    turn_id: str | None = None
    event_class: str | None = None
    event_type: str
    actor: str | None = None
    content: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)
    created_at: str | None = None
    seq: int | None = None


class Session(BaseModel):
    id: str
    started_at: str | None = None
    preview: str | None = None
    metadata: dict[str, Any] = Field(default_factory=dict)


class Turn(BaseModel):
    id: str
    turn_id: str
    created_at: str | None = None
    content: str | None = None


class Memory(BaseModel):
    id: str
    content: str
    category: str | None = None
    subject: str | None = None
    source: str | None = None
    active: bool | None = None
    status: str
    valid_from: str | None = None
    valid_until: str | None = None
    supersedes_memory_id: str | None = None
    created_at: str | None = None
    updated_at: str | None = None
    event_ids: list[str]


class Proposal(BaseModel):
    id: str
    status: str
    content: str | None = None
    category: str | None = None
    subject: str = "user"
    importance: int | None = None
    created_at: str | None = None
    decided_at: str | None = None
    decision_event_id: str | None = None
    resulting_memory_id: str | None = None
    source_episode_id: str | None = None
    supersedes_memory_id: str | None = None
    target_content: str | None = None
    target_updated_at: str | None = None
    approved_content: str | None = None
    event_ids: list[str]


class Goal(BaseModel):
    id: str
    objective: str
    status: str
    progress: str | None = None
    next_action: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class GoalAction(BaseModel):
    id: str
    goal_id: str
    tool_name: str
    status: str
    call_event_id: str | None = None
    result_event_id: str | None = None
    result: str | None = None
    resolution: str | None = None
    created_at: str | None = None
    updated_at: str | None = None


class Page[T](BaseModel):
    items: list[T]
    total: int
    available: bool


class Metric(BaseModel):
    label: str
    value: int | float | str
    denominator: int | None = None
    numerator: int | float | None = None


class EvaluationGroup(BaseModel):
    label: str
    metrics: list[Metric]


class EvaluationSummary(BaseModel):
    id: str
    title: str
    mode: str
    date: str | None = None
    model: str | None = None
    complete: bool | None = None
    groups: list[EvaluationGroup]


def page(items, limit, offset):
    return {
        "items": [] if items is None else items[offset:offset + limit],
        "total": len(items) if items is not None else 0,
        "available": items is not None,
    }


def _session_page(path, *, query="", episode_id=None, limit=100, offset=0):
    def read(db):
        db.execute("BEGIN")
        events = _columns(db, "events")
        if not EXPERIENCE_VIEW_COLUMNS <= events:
            return page(None, limit, offset)
        episodes = _columns(db, "episodes")
        if "id" in episodes:
            fields = _projection(episodes, ("id", "started_at", "metadata_json"))
            source = f"SELECT {fields} FROM episodes"
        else:
            started = "MIN(created_at)" if "created_at" in events else "NULL"
            source = (f"SELECT episode_id AS id, {started} AS started_at, NULL AS metadata_json "
                      "FROM events GROUP BY episode_id")
        order = "seq" if "seq" in events else "id"
        # Prefer the episode/sequence index over scanning all events of one type for each preview.
        match = "e.episode_id = s.id AND +e.event_type = 'user_message'"
        matches = ""
        matches_join = ""
        selected_fields = "s.*"
        where = ""
        if query:
            db.create_function("casefold", 1, lambda value: (value or "").casefold())
            matches = f"""
                WITH matches AS (
                    SELECT episode_id, MIN({order}) AS first_match FROM events
                    WHERE event_type IN ('user_message', 'assistant_message')
                      AND INSTR(casefold(content), :query) > 0
                    GROUP BY episode_id
                )
                """
            matches_join = "LEFT JOIN matches m ON m.episode_id = s.id"
            selected_fields += ", m.first_match"
            match = f"e.episode_id = s.id AND e.{order} = s.first_match"
            where = "WHERE m.episode_id IS NOT NULL OR INSTR(casefold(s.id), :query) > 0"
        if episode_id is not None:
            where = "WHERE s.id = :episode_id"
        params = {"query": query.casefold(), "episode_id": episode_id, "limit": limit, "offset": offset}
        rows = db.execute(f"""
            {matches}
            SELECT s.id, s.started_at, s.metadata_json,
                   (SELECT SUBSTR(e.content, 1, 160)
                    FROM events e WHERE {match} ORDER BY e.{order} LIMIT 1) AS preview
            FROM (
                SELECT {selected_fields}
                FROM ({source}) s {matches_join} {where}
                ORDER BY s.started_at DESC, s.id LIMIT :limit OFFSET :offset
            ) s
            ORDER BY s.started_at DESC, s.id
            """, params)
        items = []
        for row in rows:
            item = dict(row)
            metadata = _decode(item.pop("metadata_json"))
            item["metadata"] = metadata if isinstance(metadata, dict) else {}
            items.append(item)
        total = len(items) if episode_id is not None else db.execute(
            f"{matches} SELECT COUNT(*) FROM ({source}) s {matches_join} {where}", params).fetchone()[0]
        return {"items": items, "total": total, "available": True}

    return ReadOnlyDatabase(path).read(read, page(None, limit, offset))


def session_page(path, query, limit, offset):
    return _session_page(path, query=query, limit=limit, offset=offset)


def session_row(path, episode_id):
    items = _session_page(path, episode_id=episode_id, limit=1)["items"]
    return items[0] if items else None


def memory_page(path, query, category, subject, status, limit, offset):
    def read(db):
        db.execute("BEGIN")
        columns = _columns(db, "memories")
        if not {"id", "content"} <= columns:
            return page(None, limit, offset)

        stored_fields = tuple(key for key in Memory.model_fields if key not in {"status", "event_ids"})
        fields = _projection(columns, (*stored_fields, "evidence_event_ids_json"))
        now = datetime.now(timezone.utc)
        db.create_function("aperture_memory_status", 4,
                           lambda active, start, end, successor: _memory_status(active, start, end, successor, now),
                           deterministic=True)
        db.create_function("casefold", 1, lambda value: str(value or "").casefold(), deterministic=True)
        successor = (
            """CASE WHEN record.active = 0 AND record.id != '' THEN EXISTS(
                SELECT 1 FROM memories WHERE supersedes_memory_id = record.id
            ) ELSE 0 END"""
            if {"active", "supersedes_memory_id"} <= columns else "0"
        )
        base = f"WITH records AS (SELECT {fields} FROM memories)"
        status_sql = f"aperture_memory_status(record.active, record.valid_from, record.valid_until, {successor})"
        conditions = []
        parameters = []
        if query:
            conditions.append("(INSTR(casefold(record.id), ?) > 0 OR INSTR(casefold(record.content), ?) > 0)")
            parameters.extend((query.casefold(), query.casefold()))
        if category:
            conditions.append("record.category = ?")
            parameters.append(category)
        if subject:
            conditions.append("record.subject = ?")
            parameters.append(subject)
        if status == "inactive":
            conditions.append(f"{status_sql} NOT IN ('active', 'unknown')")
        elif status:
            conditions.append(f"{status_sql} = ?")
            parameters.append(status)
        matches = "FROM records AS record"
        if conditions:
            matches += " WHERE " + " AND ".join(conditions)
        total = db.execute(f"{base} SELECT COUNT(*) {matches}", parameters).fetchone()[0]
        items = []
        for row in db.execute(f"{base} SELECT record.*, {status_sql} AS status {matches} "
                              "ORDER BY record.updated_at DESC, record.id LIMIT ? OFFSET ?",
                              (*parameters, limit, offset)):
            item = dict(row)
            item["event_ids"] = _ids(_decode(item.pop("evidence_event_ids_json")))
            items.append(item)
        return {"items": items, "total": total, "available": True}

    return ReadOnlyDatabase(path).read(read, page(None, limit, offset))


def proposal_page(path, status, limit, offset):
    def read(db):
        db.execute("BEGIN")
        columns = _columns(db, "pending_user_memories")
        if not {"id", "status"} <= columns or not {"id", "content"} <= _columns(db, "memories"):
            return page(None, limit, offset)
        stored_fields = tuple(key for key in Proposal.model_fields if key not in {"subject", "event_ids"})
        fields = _projection(columns, (*stored_fields, "evidence_event_ids_json"))
        filtered = "FROM pending_user_memories WHERE status = ?" if status else "FROM pending_user_memories"
        parameters = (status,) if status else ()
        total = db.execute(f"SELECT COUNT(*) {filtered}", parameters).fetchone()[0]
        items = []
        for row in db.execute(f"SELECT {fields} {filtered} "
                              "ORDER BY (status = 'pending') DESC, created_at DESC, id LIMIT ? OFFSET ?",
                              (*parameters, limit, offset)):
            item = dict(row)
            item["event_ids"] = _ids(_decode(item.pop("evidence_event_ids_json")))
            items.append(item)
        return {"items": items, "total": total, "available": True}

    return ReadOnlyDatabase(path).read(read, page(None, limit, offset))


def _display(value):
    return str(value).replace("_", " ").capitalize()


class WorkspaceData(PanelData):
    def memory(self, memory_id):
        record = (self.memories or {}).get(memory_id)
        if record is not None:
            return dict(record, status=self.current_status(memory_id))
        return None

    def memory_rows(self, query="", category="", subject="", status=""):
        if self.memories is None:
            return None
        rows = []
        for memory_id, record in self.memories.items():
            if query and not any(query.casefold() in str(record[key] or "").casefold()
                                 for key in ("id", "content")):
                continue
            current = self.current_status(memory_id)
            if category and record["category"] != category:
                continue
            if subject and record["subject"] != subject:
                continue
            if status == "inactive" and current in {"active", "unknown"}:
                continue
            if status not in {"", "inactive"} and current != status:
                continue
            rows.append(dict(record, status=current))
        return rows

    def versions(self, memory_id):
        seen = set()
        related = [memory_id]
        versions = []
        while related:
            current = related.pop()
            if current in seen:
                continue
            seen.add(current)
            record = self.memory(current)
            if record is None:
                continue
            versions.append(record)
            if record["supersedes_memory_id"]:
                related.append(record["supersedes_memory_id"])
            related.extend(self.successors.get(current, ()))
        return sorted(versions, key=lambda row: (row["valid_from"] or row["created_at"] or "", row["id"]))

    def proposal_rows(self, status=""):
        if self.proposals is None:
            return None

        def read(db):
            columns = _columns(db, "pending_user_memories")
            fields = _projection(columns, ("category", "importance", "target_content", "target_updated_at",
                                           "approved_content"))
            return {row["id"]: {key: row[key] for key in row.keys() if key != "id"}
                    for row in db.execute(f"SELECT id, {fields} FROM pending_user_memories")}

        details = self.memory_db.read(read, {})
        return [dict(row, **details.get(row["id"], {}))
                for row in self.proposals if not status or row["status"] == status]

    def proposal_review_state(self, proposal):
        if proposal["status"] != "pending" or proposal["content"] is None:
            return {"stale_reason": None, "can_edit": False}

        def read(db):
            required = {"id", "subject", "active", "normalized_content"}
            if not required <= _columns(db, "memories"):
                return None
            current = db.execute(
                "SELECT id FROM memories WHERE subject = 'user' AND active = 1 AND normalized_content = ?",
                (_normalize(proposal["content"]),),
            ).fetchone()
            return current["id"] if current else None

        target_id = proposal.get("supersedes_memory_id")
        target = (self.memories or {}).get(target_id)
        return {"stale_reason": proposal_stale_reason(proposal, target, self.memory_db.read(read, None)),
                "can_edit": proposal_target_stale_reason(proposal, target) is None}

    def episode_events(self, episode_id, limit, offset, event_class=""):
        if not self.experience_available or (event_class and "event_class" not in self.event_columns):
            return [], 0

        where = "episode_id = ?"
        parameters = (episode_id,)
        if event_class:
            where += " AND event_class = ?"
            parameters += (event_class,)

        def read(db):
            count = db.execute(f"SELECT COUNT(*) FROM events WHERE {where}", parameters).fetchone()[0]
            fields = _projection(self.event_columns, EVENT_FIELDS)
            order = "seq" if "seq" in self.event_columns else "created_at, id"
            events = db.execute(f"SELECT {fields} FROM events WHERE {where} "
                                f"ORDER BY {order} LIMIT ? OFFSET ?", (*parameters, limit, offset))
            return [_event(event) for event in events], count

        return self.experience_db.read(read, ([], 0))

    def turn_detail(self, session_id, turn_id):
        events, replies = self.turn(session_id, turn_id)
        source_ids = []
        memory_ids = set()
        excerpts = []
        for reply, trace in replies:
            if trace is None:
                continue
            source_ids.extend(trace["historical_event_ids"])
            for key in ("context_memory", "tool_memory"):
                for ref in trace[key]:
                    memory_ids.add(ref["memory_id"])
                    source_ids.extend(_ids(ref.get("evidence_event_ids")))
            for source_id, matches in historical_search_matches(events, reply["id"], trace).items():
                excerpts.extend({"event_id": source_id, "tool_result_event_id": tool_id,
                                 "reply_id": reply["id"], **match} for tool_id, match in matches)
        indexed_memories = {
            memory_id: {
                "category": record["category"],
                "related_ids": [item["id"] for item in self.versions(memory_id) if item["id"] != memory_id],
            }
            for memory_id in sorted(memory_ids)
            if (record := self.memory(memory_id)) is not None
        }
        return {"events": events, "replies": [{"event": event, "trace": trace} for event, trace in replies],
                "sources": list(self.events_by_id(source_ids).values()), "historical_excerpts": excerpts,
                "indexed_memories": indexed_memories}

    def recent_events(self, limit=12):
        if not self.experience_available:
            return []
        if "seq" not in self.event_columns:
            episodes = self.sessions[:limit]
            if not episodes:
                return []
            placeholders = ", ".join("?" for _ in episodes)
            events = self.experience_db.read(lambda db: self._events(
                db, f"episode_id IN ({placeholders})", [session["id"] for session in episodes]), [])
            return events[-limit:][::-1]
        # Restrict the result before decoding technical payloads.
        def read(db):
            rows = db.execute("SELECT id FROM events ORDER BY seq DESC LIMIT ?", (limit,))
            return [row["id"] for row in rows]

        return list(reversed(list(self.events_by_id(self.experience_db.read(read, [])).values())))

    def graph(self, query, limit, offset):
        records = self.memory_rows(query=query)
        if records is None or not {"supersedes_memory_id", "evidence_event_ids_json"} & self.memory_columns:
            return {"available": False, "nodes": [], "edges": []}
        edges = []
        nodes = {}
        records = records[offset:offset + limit]
        sources = self.events_by_id(event_id for row in records for event_id in row["event_ids"])

        def node(item, kind):
            nodes[item["id"]] = {"id": item["id"], "type": kind,
                                 "label": (item["content"] or item["id"])[:90]}

        for record in records:
            node(record, "memory")
            for event_id in record["event_ids"]:
                if event_id in sources:
                    node(sources[event_id], "event")
                    edges.append({"source": record["id"], "target": event_id, "type": "provenance"})
            previous = self.memory(record["supersedes_memory_id"])
            if previous:
                node(previous, "memory")
                edges.append({"source": record["id"], "target": previous["id"], "type": "supersedes"})
        return {"available": True, "nodes": list(nodes.values()), "edges": edges}


def goal_page(path: Path, limit, offset):
    def read(db):
        columns = _columns(db, "goals")
        if not {"id", "objective", "status"} <= columns:
            return page(None, limit, offset)
        fields = _projection(columns, tuple(Goal.model_fields))
        total = db.execute("SELECT COUNT(*) FROM goals").fetchone()[0]
        items = [dict(row) for row in db.execute(
            f"SELECT {fields} FROM goals ORDER BY updated_at DESC, id LIMIT ? OFFSET ?", (limit, offset))]
        return {"items": items, "total": total, "available": True}

    return ReadOnlyDatabase(path).read(read, page(None, limit, offset))


def goal_row(path: Path, goal_id: str):
    def read(db):
        columns = _columns(db, "goals")
        if not {"id", "objective", "status"} <= columns:
            return None
        fields = _projection(columns, tuple(Goal.model_fields))
        row = db.execute(f"SELECT {fields} FROM goals WHERE id=?", (goal_id,)).fetchone()
        return dict(row) if row is not None else None

    return ReadOnlyDatabase(path).read(read, None)


def goal_actions(path: Path, goal_id: str):
    def read(db):
        columns = _columns(db, "actions")
        if not {"id", "goal_id", "tool_name", "status"} <= columns:
            return []
        fields = _projection(columns, tuple(GoalAction.model_fields))
        return [dict(row) for row in db.execute(
            f"SELECT {fields} FROM actions WHERE goal_id = ? ORDER BY created_at, id", (goal_id,))]

    return ReadOnlyDatabase(path).read(read, [])


def event_episodes(path: Path, event_ids):
    ids = sorted(set(event_ids))
    if not ids:
        return {}

    def read(db):
        if not {"id", "episode_id"} <= _columns(db, "events") or "id" not in _columns(db, "episodes"):
            return {}
        links = {}
        for offset in range(0, len(ids), 500):
            group = ids[offset:offset + 500]
            placeholders = ",".join("?" for _ in group)
            links.update(db.execute(f"""
                SELECT events.id, events.episode_id
                FROM events JOIN episodes ON episodes.id = events.episode_id
                WHERE events.id IN ({placeholders})
            """, group))
        return links

    return ReadOnlyDatabase(path).read(read, {})


def overview(data, evaluation_count):
    records = data.memory_rows() or []
    health = data.health()
    health["owners"] = {owner or "Unknown": count for owner, count in health["owners"].items()}
    return {
        "health": health,
        "episode_count": None if data.sessions is None else len(data.sessions),
        "categories": Counter(row["category"] or "Uncategorized" for row in records),
        "recent_events": data.recent_events(),
        "recent_memories": records[:8],
        "evaluation_count": evaluation_count,
    }


REPORT_LIMIT = 5 * 1024 * 1024
_REPORT_SECTIONS = ("groups", "aggregates", "metrics", "summary", "policies")
_REPORT_GROUP_FIELDS = ("live_model", "full_response_latency", "unsupported_history_claims")
_REPORT_COUNTS = ("planned_turns", "live_calls", "model_calls", "replayed_responses",
                  "tests_run", "passed", "skipped", "duration_seconds", "exit_code")
_PERCENT_LABELS = {
    "candidate_gold_coverage": "Candidate coverage",
    "macro_recall_at_5": "Recall@5",
    "recall_at_5": "Recall@5",
    "mean_reciprocal_rank": "Mean reciprocal rank",
    "mrr_at_5": "Mean reciprocal rank@5",
    "no_answer_false_positive_rate": "No-answer false positive rate",
    "p50": "Median",
    "p95": "95th percentile",
}


def _finite(value):
    return type(value) is int or (type(value) is float and math.isfinite(value))


def _report_groups(report):
    grouped = []

    def collect(node, names, depth):
        if not isinstance(node, dict) or depth > 7:
            return
        metrics = []
        for key, value in node.items():
            label = _PERCENT_LABELS.get(key, _display(key))
            if _finite(value):
                metrics.append(Metric(label=label, value=value))
            elif isinstance(value, dict) and "rate" in value and type(value.get("denominator")) is int:
                denominator = value.get("denominator")
                numerator = value.get("numerator")
                rate = value["rate"]
                metrics.append(Metric(label=label, value=rate if _finite(rate) else "Unavailable",
                                      denominator=denominator,
                                      numerator=numerator if _finite(numerator) else None))
            elif key in {"status", "reason"} and isinstance(value, str):
                metrics.append(Metric(label=label, value=value))
            elif isinstance(value, dict) and key not in {"errors", "results", "rows", "records"}:
                collect(value, (*names, label), depth + 1)
        if metrics and len(grouped) < 250:
            grouped.append(EvaluationGroup(label=" · ".join(names), metrics=metrics[:60]))

    collect({key: report[key] for key in _REPORT_COUNTS if key in report}, ("Run summary",), 0)
    for section in (*_REPORT_SECTIONS, *_REPORT_GROUP_FIELDS):
        collect(report.get(section), (_display(section),), 0)
    if grouped:
        configuration = [
            Metric(label=_display(key), value=report[key])
            for key in ("candidate_policy", "selected_split", "decision_condition", "inference_source",
                        "semantic_status", "budget")
            if isinstance(report.get(key), str)
        ]
        model = report.get("model")
        if isinstance(model, dict):
            configuration.extend(Metric(label=_display(key), value=model[key])
                                 for key in ("timeout_seconds", "retries", "turn_call_limit")
                                 if _finite(model.get(key)))
        if configuration:
            grouped.append(EvaluationGroup(label="Configuration", metrics=configuration))
    if isinstance(report.get("errors"), list) and report["errors"]:
        grouped.append(EvaluationGroup(label="Failures", metrics=[
            Metric(label="Recorded errors", value=len(report["errors"])),
        ]))
    return grouped


def _report_mode(report):
    if report.get("inference_source") == "archived_model_responses":
        return "Replay"
    if report.get("actor_selector_mode") == "gold_id_mock" or report.get("inference_source") == "injected":
        return "Mocked"
    if report.get("live") is True or report.get("actor_selector_mode") == "live":
        return "Live model"
    if report.get("live") is False and "runtime_roles" in report:
        return "Mocked"
    if report.get("live") is False or report.get("synthetic_only") is True:
        return "Offline"
    return "Unknown"


def summarize_report(report_id, title, report):
    if not isinstance(report, dict):
        raise ValueError("Select a JSON evaluation report object.")
    groups = _report_groups(report)
    if not groups:
        raise ValueError("This file has no supported evaluation measurements.")
    model = report.get("model")
    if isinstance(model, dict):
        model = model.get("name")
    date = next((report[key] for key in (
        "generated_at", "completed_at", "finished_at", "created_at", "started_at", "date"
    ) if isinstance(report.get(key), str)), None)
    complete = report.get("complete")
    if complete is None and type(report.get("exit_code")) is int:
        complete = report["exit_code"] == 0
    return EvaluationSummary(id=report_id, title=title, mode=_report_mode(report), date=date,
                             model=model if isinstance(model, str) else None,
                             complete=complete if type(complete) is bool else None, groups=groups)


class Evaluations:
    """Display only supported aggregates. Imported reports live in process memory."""

    def __init__(self, directory):
        self.directory = Path(directory)
        self.imported = {}
        self.lock = Lock()

    def rows(self):
        reports = {}
        for path in sorted(self.directory.glob("*/*.json")):
            try:
                if path.stat().st_size > REPORT_LIMIT:
                    continue
                report = json.loads(path.read_text(encoding="utf-8-sig"))
                report_id = f"{path.parent.name}-{path.stem}"
                reports[report_id] = summarize_report(report_id, _display(path.stem.replace("-", " ")), report)
            except (OSError, ValueError, RecursionError):
                continue
        with self.lock:
            reports.update(self.imported)
        return reports

    def add(self, payload):
        try:
            report = json.loads(payload.decode("utf-8-sig"))
            report_id = f"imported-{sha256(payload).hexdigest()[:16]}"
            title = report.get("title") if isinstance(report, dict) else None
            result = summarize_report(report_id, title[:150] if isinstance(title, str) else "Imported report", report)
        except (UnicodeError, json.JSONDecodeError, RecursionError):
            raise ValueError("Select a valid JSON evaluation report.") from None
        with self.lock:
            if report_id not in self.imported and len(self.imported) == 25:
                self.imported.pop(next(iter(self.imported)))
            self.imported[report_id] = result
        return result
