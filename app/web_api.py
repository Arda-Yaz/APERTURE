"""Loopback HTTP and server-sent event interface for APERTURE."""

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
import re
import secrets
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

from anyio import CancelScope
from fastapi import FastAPI, HTTPException, Query, Request
from fastapi.concurrency import run_in_threadpool
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
import httpx
from pydantic import BaseModel, ConfigDict, Field, StringConstraints, model_validator

import config
from experience import search_observed_experience
from goals import DB_PATH as GOALS_DB, MUTATING_TOOLS
from memory_panel_data import EXPERIENCE_DB, MEMORY_DB
from permissions import MODE
from web_runtime import TERMINAL_EVENTS
from web_data import (
    REPORT_LIMIT, EvaluationSummary, Evaluations, Event, Goal, GoalAction,
    Memory, Page, Proposal, Session, Turn, WorkspaceData, event_episodes, goal_actions, goal_page, goal_row,
    memory_page, overview, page, proposal_page, session_page, session_row,
)


ROOT = Path(__file__).resolve().parent.parent
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}
Identifier = Annotated[str, StringConstraints(min_length=1, max_length=128, pattern=r"^[A-Za-z0-9._:-]+$")]
Search = Annotated[str, Query(max_length=200)]
Limit = Annotated[int, Query(ge=1, le=200)]
Offset = Annotated[int, Query(ge=0)]


class Input(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class RecordedSource(Input):
    episode_id: Identifier
    turn_id: Identifier


class RunRequest(Input):
    session_id: Identifier | None = None
    message: Annotated[str, StringConstraints(max_length=16000)] = ""
    mode: Literal["chat", "draft"] = "chat"
    goal_id: Identifier | None = None
    goal_action: Literal["resume", "run"] | None = None
    cycles: Annotated[int, Field(ge=1, le=3)] | None = None
    source: RecordedSource | None = None

    @model_validator(mode="after")
    def validate_action(self):
        if self.source is not None and (self.session_id is not None or self.goal_id is not None):
            raise ValueError("Choose a new conversation for the recorded turn.")
        if self.mode == "draft" and self.goal_id is not None:
            raise ValueError("Draft mode cannot execute a goal.")
        if (self.goal_id is None) != (self.goal_action is None):
            raise ValueError("A goal action requires an exact goal ID.")
        if (self.cycles is not None) != (self.goal_action == "run"):
            raise ValueError("Supply cycles only for a bounded goal run.")
        if not self.message.strip() and self.goal_action is None:
            raise ValueError("Enter a message.")
        return self


class RunStarted(BaseModel):
    session_id: Identifier
    run_id: Identifier


class LiveConversation(BaseModel):
    session_id: Identifier | None


class PermissionDecision(Input):
    allow: bool


class ProposalDecision(Input):
    action: Literal["approve", "reject"]
    edited_content: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=2000)] | None = None

    @model_validator(mode="after")
    def validate_edit(self):
        if self.edited_content is not None and self.action != "approve":
            raise ValueError("Edited wording requires approval.")
        return self


class GoalCreate(Input):
    objective: Annotated[str, StringConstraints(strip_whitespace=True, min_length=1, max_length=8000)]


class GoalTransition(Input):
    action: Literal["pause", "complete", "cancel"]


class GoalResolution(Input):
    resolution: Literal["succeeded", "retry"]


class Acknowledgement(BaseModel):
    ok: Literal[True] = True


class Bootstrap(BaseModel):
    token: str


class SessionDetail(BaseModel):
    session: Session
    turns: list[Turn]


class Reply(BaseModel):
    event: Event
    trace: dict[str, Any] | None


class IndexedMemory(BaseModel):
    category: str | None
    related_ids: list[str]


class TurnDetail(BaseModel):
    events: list[Event]
    replies: list[Reply]
    can_continue: bool
    sources: list[Event]
    historical_excerpts: list[dict[str, Any]]
    indexed_memories: dict[str, IndexedMemory]


class EpisodeDetail(BaseModel):
    episode: Session
    events: list[Event]
    total: int


class ExperienceMatch(BaseModel):
    event_id: str
    episode_id: str
    turn_id: str | None
    created_at: str
    event_type: Literal["user_message", "assistant_message", "tool_call", "tool_result"]
    speaker: Literal["user", "aperture", "tool"]
    snippet: str
    snippet_truncated: bool
    tool_name: str | None = None
    tool_status: str | None = None


class ExperienceSearch(BaseModel):
    status: Literal["ok", "no_results", "unavailable"]
    matches: list[ExperienceMatch]
    message: str


class MemoryDetail(BaseModel):
    memory: Memory
    versions: list[Memory]
    sources: list[Event]
    approvals: list[tuple[Proposal, Event | None]]


class ProposalDetail(BaseModel):
    proposal: Proposal
    target: Memory | None
    result: Memory | None
    sources: list[Event]
    decision: Event | None
    stale_reason: str | None = None
    can_edit: bool


class GoalDetail(BaseModel):
    goal: Goal
    actions: list[GoalAction]
    evidence_episodes: dict[str, str]
    resolvable_action_ids: list[str]


class GraphNode(BaseModel):
    id: str
    type: Literal["memory", "event"]
    label: str


class GraphEdge(BaseModel):
    source: str
    target: str
    type: Literal["provenance", "supersedes"]


class Graph(BaseModel):
    available: bool
    nodes: list[GraphNode]
    edges: list[GraphEdge]


class Provenance(BaseModel):
    records_with_sources: int
    fully_resolved_records: int
    total_records: int
    resolved_links: int
    total_links: int


class Health(BaseModel):
    total: int | None
    status: dict[str, int]
    owners: dict[str, int]
    proposals: dict[str, int] | None
    provenance: Provenance | None


class Overview(BaseModel):
    health: Health
    episode_count: int | None
    categories: dict[str, int]
    recent_events: list[Event]
    recent_memories: list[Memory]
    evaluation_count: int


class ModelSettings(BaseModel):
    endpoint: str
    model: str
    timeout_seconds: float
    retries: int
    num_predict: int


class InferenceStatus(BaseModel):
    status: str
    model: str | None


class Settings(BaseModel):
    inference: InferenceStatus
    models: dict[str, ModelSettings]
    permission_profile: str
    require_memory_approval: bool
    experimental: dict[str, bool]


class StreamEvent(BaseModel):
    id: int
    type: str
    data: dict[str, Any]


def _connection_status():
    try:
        model = config.resolve_inference_settings()
    except config.ConfigurationError:
        return {"status": "configuration_error", "model": None}
    if urlsplit(model.host).hostname not in LOCAL_HOSTS:
        return {"status": "not_checked", "model": model.model}
    origin = model.sanitized()["endpoint"]
    try:
        with httpx.Client(timeout=1.2, trust_env=False, follow_redirects=False) as client:
            response = client.get(f"{origin}/api/version")
            response.raise_for_status()
            version = response.json().get("version")
    except (httpx.HTTPError, ValueError, AttributeError):
        version = None
    return {"status": "available" if isinstance(version, str) and version else "unavailable",
            "model": model.model}


def _found(value, name):
    if value is None:
        raise HTTPException(404, f"{name} is unavailable.")
    return value


def _item(rows, item_id):
    return next((row for row in rows or [] if row["id"] == item_id), None)


def _runtime_call(operation, *args, **kwargs):
    try:
        return operation(*args, **kwargs)
    except KeyError:
        raise HTTPException(404, "The requested run or decision is unavailable.") from None
    except RuntimeError as exc:
        raise HTTPException(409, str(exc)) from None
    except ValueError as exc:
        raise HTTPException(400, str(exc)) from None


def _local_host(host):
    if not re.fullmatch(r"(?:localhost|127\.0\.0\.1|\[::1\])(?::\d{1,5})?", host, re.I):
        return False
    try:
        return urlsplit(f"http://{host}").port != 0
    except ValueError:
        return False


def create_app(*, memory_db=MEMORY_DB, experience_db=EXPERIENCE_DB, goals_db=GOALS_DB,
               dist=ROOT / "web" / "dist", runtime=None, probe=None,
               evaluation_dir=ROOT / "evaluations"):
    stores = ((memory_db, MEMORY_DB), (experience_db, EXPERIENCE_DB), (goals_db, GOALS_DB))
    if runtime is None and any(Path(path).resolve() != default.resolve() for path, default in stores):
        raise ValueError("Custom database paths require an explicitly configured runtime.")
    token = secrets.token_urlsafe(32)
    dist = Path(dist).resolve()
    reports = Evaluations(evaluation_dir)
    controlling_streams = set()
    probe = probe or _connection_status

    @asynccontextmanager
    async def lifespan(application):
        if runtime is None:
            from web_runtime import WebRuntime
            application.state.runtime = WebRuntime()
        else:
            application.state.runtime = runtime
        yield
        await run_in_threadpool(application.state.runtime.shutdown)

    application = FastAPI(lifespan=lifespan, docs_url=None, redoc_url=None, openapi_url=None)

    def data():
        return WorkspaceData(memory_db, experience_db)

    @application.middleware("http")
    async def local_origin(request: Request, call_next):
        host = request.headers.get("host", "")
        if not _local_host(host):
            return JSONResponse({"detail": "Use the local APERTURE address."}, status_code=403)
        origin = request.headers.get("origin")
        expected = f"{request.url.scheme}://{host}"
        remote_fetch = request.headers.get("sec-fetch-site") in {"cross-site", "same-site"}
        is_api = request.url.path == "/api" or request.url.path.startswith("/api/")
        if is_api:
            if remote_fetch or (origin is not None and origin != expected):
                return JSONResponse({"detail": "A same-origin request is required."}, status_code=403)
            if request.method not in {"GET", "HEAD", "OPTIONS"}:
                supplied = request.headers.get("x-aperture-token", "")
                if origin != expected or not secrets.compare_digest(supplied.encode("latin1"), token.encode("ascii")):
                    return JSONResponse({"detail": "Refresh the application and try again."}, status_code=403)
        response = await call_next(request)
        response.headers["X-Content-Type-Options"] = "nosniff"
        response.headers["X-Frame-Options"] = "DENY"
        response.headers["Referrer-Policy"] = "no-referrer"
        response.headers["Content-Security-Policy"] = (
            "default-src 'self'; object-src 'none'; base-uri 'none'; frame-ancestors 'none'; "
            "style-src 'self' 'unsafe-inline'; img-src 'self' data:"
        )
        if is_api:
            response.headers["Cache-Control"] = "no-store"
        return response

    @application.get("/api/bootstrap", response_model=Bootstrap)
    def bootstrap():
        return {"token": token}

    @application.get("/api/overview", response_model=Overview)
    def read_overview():
        return overview(data(), len(reports.rows()))

    @application.get("/api/settings", response_model=Settings)
    def read_settings():
        try:
            models = config.resolved_inference_settings()
        except config.ConfigurationError:
            models = {}
        return {
            "inference": probe(),
            "models": models,
            "permission_profile": MODE,
            "require_memory_approval": config.REQUIRE_REFLECTION_USER_MEMORY_APPROVAL,
            "experimental": {
                "dynamic_self": config.ENABLE_DYNAMIC_SELF,
                "relationship": config.ENABLE_RELATIONSHIP,
                "self_consolidation": config.ENABLE_SELF_CONSOLIDATION,
            },
        }

    @application.get("/api/sessions", response_model=Page[Session])
    def sessions(q: Search = "", limit: Limit = 100, offset: Offset = 0):
        return session_page(experience_db, q.strip(), limit, offset)

    @application.get("/api/sessions/{session_id}", response_model=SessionDetail)
    def session(session_id: Identifier):
        workspace = data()
        return {"session": _found(session_row(experience_db, session_id), "Session"),
                "turns": workspace.turns(session_id)}

    @application.get("/api/sessions/{session_id}/turns/{turn_id}", response_model=TurnDetail)
    def turn(session_id: Identifier, turn_id: Identifier):
        from web_runtime import recorded_continuation

        result = data().turn_detail(session_id, turn_id)
        _found(result if result["events"] else None, "Turn")
        try:
            recorded_continuation(experience_db, {"episode_id": session_id, "turn_id": turn_id},
                                  anchor_only=True)
        except (KeyError, ValueError):
            result["can_continue"] = False
        else:
            result["can_continue"] = True
        return result

    @application.get("/api/episodes", response_model=Page[Session])
    def episodes(limit: Limit = 100, offset: Offset = 0):
        return session_page(experience_db, "", limit, offset)

    @application.get("/api/episodes/{episode_id}", response_model=EpisodeDetail)
    def episode(episode_id: Identifier, limit: Limit = 100, offset: Offset = 0,
                event_class: Literal["", "observed", "derived", "system"] = ""):
        workspace = data()
        row = _found(session_row(experience_db, episode_id), "Episode")
        events, total = workspace.episode_events(episode_id, limit, offset, event_class)
        return {"episode": row, "events": events, "total": total}

    @application.get("/api/events/{event_id}", response_model=Event)
    def event(event_id: Identifier):
        return _found(data().events_by_id([event_id]).get(event_id), "Event")

    @application.get("/api/experience/search", response_model=ExperienceSearch, response_model_exclude_unset=True)
    def search_experience(q: str = "", speaker: str = "any", date_from: str = "",
                          date_to: str = "", episode_id: str = ""):
        result = search_observed_experience(q, speaker, date_from, date_to, episode_id,
                                          workspace_db=Path(experience_db))
        if result["status"] == "unsupported":
            raise HTTPException(status_code=422, detail=result["message"])
        return result

    @application.get("/api/memories", response_model=Page[Memory])
    def memories(q: Search = "", category: Search = "", subject: Search = "", status: Search = "",
                 limit: Limit = 100, offset: Offset = 0):
        return memory_page(memory_db, q.strip(), category, subject, status, limit, offset)

    @application.get("/api/memories/{memory_id}", response_model=MemoryDetail)
    def memory(memory_id: Identifier):
        workspace = data()
        row = _found(workspace.memory(memory_id), "Memory")
        return {"memory": row, "versions": workspace.versions(memory_id),
                "sources": list(workspace.events_by_id(row["event_ids"]).values()),
                "approvals": workspace.approval_events(memory_id)}

    @application.get("/api/proposals", response_model=Page[Proposal])
    def proposals(status: Literal["", "pending", "approved", "rejected"] = "",
                  limit: Limit = 100, offset: Offset = 0):
        return proposal_page(memory_db, status, limit, offset)

    @application.get("/api/proposals/{proposal_id}", response_model=ProposalDetail)
    def proposal(proposal_id: Identifier):
        workspace = data()
        row = _found(_item(workspace.proposal_rows(), proposal_id), "Proposal")
        return {"proposal": row, "target": workspace.memory(row["supersedes_memory_id"]),
                "result": workspace.memory(row["resulting_memory_id"]),
                "sources": list(workspace.events_by_id(row["event_ids"]).values()),
                "decision": workspace.decision_event(row), **workspace.proposal_review_state(row)}

    @application.post("/api/proposals/{proposal_id}/decision", response_model=Acknowledgement)
    def decide_proposal(proposal_id: Identifier, decision: ProposalDecision, request: Request):
        try:
            edit = {"edited_content": decision.edited_content} if decision.edited_content is not None else {}
            _runtime_call(request.app.state.runtime.decide_proposal, proposal_id, decision.action, **edit)
        except HTTPException as exc:
            if exc.status_code == 400:
                raise HTTPException(409, exc.detail) from None
            raise
        return Acknowledgement()

    @application.get("/api/goals", response_model=Page[Goal])
    def goals(limit: Limit = 100, offset: Offset = 0):
        return goal_page(goals_db, limit, offset)

    @application.post("/api/goals", response_model=Goal, status_code=201)
    def create_goal(body: GoalCreate, request: Request):
        return _runtime_call(request.app.state.runtime.change_goal, goals_db, "create", body.objective)

    @application.get("/api/goals/{goal_id}", response_model=GoalDetail)
    def goal(goal_id: Identifier):
        item = _found(goal_row(goals_db, goal_id), "Goal")
        actions = goal_actions(goals_db, goal_id)
        event_ids = {action[key] for action in actions for key in ("call_event_id", "result_event_id")
                     if action[key]}
        resolvable = [action["id"] for action in actions
                      if item["status"] in {"active", "paused"} and action["tool_name"] in MUTATING_TOOLS
                      and action["status"] in {"pending", "error"} and action["resolution"] is None]
        return {"goal": item, "actions": actions, "resolvable_action_ids": resolvable,
                "evidence_episodes": event_episodes(experience_db, event_ids)}

    @application.post("/api/goals/{goal_id}/transition", response_model=Goal)
    def transition_goal(goal_id: Identifier, body: GoalTransition, request: Request):
        status = {"pause": "paused", "complete": "completed", "cancel": "cancelled"}[body.action]
        return _runtime_call(request.app.state.runtime.change_goal, goals_db, "transition", goal_id, status)

    @application.post("/api/goals/{goal_id}/actions/{action_id}/resolution", response_model=Acknowledgement)
    def resolve_goal_action(goal_id: Identifier, action_id: Identifier, body: GoalResolution, request: Request):
        _runtime_call(request.app.state.runtime.change_goal, goals_db, "resolve", goal_id, action_id, body.resolution)
        return Acknowledgement()

    @application.get("/api/graph", response_model=Graph)
    def graph(q: Search = "", limit: Limit = 100, offset: Offset = 0):
        return data().graph(q.strip(), limit, offset)

    @application.get("/api/evaluations", response_model=Page[EvaluationSummary])
    def evaluations(limit: Limit = 100, offset: Offset = 0):
        return page(list(reports.rows().values()), limit, offset)

    @application.get("/api/evaluations/{report_id}", response_model=EvaluationSummary)
    def evaluation(report_id: Identifier):
        return _found(reports.rows().get(report_id), "Evaluation")

    @application.post("/api/evaluations/import", response_model=EvaluationSummary)
    async def import_evaluation(request: Request):
        body = bytearray()
        async for chunk in request.stream():
            if len(body) + len(chunk) > REPORT_LIMIT:
                raise HTTPException(413, "The JSON report must be at most 5 MiB.")
            body.extend(chunk)
        return await run_in_threadpool(_runtime_call, reports.add, body)

    @application.get("/api/live-conversations/{episode_id}", response_model=LiveConversation)
    def live_conversation(episode_id: Identifier, request: Request):
        return {"session_id": _runtime_call(request.app.state.runtime.conversation_session, episode_id)}

    @application.post("/api/runs", response_model=RunStarted, status_code=202)
    def start_run(run: RunRequest, request: Request):
        arguments = run.model_dump()
        source = arguments.pop("source")
        if source is not None:
            from web_runtime import recorded_continuation
            arguments.update(source=source, history=_runtime_call(recorded_continuation, experience_db, source))
        return _runtime_call(request.app.state.runtime.start, **arguments)

    @application.post("/api/runs/{session_id}/{run_id}/permissions/{permission_id}",
                      response_model=Acknowledgement)
    def decide_permission(session_id: Identifier, run_id: Identifier, permission_id: Identifier,
                          decision: PermissionDecision, request: Request):
        _runtime_call(request.app.state.runtime.decide_permission, session_id, run_id,
                      permission_id, decision.allow)
        return Acknowledgement()

    @application.post("/api/runs/{session_id}/{run_id}/stop", response_model=Acknowledgement)
    def stop_run(session_id: Identifier, run_id: Identifier, request: Request):
        _runtime_call(request.app.state.runtime.stop, session_id, run_id)
        return Acknowledgement()

    @application.get("/api/runs/{session_id}/{run_id}/events")
    async def stream(session_id: Identifier, run_id: Identifier, request: Request, observe: bool = False):
        runtime = request.app.state.runtime
        last_id = request.headers.get("last-event-id", "0")
        if not re.fullmatch(r"[0-9]{1,12}", last_id):
            raise HTTPException(400, "Invalid event cursor.")
        snapshot = await run_in_threadpool(_runtime_call, runtime.events, session_id, run_id, 0)
        cursor = int(last_id)

        async def updates():
            nonlocal cursor
            stream_key = (session_id, run_id)
            controlling = not observe and stream_key not in controlling_streams
            if controlling:
                controlling_streams.add(stream_key)
            rows = snapshot
            idle = 0
            finished = False
            try:
                while not await request.is_disconnected():
                    for row in rows:
                        event = StreamEvent.model_validate(row)
                        finished = event.type in TERMINAL_EVENTS
                        if event.id > cursor:
                            cursor = event.id
                            if event.type == "permission" and not (
                                controlling and await run_in_threadpool(
                                    runtime.permission_is_pending, session_id, run_id, event.data["permission_id"],
                                )
                            ):
                                continue
                            if event.type != "permission_resolved" or controlling:
                                yield f"id: {event.id}\ndata: {event.model_dump_json()}\n\n"
                        if finished:
                            return
                    await asyncio.sleep(0.2)
                    try:
                        rows = await run_in_threadpool(runtime.events, session_id, run_id, cursor)
                    except KeyError:
                        finished = True
                        event = StreamEvent(id=cursor + 1, type="failed", data={"message": "Run expired."})
                        yield f"data: {event.model_dump_json()}\n\n"
                        return
                    idle = 0 if rows else idle + 1
                    if idle == 50:
                        yield ": heartbeat\n\n"
                        idle = 0
            finally:
                if controlling:
                    try:
                        if not finished:
                            with CancelScope(shield=True):
                                await run_in_threadpool(runtime.abandon_permissions, session_id, run_id)
                    except (KeyError, RuntimeError):
                        pass
                    finally:
                        controlling_streams.discard(stream_key)

        return StreamingResponse(updates(), media_type="text/event-stream",
                                 headers={"X-Accel-Buffering": "no"})

    @application.get("/{path:path}", include_in_schema=False)
    def frontend(path: str):
        if path == "api" or path.startswith("api/"):
            raise HTTPException(404, "Unknown API endpoint.")
        candidate = (dist / path).resolve()
        if not candidate.is_relative_to(dist):
            raise HTTPException(404)
        if path and candidate.is_file():
            return FileResponse(candidate)
        if path.startswith("assets/") or Path(path).suffix:
            raise HTTPException(404)
        index = dist / "index.html"
        if not index.is_file():
            raise HTTPException(503, "Build the frontend before opening the workspace.")
        return FileResponse(index, headers={"Cache-Control": "no-cache"})

    return application


app = create_app()
