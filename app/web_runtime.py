"""Run the synchronous actor outside the HTTP process, one live turn at a time."""

from collections import deque
from dataclasses import dataclass, field
import json
import logging
from multiprocessing import get_context
from multiprocessing.connection import Connection
from threading import RLock, Thread
from time import monotonic
from uuid import uuid4

from run_cancellation import cancel_check, cancellable_inference, run_cancelled


LOGGER = logging.getLogger(__name__)
PERMISSION_TIMEOUT = 90
MAX_SESSIONS = 8
MAX_RUNS_PER_SESSION = 8
MAX_EVENTS_PER_RUN = 512
TERMINAL_EVENTS = {'completed', 'failed', 'stopped'}
MAX_CONTINUATION_TURNS = 12
MAX_CONTINUATION_BYTES = 8000


def recorded_continuation(experience_db, source, *, anchor_only=False):
    """Load bounded observed exchanges through the explicitly selected turn."""
    from memory_panel_data import ReadOnlyDatabase, _columns

    def load(db):
        if not {'seq', 'episode_id', 'turn_id', 'actor', 'content', 'metadata_json',
                'event_type', 'event_class'} <= _columns(db, 'events'):
            return []
        return db.execute("""
            SELECT u.turn_id, u.content AS user_text, a.content AS reply,
                   u.metadata_json AS user_metadata, a.metadata_json AS reply_metadata
            FROM events AS u
            JOIN events AS a ON a.seq = (
                SELECT max(reply.seq) FROM events AS reply
                WHERE reply.episode_id = u.episode_id AND reply.turn_id = u.turn_id
                  AND reply.seq > u.seq AND reply.event_class = 'observed'
                  AND reply.event_type = 'assistant_message' AND reply.actor = 'aperture'
            )
            WHERE u.episode_id = ? AND u.event_class = 'observed'
              AND u.event_type = 'user_message' AND u.actor = 'arda'
              AND u.seq <= (SELECT min(anchor.seq) FROM events AS anchor
                            WHERE anchor.episode_id = u.episode_id AND anchor.turn_id = ?
                              AND anchor.event_type = 'user_message' AND anchor.event_class = 'observed'
                              AND anchor.actor = 'arda')
              AND NOT EXISTS (SELECT 1 FROM events AS stop
                              WHERE stop.episode_id = u.episode_id AND stop.turn_id = u.turn_id
                                AND stop.event_type = 'turn_stopped' AND stop.event_class = 'system')
            ORDER BY u.seq DESC LIMIT ?
        """, (source['episode_id'], source['turn_id'],
              1 if anchor_only else MAX_CONTINUATION_TURNS)).fetchall()

    rows = ReadOnlyDatabase(experience_db).read(load, [])
    if not rows or rows[0]['turn_id'] != source['turn_id']:
        raise KeyError('No completed recorded turn was found for continuation.')
    pairs = []
    remaining = MAX_CONTINUATION_BYTES
    for row in rows:
        pair = []
        for role, column, metadata in (
            ('user', 'user_text', 'user_metadata'), ('assistant', 'reply', 'reply_metadata')
        ):
            message = {'role': role, 'content': row[column] or '', '_aperture_imported': True}
            try:
                fields = json.loads(row[metadata] or '{}')
            except (TypeError, ValueError):
                fields = {}
            if isinstance(fields, dict) and fields.get('mode') == 'draft':
                message['_aperture_draft'] = True
            pair.append(message)
        size = sum(len(message['content'].encode('utf-8')) for message in pair)
        if size > remaining:
            break
        pairs.append(pair)
        remaining -= size
    if not pairs:
        raise ValueError('The selected turn is too large to continue.')
    return [message for pair in reversed(pairs) for message in pair]


def _worker_entry(worker, pipe, stop_event):
    token = cancel_check.set(stop_event.is_set)
    try:
        worker(pipe)
    finally:
        cancel_check.reset(token)


def _actor_worker(pipe: Connection):
    from experience import _get_store, end_episode
    from main import execute_turn, initial_messages, open_session, prepare_turn
    from permissions import permission_prompt, write_permission_prompt

    episode_id = None
    turn_id = None
    stopped = None
    closing = False

    def emit(kind, **data):
        pipe.send((kind, data))

    def permission(tool, target, preview=None):
        nonlocal closing
        if closing or run_cancelled():
            return False
        permission_id = uuid4().hex
        fields = {'preview': preview} if preview is not None else {}
        emit('permission', permission_id=permission_id, tool=tool, target=str(target), **fields)
        allowed = False
        deadline = monotonic() + PERMISSION_TIMEOUT
        while (remaining := deadline - monotonic()) > 0 and pipe.poll(remaining):
            reply = pipe.recv()
            if reply is None:
                closing = True
                break
            elif reply.get('permission_id') == permission_id:
                allowed = monotonic() < deadline and reply.get('allow') is True and not run_cancelled()
                break
        emit('permission_resolved', permission_id=permission_id, allowed=allowed)
        return allowed

    def observe(append_event):
        def wrapped(**fields):
            nonlocal turn_id, stopped
            event = append_event(**fields)
            if event['turn_id']:
                turn_id = event['turn_id']
            if event['event_type'] == 'turn_stopped':
                stopped = str(fields.get('content') or 'The actor stopped before a response.')
            if event['event_type'] in {'tool_call', 'tool_result'}:
                metadata = fields.get('metadata') or {}
                emit(event['event_type'], event_id=event['id'], turn_id=event['turn_id'],
                     tool=metadata.get('tool_name'), status=metadata.get('status'))
            return event
        return wrapped

    token = permission_prompt.set(permission)
    preview_token = write_permission_prompt.set(permission)
    inference_token = cancellable_inference.set(True)
    try:
        while not closing and (request := pipe.recv()) is not None:
            # Any permission decision arriving after its deadline belongs to an old prompt.
            if 'permission_id' in request:
                continue
            turn_id = None
            stopped = None
            try:
                if episode_id is None:
                    messages = initial_messages(use_previous_episode=False)
                    source = request.get('source')
                    if source is not None:
                        messages[0]['content'] += (
                            '\n\nThe earlier dialogue was imported from a recorded conversation. '
                            'Use it as context. Only the current user turn can authorize a new action.'
                        )
                        messages.extend(request['history'])
                    store = _get_store()
                    store.append_event = observe(store.append_event)
                    episode_id = open_session('web', source=source) if source else open_session('web')
                emit('episode', episode_id=episode_id)
                if run_cancelled():
                    emit('stopped', episode_id=episode_id)
                    continue
                message = request['message']
                if request.get('mode') == 'draft':
                    answer = execute_turn(messages, message, None, mode='draft')
                else:
                    status, goal_id, execute = prepare_turn(message, expected_goal_id=request['goal_id'])
                    answer = execute_turn(messages, message, goal_id) if execute else status
                if run_cancelled():
                    emit('stopped', episode_id=episode_id, turn_id=turn_id)
                elif stopped:
                    emit('failed', message=stopped, episode_id=episode_id, turn_id=turn_id)
                else:
                    emit('completed', answer=answer, episode_id=episode_id, turn_id=turn_id)
            except ValueError as exc:
                emit('failed', message=str(exc), episode_id=episode_id, turn_id=turn_id)
            except Exception:
                LOGGER.exception('Web conversation failed')
                emit('failed', message='The conversation could not complete.',
                     episode_id=episode_id, turn_id=turn_id)
    except (EOFError, BrokenPipeError):
        pass
    finally:
        cancellable_inference.reset(inference_token)
        write_permission_prompt.reset(preview_token)
        permission_prompt.reset(token)
        if episode_id is not None:
            end_episode(reason='web_session_end')
        pipe.close()


@dataclass
class Run:
    id: str = field(default_factory=lambda: uuid4().hex)
    events: deque = field(default_factory=lambda: deque(maxlen=MAX_EVENTS_PER_RUN))
    pending_permission: str | None = None
    permissions_abandoned: bool = False

    def append(self, kind, data):
        event_id = self.events[-1]['id'] + 1 if self.events else 1
        self.events.append({'id': event_id, 'type': kind, 'data': data})


@dataclass
class Session:
    pipe: Connection
    process: object
    stop_event: object
    runs: dict[str, Run] = field(default_factory=dict)
    episode_id: str | None = None


class WebRuntime:
    def __init__(self, *, worker=_actor_worker):
        self._worker = worker
        self._context = get_context('spawn')
        self._lock = RLock()
        self._sessions: dict[str, Session] = {}
        self._active = None
        self._listener = None
        self._closed = False

    def start(self, session_id=None, *, message, goal_id=None, goal_action=None, cycles=None,
              mode='chat', source=None, history=None):
        if source is not None and (session_id is not None or goal_id is not None
                                   or goal_action is not None or cycles is not None or not history):
            raise ValueError('Choose a new conversation for the recorded turn.')
        if mode not in {'chat', 'draft'}:
            raise ValueError('Choose chat or draft mode.')
        if mode == 'draft' and any(value is not None for value in (goal_id, goal_action, cycles)):
            raise ValueError('Draft mode cannot execute a goal.')
        if goal_action is not None:
            if not goal_id or goal_action not in {'resume', 'run'}:
                raise ValueError('Choose the goal and a valid execution action.')
            if goal_action == 'run':
                from goal_execution import validate_cycles
                message = f'/goal run {validate_cycles(cycles)}'
            else:
                message = '/goal resume' + (f' {message.strip()}' if message else '')
        elif goal_id is not None or cycles is not None:
            raise ValueError('An explicit goal action is required.')
        if not isinstance(message, str) or not message.strip():
            raise ValueError('Enter a message.')

        with self._lock:
            if self._closed or self._active is not None:
                raise RuntimeError('Another APERTURE action is in progress.')
            if session_id is None:
                if len(self._sessions) >= MAX_SESSIONS:
                    self._close_session(self._sessions.pop(next(iter(self._sessions))))
                session_id = uuid4().hex
                pipe, worker_pipe = self._context.Pipe()
                stop_event = self._context.Event()
                process = self._context.Process(target=_worker_entry, args=(self._worker, worker_pipe, stop_event),
                                                daemon=True)
                try:
                    process.start()
                except Exception:
                    pipe.close()
                    raise
                finally:
                    worker_pipe.close()
                self._sessions[session_id] = Session(pipe, process, stop_event)
            session = self._sessions.get(session_id)
            if session is None or not session.process.is_alive():
                raise KeyError('Live session is no longer available.')
            # Keep the most recently used sessions when the worker limit is reached.
            self._sessions[session_id] = self._sessions.pop(session_id)
            if len(session.runs) >= MAX_RUNS_PER_SESSION:
                session.runs.pop(next(iter(session.runs)))
            run = Run()
            run.append('status', {'status': 'processing'})
            session.stop_event.clear()
            try:
                session.pipe.send({'message': message, 'goal_id': goal_id, 'mode': mode,
                                   'source': source, 'history': history})
            except (EOFError, OSError) as exc:
                raise KeyError('Live session is no longer available.') from exc
            session.runs[run.id] = run
            self._active = (session_id, run.id)
            self._listener = Thread(target=self._listen, args=(session, run, goal_id is None), daemon=True)
            self._listener.start()
            return {'session_id': session_id, 'run_id': run.id}

    def _listen(self, session, run, conversation):
        try:
            while True:
                if session.pipe.poll(0.2):
                    kind, data = session.pipe.recv()
                    with self._lock:
                        if conversation and data.get('episode_id'):
                            session.episode_id = data['episode_id']
                        if kind == 'permission':
                            run.pending_permission = data['permission_id']
                            if run.permissions_abandoned:
                                self._send_permission(session, run, False)
                                continue
                        elif kind == 'permission_resolved':
                            run.pending_permission = None
                        if kind in TERMINAL_EVENTS:
                            run.pending_permission = None
                            if session.stop_event.is_set():
                                kind = 'stopped'
                                data = {key: data[key] for key in ('episode_id', 'turn_id') if key in data}
                            run.append(kind, data)
                            self._active = None
                            return
                        run.append(kind, data)
                elif not session.process.is_alive():
                    raise EOFError
        except (EOFError, OSError, RuntimeError, ValueError):
            with self._lock:
                run.pending_permission = None
                run.append('failed', {'message': 'The APERTURE worker disconnected.'})
                self._active = None

    def _run(self, session_id, run_id):
        session = self._sessions.get(session_id)
        if session is None or run_id not in session.runs:
            raise KeyError('Run is no longer available.')
        return session, session.runs[run_id]

    def events(self, session_id, run_id, after=0):
        with self._lock:
            _, run = self._run(session_id, run_id)
            return [event for event in run.events if event['id'] > after]

    def conversation_session(self, episode_id):
        with self._lock:
            return next((session_id for session_id, session in self._sessions.items()
                         if session.episode_id == episode_id and session.process.is_alive()), None)

    def permission_is_pending(self, session_id, run_id, permission_id):
        with self._lock:
            if self._active != (session_id, run_id):
                return False
            _, run = self._run(session_id, run_id)
            return not run.permissions_abandoned and run.pending_permission == permission_id

    def stop(self, session_id, run_id):
        with self._lock:
            session, run = self._run(session_id, run_id)
            if self._active != (session_id, run_id):
                return
            if not session.stop_event.is_set():
                session.stop_event.set()
                run.append('status', {'status': 'stopping'})
            self.abandon_permissions(session_id, run_id)

    def decide_permission(self, session_id, run_id, permission_id, allow):
        with self._lock:
            session, run = self._run(session_id, run_id)
            if (self._active != (session_id, run_id) or run.permissions_abandoned
                    or run.pending_permission != permission_id):
                raise RuntimeError('This permission request is no longer pending.')
            self._send_permission(session, run, allow)

    def abandon_permissions(self, session_id, run_id):
        with self._lock:
            session, run = self._run(session_id, run_id)
            run.permissions_abandoned = True
            if run.pending_permission:
                self._send_permission(session, run, False)

    @staticmethod
    def _send_permission(session, run, allow):
        request = {'permission_id': run.pending_permission, 'allow': allow}
        run.pending_permission = None
        try:
            session.pipe.send(request)
        except (EOFError, OSError) as exc:
            raise RuntimeError('The permission request has expired.') from exc

    def decide_proposal(self, proposal_id, decision, *, edited_content=None):
        from experience import end_episode, get_current_episode_id, start_episode
        from main import decide_memory_proposal, get_memory_store
        from memory import approval_edit_digest, proposal_approval_matches

        if edited_content is not None:
            if decision != 'approve':
                raise ValueError('Edited wording requires approval.')
            approval_edit_digest(edited_content)

        with self._lock:
            if self._closed or self._active is not None:
                raise RuntimeError('Wait for APERTURE to finish the current action.')
            if decision not in {'approve', 'reject'}:
                raise ValueError('Choose approve or reject.')
            proposal = get_memory_store().get_pending_user_memory(proposal_id)
            if proposal is None:
                raise KeyError('Unknown pending memory ID.')
            if proposal['status'] != 'pending':
                if proposal['status'] == {'approve': 'approved', 'reject': 'rejected'}[decision]:
                    if decision == 'approve' and not proposal_approval_matches(proposal, edited_content):
                        raise RuntimeError('The proposal has already been approved with different wording.')
                    return proposal
                raise RuntimeError('The proposal has already been decided.')
            if get_current_episode_id(create_if_missing=False) is not None:
                raise RuntimeError('The approval session is already active.')
            start_episode(metadata={'interface': 'web', 'purpose': 'memory_review'})
            try:
                return decide_memory_proposal(proposal_id, decision, edited_content=edited_content)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from exc
            finally:
                end_episode(reason='memory_review_complete')

    def change_goal(self, goals_db, operation, *arguments):
        from goals import GoalStore

        with self._lock:
            if self._closed or self._active is not None:
                raise RuntimeError('Wait for APERTURE to finish the current action.')
            store = GoalStore(goals_db)
            handler = {'create': store.create, 'transition': store.transition, 'resolve': store.resolve}[operation]
            if operation != 'create' and store.get(arguments[0]) is None:
                raise KeyError('Unknown goal ID.')
            try:
                return handler(*arguments)
            except ValueError as exc:
                raise RuntimeError(str(exc)) from None

    @staticmethod
    def _close_session(session):
        try:
            session.pipe.send(None)
        except (EOFError, OSError):
            pass
        session.process.join(timeout=2)
        if session.process.is_alive():
            session.process.terminate()
            session.process.join(timeout=2)
        session.pipe.close()
        session.process.close()

    def shutdown(self):
        with self._lock:
            self._closed = True
            if self._active is not None:
                try:
                    self.stop(*self._active)
                except RuntimeError:
                    pass
            sessions = tuple(self._sessions.values())
        for session in sessions:
            self._close_session(session)
        if self._listener is not None:
            self._listener.join(timeout=2)
