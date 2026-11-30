"""Standalone memory and evidence viewer. Launch with python -m app.memory_panel."""

from __future__ import annotations

import argparse
from functools import partial
from pathlib import Path
from tempfile import TemporaryDirectory
import tkinter as tk
from tkinter import filedialog, ttk

if __package__:
    from .memory_panel_data import EXPERIENCE_DB, MEMORY_DB, PanelData, historical_search_matches, load_evaluation
    from .memory_panel_demo import create_demo_files
else:
    from memory_panel_data import EXPERIENCE_DB, MEMORY_DB, PanelData, historical_search_matches, load_evaluation
    from memory_panel_demo import create_demo_files


OWNERS = {"user": "User", "aperture": "APERTURE", "project": "Project", "world": "World"}
STATES = {
    "active": "Active", "superseded": "Superseded",
    "expired": "Expired", "forgotten": "Inactive or forgotten",
    "future": "Future", "missing": "Record no longer available",
    "unavailable": "Memory database unavailable", "unknown": "Status unavailable",
}
PATHS = {"semantic": "Semantic selection", "lexical_fallback": "Lexical fallback",
         "lexical": "Lexical search", "no_active_records": "No active records"}
CLASSES = {"observed": "Observed Event", "derived": "Derived Record", "system": "System Event"}
EVENTS = {"user_message": "User Message", "assistant_message": "APERTURE Response",
          "user_command": "User Command", "tool_call": "Tool Call",
          "tool_result": "Tool Result", "memory_formed": "Memory Formation",
          "memory_superseded": "Memory Supersession", "turn_stopped": "Turn Stopped",
          "self_state_update": "APERTURE State Update",
          "relationship_state_update": "Relationship State Update",
          "reflection_analysis": "Reflection"}
ORIGINS = {"reflection": "Memory derived from conversation", "user_approved_reflection": "Memory proposed from conversation",
           "self": "Derived APERTURE memory", "conversation": "Conversation",
           "manual": "Manual record", "explicit_user": "Explicit user request"}
PROPOSAL_STATES = {"pending": "Pending", "approved": "Approved", "rejected": "Rejected"}
TRACE_HEADING = "Records supplied to APERTURE for this turn"
SPEAKERS = {"user": "User", "aperture": "APERTURE", "tool": "Tool"}
TOOL_STATUSES = {"ok": "Succeeded", "error": "Error", "permission_denied": "Permission denied", "unknown": "Unknown"}


def _short(text, length=94):
    value = " ".join(str(text or "").split())
    return value if len(value) <= length else value[:length - 1] + "…"


def _display_time(value):
    return str(value).replace("T", " ", 1) if value else "Timestamp unavailable"


def _event_label(event):
    return EVENTS.get(event["event_type"], event["event_type"] or "Event")


def _event_class(event):
    return CLASSES.get(event["event_class"], "Event class unavailable")


def _event_body(event):
    return (f"{_event_class(event)} · {_display_time(event['created_at'])}\n"
            f"ID · {event['id']}\n{event['content'] or '(Empty record)'}")


def _validity(record):
    parts = []
    if record.get("valid_from"):
        parts.append(f"Valid from · {_display_time(record['valid_from'])}")
    if record.get("valid_until"):
        parts.append(f"Valid until · {_display_time(record['valid_until'])}")
    return "   |   ".join(parts)


class Detail(ttk.Frame):
    def __init__(self, parent):
        super().__init__(parent, padding=(10, 0, 0, 0))
        self.actions = {}
        self.columnconfigure(0, weight=1)
        self.rowconfigure(0, weight=1)
        self.text = tk.Text(self, wrap="word", height=12, width=52, font="TkDefaultFont",
                            padx=12, pady=8, spacing1=2, spacing3=3, state="disabled")
        self.text.tag_configure("heading", font=("Segoe UI", 11, "bold"), spacing1=10)
        self.text.grid(row=0, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self, orient="vertical", command=self.text.yview)
        scroll.grid(row=0, column=1, sticky="ns")
        self.text.configure(yscrollcommand=scroll.set)
        navigation = ttk.Frame(self, padding=(0, 8, 0, 0))
        self.navigation = navigation
        navigation.grid(row=1, column=0, columnspan=2, sticky="ew")
        navigation.columnconfigure(1, weight=1)
        ttk.Label(navigation, text="Open record").grid(row=0, column=0, padx=(0, 8))
        self.choice = ttk.Combobox(navigation, state="disabled", width=28)
        self.choice.grid(row=0, column=1, sticky="ew")
        self.choice.bind("<Return>", self._open)
        self.button = ttk.Button(navigation, text="Open", command=self._open, state="disabled")
        self.button.grid(row=0, column=2, padx=(8, 0))

    def _open(self, _event=None):
        action = self.actions.get(self.choice.get())
        if action:
            action()

    def render(self, lines, actions=()):
        self.actions = dict(actions)
        state = "readonly" if self.actions else "disabled"
        self.choice.configure(values=list(self.actions), state=state)
        self.choice.set(next(iter(self.actions), ""))
        self.button.configure(state="normal" if self.actions else "disabled")
        if self.actions:
            self.navigation.grid()
        else:
            self.navigation.grid_remove()
        self.text.configure(state="normal")
        self.text.delete("1.0", "end")
        for heading, body in lines:
            if heading:
                self.text.insert("end", heading + "\n", "heading")
            if body:
                self.text.insert("end", body + "\n\n")
        self.text.configure(state="disabled")
        self.text.yview_moveto(0)


class BrowserPage(ttk.Frame):
    def __init__(self, parent, column_title):
        super().__init__(parent, padding=12)
        self.columnconfigure(1, weight=1)
        self.rowconfigure(0, weight=1)
        self.left = ttk.Frame(self, width=280)
        self.left.grid(row=0, column=0, sticky="nsew")
        self.left.rowconfigure(1, weight=1)
        self.left.columnconfigure(0, weight=1)
        self.tree = ttk.Treeview(self.left, columns=("label",), show="headings", selectmode="browse")
        self.tree.heading("label", text=column_title, anchor="w")
        self.tree.column("label", width=295, minwidth=170, anchor="w")
        self.tree.grid(row=1, column=0, sticky="nsew")
        scroll = ttk.Scrollbar(self.left, orient="vertical", command=self.tree.yview)
        scroll.grid(row=1, column=1, sticky="ns")
        self.tree.configure(yscrollcommand=scroll.set)
        self.detail = Detail(self)
        self.detail.grid(row=0, column=1, sticky="nsew")

    def fill(self, rows, current=None):
        self.tree.delete(*self.tree.get_children())
        for key, label in rows:
            self.tree.insert("", "end", iid=key, values=(label,))
        children = self.tree.get_children()
        if children:
            target = current if current in children else children[0]
            self.select(target)

    def select(self, iid):
        self.tree.selection_set(iid)
        self.tree.focus(iid)
        self.tree.see(iid)

    @property
    def selected(self):
        return next(iter(self.tree.selection()), None)


class MemoryPanel:
    def __init__(self, root, memory_db, experience_db, evaluation=None):
        self.root = root
        self.paths = memory_db, experience_db
        self.evaluation = evaluation
        self.episode = None
        self.data = None
        root.title("APERTURE · Memory and Sources")
        root.geometry("1040x700")
        root.minsize(665, 440)

        toolbar = ttk.Frame(root, padding=(12, 10))
        toolbar.pack(fill="x")
        ttk.Label(toolbar, text="Memory and Sources", font=("Segoe UI", 17, "bold")).pack(side="left")
        ttk.Button(toolbar, text="Open evaluation…", command=self.choose_evaluation).pack(side="right")
        ttk.Button(toolbar, text="Refresh (F5)", command=self.refresh).pack(side="right", padx=8)

        self.tabs = ttk.Notebook(root)
        self.tabs.pack(fill="both", expand=True, padx=12)
        self.talk = BrowserPage(self.tabs, "User Messages")
        self.memory = BrowserPage(self.tabs, "Memory Records")
        self.proposals = BrowserPage(self.tabs, "Memory Proposals")
        self.status_page = ttk.Frame(self.tabs, padding=12)
        self.status = Detail(self.status_page)
        self.status.pack(fill="both", expand=True)
        self.tabs.add(self.talk, text="Conversations")
        self.tabs.add(self.memory, text="Memory and Sources")
        self.tabs.add(self.proposals, text="Proposals")
        self.tabs.add(self.status_page, text="Status and Evaluation")
        self.tabs.enable_traversal()

        session_frame = ttk.Frame(self.talk.left, padding=(0, 0, 0, 8))
        session_frame.grid(row=0, column=0, columnspan=2, sticky="ew")
        ttk.Label(session_frame, text="Session").pack(anchor="w")
        self.sessions = ttk.Combobox(session_frame, state="readonly", width=28)
        self.sessions.pack(fill="x", expand=True)
        self.sessions.bind("<<ComboboxSelected>>", self._session_selected)
        self.talk.tree.bind("<<TreeviewSelect>>", self.show_turn)
        self.memory.tree.bind("<<TreeviewSelect>>", self.show_memory)
        self.proposals.tree.bind("<<TreeviewSelect>>", self.show_proposal)
        self.footer = tk.StringVar()
        ttk.Label(root, textvariable=self.footer, padding=(12, 7)).pack(fill="x")
        root.bind("<F5>", self.refresh)
        self.refresh()
        self.sessions.focus_set()

    def refresh(self, _event=None):
        selected_turn, selected_memory, selected_proposal = (
            self.talk.selected, self.memory.selected, self.proposals.selected)
        self.data = PanelData(*self.paths)
        self.session_ids = [session["id"] for session in self.data.sessions or []]
        self.sessions.configure(values=[f"{_display_time(row['started_at'])} · {row['id']}"
                                        for row in self.data.sessions or []])
        if self.session_ids:
            self.episode = self.episode if self.episode in self.session_ids else self.session_ids[0]
            self.sessions.current(self.session_ids.index(self.episode))
        else:
            self.sessions.set("")
            self.episode = None
        self._show_session(selected_turn)
        records = self.data.memories or {}
        self.memory.fill(((key, _short(record["content"])) for key, record in records.items()), selected_memory)
        if not records:
            message = self._db_message(self.data.memory_db, self.data.memories, "No memory records yet.")
            self.memory.detail.render([("Memory", message)])
        else:
            self.show_memory()
        self.proposals.fill(((key, f"{self.proposal_state(record)} · {_short(record['content'])}")
                             for key, record in self.data.proposals_by_id.items()), selected_proposal)
        if self.data.proposals_by_id:
            self.show_proposal()
        else:
            message = self._db_message(self.data.memory_db, self.data.proposals, "No memory proposals yet.")
            self.proposals.detail.render([("Memory Proposals", message)])
        self.show_status()
        issues = [f"{label} · {db.issue}" for label, db in (
            ("Conversations", self.data.experience_db), ("Memory", self.data.memory_db)) if db.issue]
        self.footer.set("   |   ".join(issues) if issues else "Read-only View")

    @staticmethod
    def _db_message(db, records, default):
        return db.issue or ("Required fields are unavailable in this database version."
                            if records is None else default)

    def _session_selected(self, _event=None):
        index = self.sessions.current()
        if index >= 0:
            self.episode = self.session_ids[index]
            self._show_session()

    def _show_session(self, current=None):
        turns = self.data.turns(self.episode) if self.episode else []
        self.talk.fill(dict((row["turn_id"], _short(row["content"]) or "Empty message") for row in turns).items(), current)
        if not turns:
            message = self._db_message(self.data.experience_db, self.data.sessions,
                                       "No user messages recorded in this view.")
            self.talk.detail.render([("Conversations", message)])
        else:
            self.show_turn()

    def open_turn(self, event):
        if event["episode_id"] not in self.session_ids:
            self.open_event(event)
            return
        self.episode = event["episode_id"]
        self.sessions.current(self.session_ids.index(self.episode))
        self.tabs.select(self.talk)
        self._show_session(event["turn_id"])
        if self.talk.selected != event["turn_id"]:
            self.open_event(event)
        else:
            self.talk.detail.text.focus_set()

    def open_memory(self, memory_id):
        self.tabs.select(self.memory)
        self.memory.select(memory_id)
        self.show_memory()
        self.memory.tree.focus_set()

    def _event_link(self, event, label, actions):
        opener = self.open_turn if event["episode_id"] and event["turn_id"] else self.open_event
        actions.append((f"{label} · {event['id']}", partial(opener, event)))

    def open_event(self, event, *, original=False):
        window = tk.Toplevel(self.root)
        heading = f"Original Event · {_event_label(event)}" if original else _event_label(event)
        window.title(heading)
        window.transient(self.root)
        window.bind("<Escape>", lambda _event: window.destroy())
        detail = Detail(window)
        detail.pack(fill="both", expand=True, padx=10, pady=10)
        detail.render([(heading, _event_body(event))])
        ttk.Button(window, text="Close", command=window.destroy).pack(anchor="e", padx=10, pady=(0, 10))
        detail.text.focus_set()

    def _missing_event(self, event_id):
        if not self.data.event_columns or self.data.experience_db.issue:
            return f"Source unreadable · {event_id}"
        return f"Source event unavailable · {event_id}"

    def _append_sources(self, heading, event_ids, lines, actions):
        events = self.data.events_by_id(event_ids)
        if not event_ids:
            lines.append((heading, "No source event link."))
        for event_id in event_ids:
            event = events.get(event_id)
            if event:
                lines.append((f"{heading} · {_event_label(event)}", _event_body(event)))
                link = "Open source conversation" if event["turn_id"] else "Open source event"
                self._event_link(event, link, actions)
            else:
                lines.append((heading, self._missing_event(event_id)))

    def show_turn(self, _event=None):
        if self.talk.selected:
            self._render_turn(self.talk.selected)

    def _render_turn(self, turn_id):
        lines, actions = [], []
        events, replies = self.data.turn(self.episode, turn_id)
        for event in events:
            if event["event_type"] == "user_message":
                lines.append(("User Message", f"{_event_class(event)} · {_display_time(event['created_at'])}\n"
                                                 f"{event['content']}"))
        if not replies:
            lines.append(("APERTURE Response", "No recorded response."))
        for reply, trace in replies:
            lines.append(("APERTURE Response", f"{_event_class(reply)} · {_display_time(reply['created_at'])}\n"
                                             f"{reply['content']}"))
            self._append_trace(trace, events, reply["id"], lines, actions)

        for event_class, label in (("observed", "Other observed events"),
                                   ("derived", "Other derived records"),
                                   ("system", "System Events"), (None, "Unclassified events")):
            items = [f"{_event_label(event)} · {_short(event['content'], 160)}"
                     for event in events if event["event_class"] == event_class
                     and event["event_type"] not in ("user_message", "assistant_message", "turn_evidence_trace")]
            if items:
                lines.append((label, "\n".join(items)))
        self.talk.detail.render(lines, actions)

    def _append_trace(self, trace, events, reply_id, lines, actions):
        if trace is None:
            lines.append((TRACE_HEADING, "No trace recorded for this response."))
            return
        retrieval_path = trace.get("retrieval_path")
        path = PATHS.get(retrieval_path) if isinstance(retrieval_path, str) else None
        path = path or "Selection path unavailable"
        lines.append((TRACE_HEADING, f"Derived Trace\nMemory Selection · {path}"))
        searches = trace.get("memory_searches")
        if isinstance(searches, list):
            for search in searches:
                if not isinstance(search, dict) or not isinstance(search.get("selection_path"), str):
                    continue
                display = PATHS.get(search["selection_path"], "Selection path unavailable")
                lines.append(("Memory Tool", f"{display} · {search.get('tool_result_event_id') or 'Result ID unavailable'}"))
        if not any(trace[key] for key in ("context_memory", "tool_memory", "historical_event_ids")):
            lines.append((None, "Trace recorded. No memory records or historical search events were supplied."))
            return

        for key, label in (("context_memory", "Automatically supplied memory"), ("tool_memory", "Memory supplied by a tool")):
            for ref in trace[key]:
                memory_id = ref["memory_id"]
                record = (self.data.memories or {}).get(memory_id)
                then = {True: "Active", False: "Inactive"}.get(ref.get("active"), "Status unavailable")
                body = [f"Memory ID · {memory_id}", f"At response time · {then}"]
                if validity := _validity(ref):
                    body.append(validity)
                if ref.get("subject"):
                    body.append(f"Owner at response time · {OWNERS.get(ref['subject'], ref['subject'])}")
                if ref.get("memory_source"):
                    body.append(f"Record origin · {ORIGINS.get(ref['memory_source'], ref['memory_source'])}")
                if ref.get("selection_path") in PATHS:
                    body.append(f"Tool selection · {PATHS[ref['selection_path']]}")
                if ref.get("tool_result_event_id"):
                    body.append(f"Tool Result ID · {ref['tool_result_event_id']}")
                body.append(f"Current · {STATES[self.data.current_status(memory_id)]}")
                if record:
                    body.append(f"Current stored text · {record['content']}")
                    actions.append((f"Open memory · {memory_id}", partial(self.open_memory, memory_id)))
                lines.append((label, "\n".join(body)))
                if "evidence_event_ids" in ref:
                    ids = list(dict.fromkeys(item for item in (ref.get("evidence_event_ids") or [])
                                            if isinstance(item, str) and item))
                    self._append_sources("Source recorded at response time", ids, lines, actions)
                else:
                    lines.append((None, "Source links at response time were unavailable."))
                if record:
                    self._append_approvals(memory_id, lines, actions, current=True)

        if trace["historical_event_ids"]:
            matches = historical_search_matches(events, reply_id, trace)
            self._append_historical_search(trace["historical_event_ids"], matches, lines, actions)

    def _append_historical_search(self, source_ids, matches, lines, actions):
        originals = self.data.events_by_id(source_ids)
        heading = "Excerpt supplied by conversation search"
        for source_id in source_ids:
            excerpts = matches.get(source_id, [])
            if not excerpts:
                lines.append((heading, f"Supplied excerpt unavailable.\nOriginal Event ID · {source_id}"))
            for result_id, match in excerpts:
                speaker = match.get("speaker")
                label = SPEAKERS.get(speaker) if isinstance(speaker, str) else None
                body = [f"{label or 'Speaker unavailable'} · {_display_time(match.get('created_at'))}",
                        match["snippet"]]
                status = match.get("tool_status")
                if isinstance(status, str):
                    body.append(f"Recorded tool status · {TOOL_STATUSES.get(status, status)}")
                body.extend((f"Tool Result ID · {result_id}", f"Original Event ID · {source_id}"))
                lines.append((heading, "\n".join(body)))
            original = originals.get(source_id)
            if original:
                actions.append((f"Open original event · {source_id}", partial(self.open_event, original, original=True)))
                if original["episode_id"] and original["turn_id"]:
                    self._event_link(original, "Open original conversation", actions)
            else:
                lines.append(("Original Event", self._missing_event(source_id)))

    def show_memory(self, _event=None):
        memory_id = self.memory.selected
        record = (self.data.memories or {}).get(memory_id)
        if not record:
            return
        owner = OWNERS.get(record["subject"], record["subject"] or "Owner unavailable")
        source = ORIGINS.get(record["source"], record["source"] or "Origin unavailable")
        status = STATES[self.data.current_status(memory_id)]
        lines = [("Memory record", f"{record['content']}\n\n{owner} · {source}\nID · {memory_id}"),
                 ("Current status", "\n".join(filter(None, (status, _validity(record)))))]
        actions = []
        if "evidence_event_ids_json" in self.data.memory_columns:
            self._append_sources("Current recorded source", record["event_ids"], lines, actions)
        else:
            lines.append(("Sources", "This database version has no source link field."))

        self._append_approvals(memory_id, lines, actions)

        prior = record["supersedes_memory_id"]
        related = [("Previous version", prior)] if prior else []
        related.extend(("Replacement record", key) for key in self.data.successors.get(memory_id, []))
        for label, key in related:
            self._append_related_memory(label, key, lines, actions)
        self.memory.detail.render(lines, actions)

    def _append_approvals(self, memory_id, lines, actions, *, current=False):
        heading = "Available user approval" if current else "Recorded user approval"
        for approval, event in self.data.approval_events(memory_id):
            self._append_decision(approval, event, heading, lines, actions)

    def _append_decision(self, proposal, event, heading, lines, actions):
        if event:
            lines.append((heading, _event_body(event)))
            self._event_link(event, "Open decision event", actions)
        elif proposal["decision_event_id"]:
            lines.append(("Decision source", f"Decision event could not be verified · {proposal['decision_event_id']}"))
        else:
            lines.append(("Decision source", "No decision event recorded for this proposal."))

    def _append_related_memory(self, label, key, lines, actions):
        other = (self.data.memories or {}).get(key)
        lines.append((label, f"{key} · {other['content'] if other else STATES['missing']}"))
        if other:
            actions.append((f"{label} · {key}", partial(self.open_memory, key)))

    @staticmethod
    def proposal_state(proposal):
        return PROPOSAL_STATES.get(proposal["status"], "Status unavailable")

    def show_proposal(self, _event=None):
        proposal = self.data.proposals_by_id.get(self.proposals.selected)
        if not proposal:
            return
        description = [f"Status · {self.proposal_state(proposal)}",
                       f"Proposed at · {_display_time(proposal['created_at'])}",
                       f"ID · {proposal['id']}"]
        if proposal["status"] == "pending":
            description.append("Awaiting a user decision.")
        if proposal["decided_at"]:
            description.append(f"Decided at · {_display_time(proposal['decided_at'])}")
        lines = [("Derived memory proposal", proposal["content"] or "Proposal text unavailable."),
                 ("Proposal status", "\n".join(description))]
        actions = []
        self._append_sources("Proposal evidence", proposal["event_ids"], lines, actions)
        if proposal["supersedes_memory_id"]:
            self._append_related_memory("Record proposed for replacement", proposal["supersedes_memory_id"], lines, actions)
        if proposal["resulting_memory_id"]:
            self._append_related_memory("Resulting memory record", proposal["resulting_memory_id"], lines, actions)
        headings = {"approved": "Recorded user approval", "rejected": "Recorded user rejection"}
        if proposal["status"] in headings:
            decision = self.data.decision_event(proposal)
            self._append_decision(proposal, decision, headings[proposal["status"]], lines, actions)
        self.proposals.detail.render(lines, actions)

    def choose_evaluation(self):
        selected = filedialog.askopenfilename(parent=self.root, title="Open evaluation report",
                                              filetypes=[("JSON report", "*.json"), ("All files", "*.*")])
        if selected:
            self.evaluation = Path(selected)
            self.tabs.select(self.status_page)
            self.show_status()

    def show_status(self):
        health = self.data.health()
        if health["total"] is None:
            body = self._db_message(self.data.memory_db, self.data.memories, "Memory status unavailable.")
        else:
            body = "\n".join([f"Total records · {health['total']}", *(
                f"{label} · {health['status'][key]}" for key, label in STATES.items()
                if key not in ("missing", "unavailable")), "", *(f"{OWNERS.get(owner, owner or 'Owner unavailable')}"
                  f" · {count}" for owner, count in health["owners"].items())])
        lines = [("Memory status", body)]

        proposals = health["proposals"]
        if proposals is None:
            lines.append(("Memory Proposals", "Proposal records unavailable in this view."))
        else:
            lines.append(("Memory Proposals", "\n".join(f"{label} · {proposals[key]}" for key, label in (
                ("pending", "Pending"), ("approved", "Approved"), ("rejected", "Rejected")))))

        provenance = health["provenance"]
        if provenance is None:
            lines.append(("Provenance coverage", "Fields required to calculate provenance coverage are unavailable."))
        else:
            total = provenance["total_records"]
            lines.append(("Provenance coverage",
                          f"Memory records with source links · {provenance['records_with_sources']} / {total}\n"
                          f"Memory records with all sources resolved · {provenance['fully_resolved_records']} / {total}\n"
                          f"Resolved source links · {provenance['resolved_links']} / {provenance['total_links']}"))

        if self.evaluation is None:
            lines.append(("Evaluation", "Open a JSON evaluation report to inspect its metrics."))
        else:
            try:
                date_kind, date, metrics = load_evaluation(self.evaluation)
            except (OSError, ValueError, RecursionError):
                lines.append(("Evaluation", f"Report unreadable · {self.evaluation.name}"))
            else:
                lines.append(("Evaluation", f"{self.evaluation.name}\n{date_kind} · {date:%d.%m.%Y %H:%M %Z}"))
                lines.extend(metrics)
                if not metrics:
                    lines.append((None, "No grouped numeric metrics in this report."))
        self.status.render(lines)


def main():
    parser = argparse.ArgumentParser(description="Inspect APERTURE memory records in read-only mode.")
    parser.add_argument("--memory-db", type=Path, default=MEMORY_DB, help="Memory SQLite file")
    parser.add_argument("--experience-db", type=Path, default=EXPERIENCE_DB, help="Conversation SQLite file")
    parser.add_argument("--evaluation", type=Path, help="Optional evaluation JSON file")
    parser.add_argument("--demo", action="store_true", help="Open temporary synthetic records")
    args = parser.parse_args()
    root = tk.Tk()
    if args.demo:
        with TemporaryDirectory(prefix="aperture-panel-demo-") as directory:
            memory_db, experience_db = create_demo_files(Path(directory))
            MemoryPanel(root, memory_db, experience_db, args.evaluation)
            root.title("APERTURE · Memory and Sources · Synthetic demo")
            root.mainloop()
    else:
        MemoryPanel(root, args.memory_db, args.experience_db, args.evaluation)
        root.mainloop()


if __name__ == "__main__":
    main()
