"""Serve the web workspace with temporary synthetic records for browser review."""

import argparse
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

import uvicorn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "app"))

import experience
import goals
import memory
from web_api import create_app
from web_runtime import WebRuntime


def seed(directory):
    memory_path = directory / "memory.db"
    experience_path = directory / "experience.db"
    goals_path = directory / "goals.db"
    memory._STORE = store = memory.MemoryStore(memory_path)
    experience._STORE = experience.ExperienceStore(experience_path)
    goals._STORE = goal_store = goals.GoalStore(goals_path)

    def user_message(text):
        turn = experience.start_turn(text)
        return turn, experience.get_turn_events(turn)[0]["id"]

    def event(kind, classification, text, *, turn=None, metadata=None, actor="system"):
        return experience.record_event(event_type=kind, event_class=classification, content=text,
                                       turn_id=turn, metadata=metadata, actor=actor)

    experience.start_episode(metadata={"interface": "synthetic preview"})
    turn, source = user_message("For Atlas, keep Wednesday mornings open for field-note review.")
    original = store.remember("Reserve Wednesday mornings for Atlas field-note review.",
                              category="preference", evidence_event_ids=[source])
    experience.record_assistant_message(turn, "I’ve recorded Wednesday mornings for Atlas field-note review.")
    experience.end_episode(reason="synthetic_session_end")

    experience.start_episode(metadata={"interface": "synthetic preview"})
    turn, update = user_message("Move the Atlas field-note review from Wednesday to Thursday morning.")
    current = store.supersede(original["id"], content="Review Atlas field notes on Thursday mornings.",
                              category="preference", importance=4, source="conversation",
                              subject="user", evidence_event_ids=[update])
    experience.record_assistant_message(turn, "Thursday morning is now the Atlas review slot.")
    event("memory_superseded", "derived", "Updated the review schedule.", turn=turn)
    for content, category, subject in (
        ("Atlas collects field notes before drafting its weekly report.", "fact", "project"),
        ("Include a short evidence summary in Atlas handoff notes.", "preference", "user"),
        ("Keep observations and interpretations separate in Atlas notes.", "decision", "user"),
    ):
        store.remember(content, category=category, subject=subject)
    experience.end_episode(reason="synthetic_session_end")

    experience.start_episode(metadata={"interface": "synthetic preview"})
    turn, _ = user_message("When do I usually set aside time to review the Atlas field notes?")
    call = event("tool_call", "observed", "Search stored Atlas preferences.", turn=turn,
                 actor="aperture", metadata={"tool_name": "search_memory"})
    result = event("tool_result", "observed", current["content"], turn=turn, actor="tool",
                   metadata={"tool_name": "search_memory", "status": "ok", "call_event_id": call["id"]})
    reply = experience.record_assistant_message(turn, "You set aside Thursday mornings to review Atlas field notes.")
    event("turn_evidence_trace", "derived", "", turn=turn, metadata={
        "schema_version": 1,
        "assistant_event_id": reply["id"],
        "retrieval_path": "semantic",
        "context_memory": [{
            "memory_id": current["id"],
            "subject": "user",
            "memory_source": "conversation",
            "active": True,
            "valid_from": current["valid_from"],
            "evidence_event_ids": [update],
        }],
        "tool_memory": [],
        "historical_event_ids": [],
    })
    turn, update = user_message("From next week, move my Atlas field-note review to Friday afternoons.")
    store.create_pending_user_memory(content="Review Atlas field notes on Friday afternoons.",
                                     category="preference", importance=4, evidence_event_ids=[update],
                                     supersedes_memory_id=current["id"])
    experience.record_assistant_message(turn, "The proposed change to Friday afternoons is ready for review.")
    event("reflection_analysis", "derived", "Identified an update to the existing review schedule.", turn=turn)
    turn, planning = user_message("I sometimes sketch field notes on paper before entering them.")
    store.create_pending_user_memory(content="Sketch field notes on paper before entering them.",
                                     category="preference", importance=2, evidence_event_ids=[planning])
    experience.record_assistant_message(turn, "I’ve left this as a separate proposal for your review.")
    experience.end_episode(reason="synthetic_session_end")

    finished = goal_store.create("Organize the previous Atlas evidence summary.")
    goal_store.transition(finished["id"], "completed")
    goal = goal_store.create("Prepare the next Atlas field-note handoff.")
    action = goal_store.begin_action(goal["id"], "search_memory", {"query": "Atlas"}, call["id"])
    goal_store.finish_action(action, "ok", result["id"], current["content"])
    goal_store.checkpoint(goal["id"], "Grouped the observations by source.", "Check for missing references.")
    goal_store.transition(goal["id"], "paused")
    return memory_path, experience_path, goals_path


def fixture_worker(pipe):
    """Complete preview runs without contacting local Ollama or executing tools."""
    while (request := pipe.recv()) is not None:
        answer = "Synthetic preview response."
        if request["message"] == "Check the synthetic permission prompt.":
            pipe.send(("permission", {"permission_id": "preview-permission", "tool": "forget_memory",
                                      "target": "A synthetic memory record"}))
            decision = pipe.recv()
            if decision is None:
                return
            allowed = decision.get("allow") is True
            pipe.send(("permission_resolved", {"permission_id": "preview-permission", "allowed": allowed}))
            answer = "Synthetic permission allowed." if allowed else "Synthetic permission denied."
        pipe.send(("completed", {"answer": answer, "episode_id": None, "turn_id": None}))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8767)
    args = parser.parse_args()
    scratch = ROOT / ".reliability-tmp"
    scratch.mkdir(exist_ok=True)
    with TemporaryDirectory(prefix="web-preview-", dir=scratch) as temporary:
        memory_db, experience_db, goals_db = seed(Path(temporary))
        app = create_app(memory_db=memory_db, experience_db=experience_db, goals_db=goals_db,
                         runtime=WebRuntime(worker=fixture_worker),
                         probe=lambda: {"status": "unavailable", "model": "qwen3.5:4b"})
        uvicorn.run(app, host="127.0.0.1", port=args.port)


if __name__ == "__main__":
    main()
