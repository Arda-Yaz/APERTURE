"""Structural validation shared by the temporary cognitive states."""

import json


def parse_model_json(text: str) -> dict | None:
    if not text:
        return None
    try:
        start = text.index("{")
        end = text.rindex("}") + 1
        return json.loads(text[start:end])
    except Exception:
        return None


def sanitize_state(state, *, item_limits, max_item_length: int) -> dict | None:
    if not isinstance(state, dict) or state.keys() != item_limits.keys():
        return None

    cleaned = {}
    for field, limit in item_limits.items():
        items = state[field]
        if not isinstance(items, list):
            return None
        cleaned[field] = _sanitize_items(items, limit, max_item_length)
    return cleaned


def _sanitize_items(items: list, limit: int, max_item_length: int) -> list[str]:
    cleaned = []
    seen = set()
    for item in items:
        if not isinstance(item, str):
            continue
        text = " ".join(item.split())
        if not text or len(text) > max_item_length:
            continue
        normalized = text.casefold()
        if normalized in seen:
            continue
        seen.add(normalized)
        cleaned.append(text)
        if len(cleaned) >= limit:
            break
    return cleaned
