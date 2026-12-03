"""Cooperative cancellation of the current web run."""

from contextvars import ContextVar

cancel_check = ContextVar('cancel_check', default=lambda: False)


def run_cancelled() -> bool:
    return cancel_check.get()()
