"""Application tool authorization; scoped tools enforce their own paths too."""
import os
from contextvars import ContextVar
from pathlib import Path
from workspace import WritePreviewError, _root, preview_text_write


def resolve_mode(environ=None):
    environ = os.environ if environ is None else environ
    profile = environ.get('APERTURE_TOOL_PROFILE', 'memory').strip().lower()
    if profile not in {'memory', 'advanced'}:
        raise ValueError('APERTURE_TOOL_PROFILE must be memory or advanced')
    return 'AUTONOMOUS' if profile == 'advanced' else 'MEMORY_ASSISTANT'


MODE = resolve_mode()
WORKSPACE = Path(os.environ.get('APERTURE_WORKSPACE', str(Path(__file__).resolve().parent.parent)))
MEMORY_TOOLS = {'save_memory', 'search_memory', 'save_self_memory', 'forget_memory',
                'recall_recent_activity', 'search_experience'}
SCOPED_READS = {'discover_workspace', 'read_source', 'search_workspace', 'snapshot_text'}
SCOPED_WRITES = {'create_text', 'update_text'}
HOST_TOOLS = {'list_directory', 'read_file', 'write_file', 'open_app', 'run_terminal'}
KNOWN_TOOLS = MEMORY_TOOLS | SCOPED_READS | SCOPED_WRITES | HOST_TOOLS
permission_prompt = ContextVar('permission_prompt', default=None)
write_permission_prompt = ContextVar('write_permission_prompt', default=None)


def tool_enabled(tool_name):
    return tool_name in KNOWN_TOOLS and (MODE != 'MEMORY_ASSISTANT' or tool_name not in HOST_TOOLS)


def _workspace_allowed(arguments):
    if not isinstance(arguments, dict) or not isinstance(arguments.get('root'), str):
        return False
    try:
        root = _root(arguments['root'])
        return root.is_relative_to(WORKSPACE.resolve())
    except (OSError, ValueError):
        return False


def _automatic_permission(tool_name, arguments):
    """Return None for operations requiring explicit approval."""
    if tool_name not in KNOWN_TOOLS:
        return False
    if MODE == 'MEMORY_ASSISTANT':
        if tool_name == 'forget_memory':
            return None
        if tool_name in MEMORY_TOOLS:
            return True
        if tool_name in SCOPED_READS | SCOPED_WRITES and _workspace_allowed(arguments):
            return True if tool_name in SCOPED_READS else None
        return False
    if MODE not in {'AUTONOMOUS', 'BALANCED', 'SAFE'}:
        return False
    if tool_name in SCOPED_WRITES or tool_name == 'write_file':
        return None
    if MODE == 'AUTONOMOUS':
        return True
    if MODE == 'BALANCED' and tool_name in SCOPED_READS | {
            'list_directory', 'read_file', 'search_memory', 'recall_recent_activity',
            'search_experience'}:
        return True
    return None


def check_permission(tool_name: str, target: str = '', *, arguments=None) -> bool:
    decision = _automatic_permission(tool_name, arguments)
    if decision is not None:
        return decision
    if tool_name in SCOPED_WRITES:
        fields = {'root', 'path', 'content'}
        if tool_name == 'update_text':
            fields.add('expected_fingerprint')
        if not isinstance(arguments, dict) or set(arguments) != fields:
            raise WritePreviewError('rejected', 'Workspace write arguments do not match the required fields.')
        # The proposed bytes and expected base come from this specific tool call.
        preview = preview_text_write(tool_name, **arguments)
        prompt = write_permission_prompt.get()
        if prompt is not None:
            return prompt(tool_name, target, preview)
        return ask(tool_name, f'{target}\n\n{preview}')
    return ask(tool_name, target)


def historical_tool_visible(tool_name: str, arguments: dict) -> bool:
    """Authorize showing only a historical environmental tool name and status."""
    return (tool_name in SCOPED_READS | HOST_TOOLS
            and _automatic_permission(tool_name, arguments) is True)


def ask(tool_name: str, target: str) -> bool:
    prompt = permission_prompt.get()
    if prompt is not None:
        return prompt(tool_name, target)
    print(f'\n[PERMISSION] {tool_name} -> {target}')
    return input('Allow? (y/n): ').strip().lower() == 'y'
