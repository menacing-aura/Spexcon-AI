"""Terminal chat with optional, local conversation persistence."""

from contextlib import contextmanager
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

HELP = "Commands: /undo, /retry, /style brief|balanced|detailed, /think auto|on|off, /help, /quit"
THINK_MODES = ("auto", "on", "off")
STYLES = {
    "brief": ("Keep it concise. Include the essentials and honor any explicit length request.", 96),
    "balanced": ("", 192),
    "detailed": ("Add context or a concrete example when useful. Honor any explicit length request.", 384),
}


def read_transcript(path):
    if path is None:
        return []
    try:
        document = json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return []
    if not isinstance(document, dict) or document.get("version") != 1:
        raise ValueError(f"Unsupported chat file: {path}")
    turns = document.get("messages")
    if not isinstance(turns, list) or len(turns) % 2:
        raise ValueError(f"Malformed chat file: {path}")
    for index, message in enumerate(turns):
        role = "assistant" if index % 2 else "user"
        if (not isinstance(message, dict) or message.get("role") != role
                or not isinstance(message.get("content"), str) or not message["content"].strip()):
            raise ValueError(f"Malformed chat file: {path}")
    return [{"role": turn["role"], "content": turn["content"]} for turn in turns]


@contextmanager
def _lock_directory(directory):
    if os.name != "posix":
        yield
        return
    import fcntl

    fd = os.open(directory, os.O_RDONLY)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        yield
    finally:
        os.close(fd)


def _save(path, messages, previous):
    if path is None:
        return
    payload = json.dumps({"version": 1, "messages": messages}, ensure_ascii=False, indent=2) + "\n"
    with _lock_directory(path.parent):
        if read_transcript(path) != previous:
            raise ValueError("This chat file changed on disk. Reopen it to continue.")
        temporary = None
        try:
            with NamedTemporaryFile(dir=path.parent, mode="w", encoding="utf-8", delete=False) as stream:
                temporary = Path(stream.name)
                stream.write(payload)
                stream.flush()
                os.fsync(stream.fileno())
            temporary.replace(path)
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)


def run_session(answer, turns, style, path, *, think="auto", read=input, write=print):
    write(HELP)
    if turns:
        write(f"Resumed {len(turns) // 2} exchanges.")
    while True:
        try:
            prompt = read("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            return
        if not prompt:
            continue
        command, _, argument = prompt.partition(" ")
        argument = argument.strip()
        if command == "/quit":
            return
        if command == "/help":
            write(HELP)
            continue
        if command == "/style":
            if argument in STYLES:
                style = argument
                write(f"Reply style: {style}")
            else:
                write(f"Reply style: {style}. Choose brief, balanced, or detailed.")
            continue
        if command == "/think":
            if argument in THINK_MODES:
                think = argument
                write(f"Thinking mode: {think}")
            else:
                write(f"Thinking mode: {think}. Choose auto, on, or off.")
            continue
        if command in {"/undo", "/retry"} and (not turns or argument):
            write("Use /undo or /retry after a completed exchange.")
            continue
        if prompt.startswith("/") and command not in {"/undo", "/retry"}:
            write("Unknown command. Type /help for commands.")
            continue
        try:
            if command == "/undo":
                updated = turns[:-2]
                label = "Removed the last exchange."
            else:
                retry = command == "/retry"
                pending = turns[:-1] if retry else [*turns, {"role":"user","content":prompt}]
                reply = answer(pending, style, temperature=0.7 if retry else None, think=think)
                if not reply.strip():
                    raise ValueError("Core Mini returned an empty reply.")
                updated = [*pending, {"role":"assistant","content":reply}]
                label = f"Core Mini: {reply}"
            _save(path, updated, turns)
        except (OSError, ValueError, KeyboardInterrupt) as exc:
            write(str(exc) or "Interrupted.")
            continue
        turns = updated
        write(label)
