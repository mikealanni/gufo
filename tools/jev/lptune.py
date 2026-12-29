"""Per-turn LPTune decision: off for bug hunting and reviews, on otherwise."""
import asyncio
import hashlib
import json
import os
import re

MODEL_MARK = "qwen4"
MODE_FILE = os.path.expanduser("~/.gufo/jev-log/lptune-mode")
BUG_WORDS = re.compile(r"\b(bugs?|debug\w*|fix\w*|crash\w*|review\w*|audit\w*|vulnerab\w*)\b", re.I)
# The plugin's own continuation prompts: the turn keeps the earlier request's decision.
CONTINUE = re.compile(r"^continue\b", re.I)
QUESTION = ("Does this request ask to find bugs, debug a problem, fix something that fails, review code "
            "or audit security? Request: ")
SHORT_WORDS = 4
TEXT_CHARS = 1500
JUDGE_TIMEOUT_S = 3.0
OFF_THRESHOLD = 0.5
CACHE_SIZE = 256

_cache: dict[str, tuple[bool, str]] = {}
_pending: set[asyncio.Task] = set()


def user_text(messages: list) -> str:
    """The latest user message, with the one before it when it is only a short follow-up."""
    texts: list[str] = []
    for m in reversed(messages):
        if not isinstance(m, dict) or m.get("role") != "user":
            continue
        content = m.get("content")
        if isinstance(content, list):
            content = " ".join(str(p.get("text", "")) for p in content if isinstance(p, dict))
        if not isinstance(content, str) or not content.strip() or CONTINUE.match(content.strip()):
            continue
        texts.insert(0, content.strip()[:TEXT_CHARS])
        if len(content.split()) >= SHORT_WORDS:
            break
    return "\n".join(texts)


def _finished(task: asyncio.Task) -> None:
    _pending.discard(task)
    if not task.cancelled():
        task.exception()


async def decide(judge, text: str) -> tuple[bool, str]:
    """(edit on, reason). Anything uncertain leaves the edit off."""
    if not text:
        return False, "no user text"
    if BUG_WORDS.search(text):
        return False, "bug words"
    key = hashlib.sha256(text.encode()).hexdigest()
    if key in _cache:
        return _cache[key]
    p = None
    if judge is not None:
        # The judge is one shared pipe: cancelling a call after its write would hand its
        # reply to the next caller, so a late call is left to finish and read it.
        task = asyncio.ensure_future(judge.yes_probability(QUESTION + text))
        _pending.add(task)
        task.add_done_callback(_finished)
        try:
            p = await asyncio.wait_for(asyncio.shield(task), JUDGE_TIMEOUT_S)
        except (asyncio.TimeoutError, RuntimeError, OSError):
            p = None
    if p is None:
        return False, "judge unavailable"
    result = (p < OFF_THRESHOLD, f"judge yes={p:.2f}")
    if len(_cache) >= CACHE_SIZE:
        _cache.clear()
    _cache[key] = result
    return result


def mode() -> str:
    """"on", "off" or "auto" (the judge decides); set by /jev lptune."""
    try:
        with open(MODE_FILE) as f:
            value = f.read().strip()
    except OSError:
        return "auto"
    return value if value in ("on", "off") else "auto"


async def apply(judge, model_id, path: str, body: bytes, log) -> bytes:
    """Adds "lptune" to a Qwen4 chat request that does not set it itself."""
    if not path.endswith("/chat/completions") or MODEL_MARK not in str(model_id or "").lower():
        return body
    try:
        data = json.loads(body or b"{}")
    except ValueError:
        return body
    if not isinstance(data, dict) or "lptune" in data or not isinstance(data.get("messages"), list):
        return body
    pinned = mode()
    if pinned != "auto":
        on, reason = pinned == "on", "pinned"
    else:
        on, reason = await decide(judge, user_text(data["messages"]))
    data["lptune"] = on
    log(f"lptune: {'on' if on else 'off'} ({reason})")
    return json.dumps(data).encode()
