"""Unload both models for a heavy command and reload them after it, with the guard's detection."""
from __future__ import annotations

import asyncio
import os
import re
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from aiohttp import web

if TYPE_CHECKING:
    from duo import Duo

POLL_S = 0.5
RETRY_S = 30
COMMAND_CHARS = 4000
SEGMENT_CHARS = 300
# Commands that stop or move the pair themselves.
OWN_SCRIPTS = re.compile(r"\b(duo|switch)\.sh\b")
# chmod and shell syntax checks run nothing, whatever the name of the script they are given.
RUNS_NOTHING = re.compile(r"(^|[;&|\n])[ \t]*(?:chmod|(?:ba)?sh[ \t]+-n)[ \t](?:[^;&|\n<>$`()]|[0-9]?>&[0-9])*(?=$|[;&|\n])")


@dataclass
class Watch:
    needle: str
    since: float
    quiet: float
    seen: bool = False
    idle_since: float | None = None


class Heavy:
    def __init__(self, duo: Duo, settings: dict[str, Any], script: Path) -> None:
        sys.path.insert(0, str(Path(settings["guard_dir"]).expanduser()))
        import guard

        guard.load_learned()
        self.guard = guard
        self.duo = duo
        self.settings = settings
        self.script = script
        self.loaded = asyncio.Event()
        self.loaded.set()
        self.changing = asyncio.Lock()
        self.watches: list[Watch] = []
        self.watcher: asyncio.Task[None] | None = None

    async def decide(self, command: str) -> str:
        """The part of the command that needs the models unloaded, or an empty string."""
        guard = self.guard
        if OWN_SCRIPTS.search(command) or guard.restarts_server(command):
            return ""
        command = RUNS_NOTHING.sub(r"\1 true ", command)
        if re.fullmatch(r"(?:\btrue\b|[;&|\s])*", command):
            return ""
        verdict, segment = guard.classify(command)
        by_judge = False
        if verdict == "unknown":
            reason, excerpt = guard.inspect_scripts(command)
            judge = self.duo.judge if self.duo.judge_ready else None
            if judge is None:
                verdict = "heavy" if reason else "light"
            else:
                context = f"\nScript contents:\n{excerpt}" if excerpt else ""
                p = await self.duo.judge_yes(judge.prompt + segment + context)
                by_judge = p is not None and p >= self.duo.cutoff
                verdict = "heavy" if by_judge else "light"
        if verdict != "heavy":
            return ""
        resources = guard.resources_of(segment) | guard.script_resources(command)
        if by_judge:
            patterns = (("gpu", guard.GPU_CONTENT), ("npu", guard.NPU_CONTENT), ("ram", guard.RAM_CONTENT))
            resources |= {name for name, pattern in patterns if pattern.search(segment)}
        return segment if self.conflicts(resources, command) else ""

    def conflicts(self, resources: set[str], command: str) -> bool:
        return bool(self.guard.conflicts(resources, command, self.guard.mem_available_gb(), 0, self.duo.lock.locked()))

    async def prepare(self, segment: str) -> str:
        """Unloads the models unless the command needs nothing they hold. Returns why it was skipped."""
        guard = self.guard
        if OWN_SCRIPTS.search(segment) or guard.restarts_server(segment):
            return "server-command"
        needle = guard.needle_for(segment)
        if len(needle) < guard.MIN_NEEDLE_CHARS:
            return "generic"
        resources = guard.resources_of(segment) | guard.script_resources(segment)
        if resources and not self.conflicts(resources, segment):
            return "no-conflict"
        multi = bool(re.search(r"\.(py|sh)\b|&\s*$|\b(nohup|setsid)\b", segment))
        quiet = guard.MULTI_PASS_QUIET if multi else self.settings["quiet_s"]
        async with self.changing:
            if self.loaded.is_set():
                # Waits for the request in flight; later ones wait for the reload.
                async with self.duo.lock:
                    self.loaded.clear()
                    self.duo.log("unloading", command=segment[:200])
                    if not await self.run("unload"):
                        self.loaded.set()
                        return "unload-failed"
            self.watches.append(Watch(needle, time.time() - 3, quiet))
            if self.watcher is None or self.watcher.done():
                self.watcher = asyncio.create_task(self.watch())
        return ""

    def finished(self, watch: Watch) -> bool:
        now = time.time()
        if now - watch.since > self.settings["max_hold_s"]:
            return True
        if self.guard.find_pids(watch.needle, watch.since):
            watch.seen, watch.idle_since = True, None
            return False
        watch.idle_since = watch.idle_since or now
        return now - watch.idle_since >= (watch.quiet if watch.seen else self.settings["appear_grace_s"])

    async def watch(self) -> None:
        while True:
            self.watches = [w for w in self.watches if not self.finished(w)]
            if not self.watches and self.guard.mem_available_gb() >= self.settings["reload_free_gb"]:
                async with self.changing:
                    if self.watches:
                        continue
                    self.duo.log("reloading")
                    if await self.run("load", self.duo.main, next((k for k in self.duo.models if k != self.duo.main), "none")):
                        self.loaded.set()
                        self.duo.log("reloaded")
                        return
                    self.duo.log("reload_failed", retry_s=RETRY_S)
                await asyncio.sleep(RETRY_S)
            await asyncio.sleep(POLL_S)

    async def run(self, *args: str) -> bool:
        with (self.script.parent / "run" / "heavy.out").open("ab") as out:
            # No warm-up on a reload: the waiting reply would be held for minutes more.
            process = await asyncio.create_subprocess_exec(str(self.script), *args, stdout=out, stderr=out,
                                                           env={**os.environ, "DUO_WARMUP": "0"})
            return await process.wait() == 0

    async def classify_command(self, request: web.Request) -> web.Response:
        command = str((await request.json()).get("command", ""))[:COMMAND_CHARS]
        segment = await self.decide(command)
        return web.json_response({"heavy": bool(segment), "segment": segment})

    async def prepare_command(self, request: web.Request) -> web.Response:
        segment = str((await request.json()).get("segment", ""))[:SEGMENT_CHARS]
        if not segment:
            return web.json_response({"error": "segment required"}, status=400)
        skipped = await self.prepare(segment)
        return web.json_response({"state": "up" if self.loaded.is_set() else "down",
                                  **({"skipped": skipped} if skipped else {}),
                                  "mem_available_gb": self.guard.mem_available_gb()})
