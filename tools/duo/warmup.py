#!/usr/bin/env python3
from __future__ import annotations

import json
import random
import sys
import urllib.request
from pathlib import Path

ROUNDS = 3
LONG_WORDS = 17_000
TAIL_WORDS = 2_500
TIMEOUT_S = 600
WORDS = ("value", "index", "buffer", "return", "size", "offset", "result", "for", "if", "const", "auto", "state",
         "token", "cache", "row", "(", ")", "{", "}", "=", "+", ";", "\n")


def filler(rng: random.Random, words: int) -> str:
    return " ".join(rng.choice(WORDS) for _ in range(words))


def post(port: int, path: str, body: dict | None = None) -> dict:
    data = json.dumps(body).encode() if body else None
    request = urllib.request.Request(f"http://127.0.0.1:{port}{path}", data, {"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=TIMEOUT_S) as reply:
        return json.load(reply)


def main() -> None:
    config = json.loads(Path(sys.argv[1]).read_text())
    ports = [config["models"][kind]["port"] for kind in sys.argv[2:] if kind in config["models"]]
    ids = {port: post(port, "/v1/models")["data"][0]["id"] for port in ports}
    rng = random.Random()
    for _ in range(ROUNDS):
        for port in ports:
            messages = [{"role": "user", "content": filler(rng, LONG_WORDS) + "\nReply with ok."}]
            for _ in range(2):
                body = {"model": ids[port], "messages": messages, "max_tokens": 100, "temperature": 0}
                answer = post(port, "/v1/chat/completions", body)["choices"][0]["message"]
                messages += [{k: answer[k] for k in ("role", "content", "reasoning_content") if answer.get(k)},
                             {"role": "user", "content": filler(rng, TAIL_WORDS) + "\nReply with ok."}]


if __name__ == "__main__":
    main()
