# Duo mode: two models and an advisor

Duo mode keeps two models loaded behind one port. One answers and the other
advises it. You switch which one answers without reloading either.

It runs from [`tools/duo/`](../../tools/duo/) in place of the Jev guard: the
router listens on port 8900 and each model runs on its own port.

## Before you start

- A launch script that starts one model from `GUFO_MODEL`, `PORT`, `HOST`,
  `GUFO_LOG` and `GUFO_BIN`, and skips the guard when `GUFO_GUARD=0`. Duo uses
  `~/run-gufo.sh`; set `DUO_LAUNCHER` for another path. The repository's
  `scripts/run-gufo.sh` selects models with `GUFO_KIND`, so it doesn't work here.
- Enough memory for both models. The default pair is Qwen4-35B-A3B and Muse
  Glimmer 1.5 30B, with Glimmer's context set to 64K tokens.
- Optional: the d1-2b judge in `~/models/d1-2b/`. Without it, word rules choose
  when the advisor thinks first, and there's no early review.

## Run

```sh
tools/duo/duo.sh run                          # load both and follow the logs; Ctrl-C stops both
tools/duo/duo.sh run glimmer qwen4-35b        # swap who answers
DUO_WARMUP=0 tools/duo/duo.sh run             # ready sooner, slower first prompts
tools/duo/duo.sh stop
```

Ports, the pairs, context sizes, caches and the judge are set in
[`duo.json`](../../tools/duo/duo.json). Models marked `"tested": false` haven't
been run in a pair.

For the `advisor()` tool in opencode, link the plugin and restart opencode:

```sh
ln -s "$PWD/tools/duo/duo-advisor.ts" ~/.config/opencode/plugins/
```

## How advice works

![Five ways the second model gives advice in duo mode, each with its trigger, gate, input and result.](../figures/duo-advice.svg)

*Figure 1. The router decides when the second model is asked, except for `advisor()`.*

- **You ask.** Put "get advice" in your message. The answering model writes a
  detailed brief, the advisor replies, and the answering model uses that reply.
  The advice doesn't permit file changes your message didn't ask for.
- **The model asks.** It calls `advisor()`. The advisor reads the transcript and
  the reply comes back as the tool result.
- **Early review.** After two tool results and before any edit, d1 scores how
  risky the task is. At 0.40 or more, the advisor suggests an approach.
- **Stuck.** The same shell command fails twice in one turn.
- **Before done.** The model finishes a turn in which it edited files. The
  advisor answers OK, or the model goes back to fix what it reports.

> **Warning:** The review before done can lead the model to change more files
> without asking you.

The advisor reads long entries shortened and, in long chats, only the first
request and the latest steps. The router adds advice at the end of the chat, so
the answering model keeps its cache.

Advice takes as long as the advisor needs to read and write. A request waits
for it with no output on screen.

## Switch from opencode

| Command | Effect |
| --- | --- |
| `/jev switch <model>-duo` | that model answers, its pair advises |
| `/jev switch <model>` | leave duo and load one model under the guard |
| `/jev switch advisor-auto` | early review, stuck and before done (the default) |
| `/jev switch advisor-stuck` | stuck only |
| `/jev switch advisor-review` | before done only |
| `/jev switch advisor-off` | no automatic advice; `advisor()` and "get advice" still work |

`/jev switch` finds duo in `~/gufo-duo`. Link it there once, with `ln -s
"$PWD/tools/duo" ~/gufo-duo`. To stop the guard during a switch, duo runs
`~/jev-stop.sh`; set `DUO_STOP_GUARD` for another script.

The duo router doesn't stop models to make room for heavy shell commands, as
the guard does.
