// /jev command logic: per-session pause, per-feature switches, autoeffort pin, live status.
import { mkdirSync, readFileSync, readdirSync, unlinkSync, writeFileSync } from "node:fs";
import { spawn } from "node:child_process";
import { homedir } from "node:os";
import { join } from "node:path";

const LEVELS = ["none", "minimal", "low", "medium", "high", "xhigh", "max"];
const FEATURES = ["command", "effort", "goal", "finish", "pre", "recover"];
const GUARD_URL = process.env.JEV_GUARD_URL ?? "http://127.0.0.1:8900";
const safe = (s: string): string => s.replace(/[^\w.-]/g, "_");
const exists = (p: string): boolean => { try { readFileSync(p); return true; } catch { return false; } };
const rm = (p: string): void => { try { unlinkSync(p); } catch { /* absent */ } };

const duoFile = (name: string): string => join(homedir(), "gufo", "tools", "duo", name);
const duoPairs = (): Record<string, string> => {
  try { return (JSON.parse(String(readFileSync(duoFile("duo.json"), "utf8"))) as { duo?: Record<string, string> }).duo ?? {}; } catch { return {}; }
};
// What ~/gufo/tools/duo/switch.sh is doing, for the minutes when nothing answers on the guard port.
const duoState = (): string | undefined => {
  if (!exists(duoFile("run/switch.state"))) return undefined;
  const [what = "", ...rest] = String(readFileSync(duoFile("run/switch.state"), "utf8")).trim().split(" ");
  if (what !== "loading") return [what, ...rest].join(" ");
  try { process.kill(Number(rest[1]), 0); } catch { return undefined; }
  return `still loading ${rest[0]}; wait, and do not restart anything`;
};
// "<model>-duo" loads two models that advise each other; ~/gufo/tools/duo replaces the guard while they run.
const duoSwitch = (kind: string): string | undefined => {
  const script = duoFile("switch.sh");
  const main = kind.replace(/-duo$/, "");
  if (main === kind || !exists(script)) return undefined;
  const pairs = duoPairs();
  const busy = duoState();
  if (busy?.startsWith("still loading")) return busy;
  try {
    if (!pairs[main]) return `no duo pair for ${main}\nduo models: ${Object.keys(pairs).map((m) => `${m}-duo`).join(" ")}`;
    const child = spawn(script, ["duo", main], { detached: true, stdio: "ignore" });
    child.unref();
    mkdirSync(duoFile("run"), { recursive: true });
    writeFileSync(duoFile("run/switch.state"), `loading ${kind} ${child.pid}`);
    return `switching to duo: ${main} answers, ${pairs[main]} advises\nloading takes about 3 minutes; /jev switch shows when ready`;
  } catch { return "cannot start ~/gufo/tools/duo/switch.sh"; }
};

export const HELP = [
  "jev options",
  "",
  "/jev status",
  "   plugin and guard state",
  "/jev pause [all]",
  "   pause jev",
  "/jev resume [all]",
  "   resume jev",
  "/jev autoeffort on",
  "   jev picks the reasoning effort",
  "/jev autoeffort off [level]",
  "   pin the effort (default low)",
  "   levels: none (no thinking) minimal low medium high xhigh max",
  "/jev lptune auto|on|off",
  "   Qwen4 state edit: the judge decides, always on, or always off",
  "/jev switch <model> [context in k]",
  "   reload gufo as another model",
  "   <model>-duo loads two models that advise each other",
  "   models: flash-next 27b 35b qwen4-35b glm glm-coder flint laguna inkling raon1 nemochonk glimmer",
  "   duo: qwen4-35b-duo glimmer-duo",
  "/jev goal [text]",
  "   keep the agent working until the task is done",
  "   (no text = the current task; max 3 pushes)",
  "/jev goal off",
  "   cancel the goal",
  "/jev feature <name> on|off",
  "   names: command effort goal finish pre recover",
  "/jev help",
  "   this list",
].join("\n");

const lptuneMode = (logDir: string): string => {
  const file = join(logDir, "lptune-mode");
  return exists(file) ? String(readFileSync(file, "utf8")).trim() : "auto";
};

export async function control(logDir: string, sid: string, argText: string): Promise<string> {
  mkdirSync(logDir, { recursive: true });
  const [cmd = "", a = "", b = ""] = argText.trim().split(/\s+/);
  const all = join(logDir, "plugin-pause");
  const one = join(logDir, `plugin-pause.${safe(sid)}`);
  switch (cmd) {
    case "pause":
      if (a === "all") { writeFileSync(all, ""); return "jev PAUSED for all sessions."; }
      writeFileSync(one, ""); return `jev PAUSED for this session (${sid}) only.`;
    case "resume":
      if (a === "all") {
        rm(all);
        for (const f of readdirSync(logDir)) if (f.startsWith("plugin-pause.")) rm(join(logDir, f));
        return "jev RESUMED for all sessions.";
      }
      rm(one);
      return `jev RESUMED for this session (${sid}).` + (exists(all) ? " A global pause is still active (/jev resume all)." : "");
    case "autoeffort":
      if (a === "off") {
        const level = LEVELS.includes(b) ? b : "low";
        writeFileSync(join(logDir, "autoeffort-off"), level);
        return `autoeffort OFF: requests without their own effort are pinned to '${level}' (all sessions).`;
      }
      if (a === "on") { rm(join(logDir, "autoeffort-off")); return "autoeffort ON: jev picks the reasoning effort per request."; }
      return exists(join(logDir, "autoeffort-off")) ? `autoeffort: OFF, pinned to ${String(readFileSync(join(logDir, "autoeffort-off"), "utf8")).trim()}` : "autoeffort: ON";
    case "lptune": {
      const file = join(logDir, "lptune-mode");
      if (a === "auto") { rm(file); return "lptune AUTO: the judge turns it off for bug and review tasks."; }
      if (a === "on" || a === "off") { writeFileSync(file, a); return `lptune always ${a.toUpperCase()} (all sessions).`; }
      return `lptune: ${lptuneMode(logDir)}\nusage: /jev lptune auto|on|off`;
    }
    case "feature": {
      if (!FEATURES.includes(a) || (b !== "on" && b !== "off")) return `usage: /jev feature ${FEATURES.join("|")} on|off`;
      if (b === "off") writeFileSync(join(logDir, `feature-off.${a}`), ""); else rm(join(logDir, `feature-off.${a}`));
      return `feature '${a}' ${b.toUpperCase()}.`;
    }
    case "switch": {
      if (!a) {
        try {
          const g = (await (await fetch(`${GUARD_URL}/jev-guard/status`, { signal: AbortSignal.timeout(2000) })).json()) as Record<string, unknown>;
          const duoNames = Object.keys(duoPairs()).map((m) => `${m}-duo`);
          if (g.state === undefined) return "the guard is not running: gufo runs without it.\nrestart it behind the guard: ~/jev-stop.sh, then ~/run-gufo.sh";
          return `loaded: ${g.kind} (${g.model ?? "starting"})\nmodels: ${[...new Set([...(g.models as string[]), ...duoNames])].join(" ")}\nuse /jev switch <model>`;
        } catch { return duoState() ?? "the guard is not running: gufo runs without it.\nrestart it behind the guard: ~/jev-stop.sh, then ~/run-gufo.sh"; }
      }
      const ctxK = b ? Number.parseInt(b, 10) : 0;
      if (b && (!Number.isFinite(ctxK) || ctxK < 1 || ctxK > 2048)) return "usage: /jev switch <model> [context in k], e.g. /jev switch qwen4-35b 512";
      try {
        const r = await fetch(`${GUARD_URL}/jev-guard/switch`, {
          method: "POST", headers: { "content-type": "application/json" }, body: JSON.stringify({ kind: a, ctx_k: ctxK }), signal: AbortSignal.timeout(130000),
        });
        const g = (await r.json()) as Record<string, unknown>;
        if (!r.ok || typeof g.error === "object") { const duo = duoSwitch(a); if (duo) return duo; }
        if (typeof g.error === "object") return "the guard is not running: gufo runs without it.\nrestart it behind the guard: ~/jev-stop.sh, then ~/run-gufo.sh";
        if (!r.ok) return `switch failed: ${g.error ?? r.status}${g.models ? `\nmodels: ${(g.models as string[]).join(" ")}` : ""}`;
        return g.note ? `${a}: ${g.note}` : `switching to ${a}\ngufo restarts now; /jev switch shows when it is loaded`;
      } catch { return duoSwitch(a) ?? duoState() ?? "the guard is not running: gufo runs without it.\nrestart it behind the guard: ~/jev-stop.sh, then ~/run-gufo.sh"; }
    }
    case "goal": {
      const rest = argText.trim().slice(cmd.length).trim();
      if (rest.toLowerCase() === "off") { writeFileSync(join(logDir, "goal-off"), ""); return "goal cancelled for the next agent turn."; }
      writeFileSync(join(logDir, "goal-pending"), rest);
      return rest ? `goal armed: ${rest.slice(0, 80)}\nit takes effect when the agent next stops.` : "goal armed for the current task\nit takes effect when the agent next stops.";
    }
    case "help": return HELP;
    case "status": case "": return await status(logDir, sid);
    default: return `unknown option "${cmd}"\n\n${HELP}`;
  }
}

async function status(logDir: string, sid: string): Promise<string> {
  const paused = exists(join(logDir, `plugin-pause.${safe(sid)}`)) || exists(join(logDir, "plugin-pause"));
  const feats = FEATURES.map((f) => `${f} ${exists(join(logDir, `feature-off.${f}`)) || process.env[`JEV_${f.toUpperCase()}`] === "off" ? "off" : "on"}`).join(", ");
  const lines: string[] = ["jev status", "", `plugin: ${paused ? "PAUSED" : "active"}`, `features: ${feats}`, `lptune: ${lptuneMode(logDir)}`];
  lines.push(exists(join(logDir, "autoeffort-off")) ? `autoeffort: off, pinned to ${String(readFileSync(join(logDir, "autoeffort-off"), "utf8")).trim()}` : "autoeffort: on");
  try {
    const r = await fetch(`${GUARD_URL}/jev-guard/status`, { signal: AbortSignal.timeout(2000) });
    const g = (await r.json()) as Record<string, unknown>;
    if (g.state === undefined) { lines.push("guard: not running (port 8900 is served without it)"); return lines.join("\n"); }
    lines.push(`guard: ${g.state}`, `model: ${g.model ?? "-"} (${g.kind ?? "-"})`, `free memory: ${g.mem_available_gb} GB`,
      `judge: ${g.judge ? "on" : "off"}`, `stops: ${g.stops}`);
  } catch { lines.push("guard: unreachable"); }
  return lines.join("\n");
}
