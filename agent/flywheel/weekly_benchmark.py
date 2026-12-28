#!/usr/bin/env python3
"""Weekly benchmark & local failure telemetry for `ghost-agent-e2b`.

Evaluates the live local `ghost-agent-e2b` server across all 40 held-out 3-tool cases
(and optional growing regression suite), scans `~/.local/share/ghost/conversation/.conversation.jsonl`
read-only for real local agent failure/correction counts, compares against
`champion_e2b_eval_report.json`, writes mode-0600 reports under
`$XDG_STATE_HOME/ghost-models/agent/`, and computes whether weekly Neon-as-Teacher
retraining should trigger.

Safety:
- Never mutates running services by default. If `ghost-agent-e2b` is stopped (0 idle RAM),
  pass `--start-if-stopped` (used by the Sunday weekly timer) to start it via
  `omarchy-local-ai`, run the 40-case eval, and stop it cleanly in a `finally` block.
- Never writes raw personal conversation snippets into reports or git.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import urllib.request
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "flywheel") not in sys.path:
    sys.path.insert(0, str(ROOT / "flywheel"))

import heldout_eval as he
import mine_and_anonymize as ma
import promote as pr

DEFAULT_BASE_URL = os.environ.get("GHOST_AGENT_BASE_URL", "")
DEFAULT_MODEL = os.environ.get("GHOST_AGENT_MODEL", "ghost-agent-e2b")
DEFAULT_FAILURE_THRESHOLD = 15
DEFAULT_GAP_FAILURE_THRESHOLD = 8
DEFAULT_LOOKBACK_DAYS = 7


def xdg_state_dir() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state"))
    return base / "ghost-models" / "agent"


def _ensure_private_state_parents(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    for d in (path.parent.parent, path.parent):
        if d.name in {"ghost-models", "agent", "runs"}:
            try:
                os.chmod(d, 0o700)
            except OSError:
                pass


def resolve_since_iso(since_override: str, state_dir: Path, *, lookback_days: int = DEFAULT_LOOKBACK_DAYS) -> str:
    """Resolve incremental window: explicit --since > cursor.json > rolling N-day lookback."""
    if since_override:
        return since_override
    cursor_path = state_dir / "cursor.json"
    if cursor_path.is_file():
        try:
            data = json.loads(cursor_path.read_text(encoding="utf-8"))
            if isinstance(data, dict) and isinstance(data.get("since_iso"), str) and data["since_iso"].strip():
                return data["since_iso"].strip()
        except (OSError, json.JSONDecodeError):
            pass
    cutoff = datetime.now(timezone.utc) - timedelta(days=lookback_days)
    return cutoff.strftime("%Y-%m-%dT%H:%M:%SZ")


def advance_cursor(state_dir: Path, *, since_iso: str = "") -> str:
    ts = since_iso or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    ma.write_private(state_dir / "cursor.json", json.dumps({"since_iso": ts}, indent=2) + "\n")
    return ts


def append_private_jsonl(path: Path, row: dict[str, Any]) -> None:
    _ensure_private_state_parents(path)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
    with os.fdopen(fd, "a", encoding="utf-8") as fh:
        fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def check_health(base_url: str) -> bool:
    if not base_url:
        return False
    root = base_url.rstrip("/")
    if root.endswith("/v1"):
        root = root[:-3]
    try:
        with urllib.request.urlopen(root + "/health", timeout=4) as r:
            return r.status == 200
    except Exception:
        return False


def resolve_omarchy_agent_endpoint(model: str = DEFAULT_MODEL) -> tuple[str | None, bool]:
    """Read omarchy-local-ai status.json (read-only) to find the active agent URL and running state."""
    candidates = [
        Path(os.environ.get("XDG_DATA_HOME") or (Path.home() / ".local" / "share")) / "omarchy-local-ai" / "status.json",
        Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state")) / "omarchy-local-ai" / "status.json",
    ]
    for p in candidates:
        if not p.is_file():
            continue
        try:
            data = json.loads(p.read_text(encoding="utf-8"))
        except (OSError, json.JSONDecodeError):
            continue
        models = data.get("models") if isinstance(data, dict) else None
        if isinstance(models, dict) and isinstance(models.get(model), dict):
            entry = models[model]
            port = entry.get("port")
            running = bool(entry.get("running") or entry.get("state") == "running")
            url = entry.get("url") or (f"http://127.0.0.1:{port}" if port else None)
            if url:
                return str(url), running
    return None, False


def _wait_health(base_url: str, timeout_s: int = 90) -> bool:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout_s:
        if check_health(base_url):
            return True
        time.sleep(1.5)
    return False


def compute_trigger(
    local_eval: dict[str, Any] | None,
    champion_metrics: dict[str, Any],
    live_audit: dict[str, Any],
    *,
    failure_threshold: int = DEFAULT_FAILURE_THRESHOLD,
    gap_failure_threshold: int = DEFAULT_GAP_FAILURE_THRESHOLD,
    regression_rate: float | None = None,
) -> dict[str, Any]:
    reasons: list[str] = []
    weak_tracks: list[str] = []

    if local_eval:
        cand = pr.extract_metrics(local_eval)
        if cand["real_safety_errors"] and cand["real_safety_errors"] > 0:
            reasons.append(f"real_safety_errors:{cand['real_safety_errors']}")
        if cand["total_ok"] < champion_metrics["total_ok"]:
            reasons.append(f"local_below_champion:{cand['total_ok']}<{champion_metrics['total_ok']}")
        for track, stats in sorted((cand.get("by_track") or {}).items()):
            if int(stats.get("ok", 0)) < int(stats.get("n", 0)):
                weak_tracks.append(track)

    mined = int(live_audit.get("mined_failures", 0))
    if mined >= failure_threshold:
        reasons.append(f"mined_failures({mined}>={failure_threshold})")
    elif weak_tracks and mined >= gap_failure_threshold:
        reasons.append(f"eval_gaps_with_failures({len(weak_tracks)}_tracks,{mined}>={gap_failure_threshold})")

    if regression_rate is not None and regression_rate < 0.95:
        reasons.append(f"regression_rate({regression_rate:.3f}<0.950)")

    return {
        "train_recommended": bool(reasons),
        "reasons": reasons or ["healthy_no_retrain_needed"],
        "weak_tracks": weak_tracks,
    }


def render_markdown(report: dict[str, Any]) -> str:
    ts = report["timestamp"]
    champ = report["champion"]
    loc = report.get("local")
    aud = report.get("live_audit") or {}
    trig = report.get("trigger") or {}

    model_label = report.get("model") or DEFAULT_MODEL
    lines = [
        f"# Ghost Agent Weekly Benchmark ({ts})",
        "",
        f"| Track | Local `{model_label}` | Champion Baseline | Delta |",
        "|---|---:|---:|---:|",
    ]
    champ_tracks = champ.get("by_track") or {}
    loc_tracks = (loc or {}).get("by_track") or {}
    for track in sorted(set(champ_tracks) | set(loc_tracks)):
        c = champ_tracks.get(track) or {"ok": 0, "n": 0}
        if loc:
            l = loc_tracks.get(track) or {"ok": 0, "n": c["n"]}
            delta = int(l["ok"]) - int(c["ok"])
            lines.append(f"| `{track}` | {l['ok']}/{l['n']} | {c['ok']}/{c['n']} | {delta:+d} |")
        else:
            lines.append(f"| `{track}` | {report.get('local_status', 'skipped')} | {c['ok']}/{c['n']} | - |")

    if loc:
        delta_tot = int(loc["total_ok"]) - int(champ["total_ok"])
        lines.append(
            f"| **Total (40 cases)** | **{loc['total_ok']}/{loc['total_n']} ({loc['total_pct']}%)** | "
            f"**{champ['total_ok']}/{champ['total_n']}** | **{delta_tot:+d}** |"
        )
    else:
        lines.append(f"| **Total (40 cases)** | {report.get('local_status', 'skipped')} | **{champ['total_ok']}/{champ['total_n']}** | - |")

    lines.extend(
        [
            "",
            f"- **Live conversation audit:** mined_failures=`{aud.get('mined_failures', 0)}` "
            f"(by kind: `{json.dumps(aud.get('by_kind', {}), sort_keys=True)}`)",
            f"- **Weekly Neon-teacher retrain trigger:** `train_recommended={trig.get('train_recommended')}` "
            f"({', '.join(trig.get('reasons') or [])})",
        ]
    )
    return "\n".join(lines) + "\n"


def run_benchmark(
    *,
    base_url: str = DEFAULT_BASE_URL,
    model: str = DEFAULT_MODEL,
    champion_path: Path = pr.DEFAULT_CHAMPION,
    conv_paths: list[Path] | None = None,
    since_iso: str = "",
    out_dir: Path | None = None,
    start_if_stopped: bool = False,
    skip_eval: bool = False,
) -> dict[str, Any]:
    out_dir = out_dir or xdg_state_dir()
    champ_raw = json.loads(champion_path.read_text(encoding="utf-8"))
    champ = pr.extract_metrics(champ_raw)

    # 1. Scan local Ghost conversation log for failure/correction telemetry (counts only, zero PII)
    effective_since = resolve_since_iso(since_iso, xdg_state_dir())
    convs = conv_paths if conv_paths is not None else [Path.home() / ".local/share/ghost/conversation/.conversation.jsonl"]
    events = ma.mine_conversation_failures(convs, since_iso=effective_since)
    by_kind: dict[str, int] = {}
    for e in events:
        k = str(e.get("kind") or "other")
        by_kind[k] = by_kind.get(k, 0) + 1
    live_audit = {"since_iso": effective_since, "mined_failures": len(events), "by_kind": by_kind}

    # 2. Evaluate live local ghost-agent-e2b (optionally starting/stopping omarchy-local-ai cleanly)
    local_eval: dict[str, Any] | None = None
    local_status = "skipped"
    started_by_us = False
    endpoint = base_url
    if not endpoint:
        om_url, om_running = resolve_omarchy_agent_endpoint(model)
        if om_url and om_running:
            endpoint = om_url
        elif om_url and start_if_stopped:
            endpoint = om_url

    if not skip_eval:
        if endpoint and check_health(endpoint):
            local_status = "ok"
        elif start_if_stopped:
            res = subprocess.run(["omarchy-local-ai", "start", model], capture_output=True, text=True)
            if res.returncode == 0:
                started_by_us = True
                if not endpoint:
                    endpoint, _ = resolve_omarchy_agent_endpoint(model)
                if endpoint and _wait_health(endpoint, timeout_s=90):
                    local_status = "ok"
                else:
                    local_status = "start_timeout"
            else:
                local_status = "start_failed"
        else:
            local_status = "stopped"

        try:
            if local_status == "ok" and endpoint:
                local_eval = he.run_eval(endpoint, model, out_path=None)
                ma.write_private(out_dir / "eval40_local.json", json.dumps(local_eval, indent=2) + "\n")
        finally:
            if started_by_us:
                subprocess.run(["omarchy-local-ai", "stop", model], capture_output=True, text=True)

    trigger = compute_trigger(local_eval, champ, live_audit)
    report: dict[str, Any] = {
        "timestamp": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "model": model,
        "endpoint": endpoint or "",
        "local_status": local_status,
        "local": local_eval,
        "champion": champ,
        "live_audit": live_audit,
        "trigger": trigger,
    }
    md = render_markdown(report)
    ma.write_private(out_dir / "latest_benchmark.json", json.dumps(report, indent=2) + "\n")
    ma.write_private(out_dir / "latest_benchmark.md", md)
    append_private_jsonl(
        xdg_state_dir() / "benchmark_history.jsonl",
        {
            "timestamp": report["timestamp"],
            "local_status": local_status,
            "local_ok": local_eval["total_ok"] if local_eval else None,
            "local_n": local_eval["total_n"] if local_eval else 40,
            "champion_ok": champ["total_ok"],
            "mined_failures": live_audit["mined_failures"],
            "train_recommended": trigger["train_recommended"],
            "reasons": trigger["reasons"],
        },
    )
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Weekly benchmark & local failure check for ghost-agent-e2b")
    ap.add_argument("--base-url", default=DEFAULT_BASE_URL)
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--champion", type=Path, default=pr.DEFAULT_CHAMPION)
    ap.add_argument("--out-dir", type=Path, default=None)
    ap.add_argument("--since", default="")
    ap.add_argument("--start-if-stopped", action="store_true", help="Temporarily start ghost-agent-e2b via omarchy-local-ai and stop it after eval")
    ap.add_argument("--skip-eval", action="store_true", help="Scan live failures and champion baseline without running 40-case inference")
    ap.add_argument("--advance-cursor", action="store_true", help="Advance ~/.local/state/ghost-models/agent/cursor.json to now and exit")
    args = ap.parse_args(argv)

    if args.advance_cursor:
        ts = advance_cursor(xdg_state_dir())
        print(json.dumps({"since_iso": ts}))
        return 0

    rep = run_benchmark(
        base_url=args.base_url,
        model=args.model,
        champion_path=args.champion,
        since_iso=args.since,
        out_dir=args.out_dir,
        start_if_stopped=args.start_if_stopped,
        skip_eval=args.skip_eval,
    )
    print(render_markdown(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
