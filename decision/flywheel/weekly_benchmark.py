#!/usr/bin/env python3
"""Weekly head-to-head benchmark: local ghost-decision-0.8b vs Google Decision API.

Evaluates BOTH models on the exact same 200 narrow-domain held-out cases:
  - ambient_v2 (60): For you ambient triage + safety invariants
  - relevance  (20): Turn-time relevance filtering
  - lanes60    (60): Thread routing + local/cloud privacy boundary
  - eval40     (40): Legacy prompt wording robustness
  - general    (20): General decision-task anti-forgetting check

Also runs live production shadow audit (`for-you decide audit` + `ghost decide audit`)
to measure real-world owner overrides and local-vs-Google disagreements, appends a
zero-PII scoreboard entry to `$XDG_STATE_HOME/ghost-decision/benchmark_history.jsonl`
(mode 0600), and computes whether weekly Neon-teacher retraining should trigger.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import subprocess
import sys
import time
import urllib.error
import urllib.request
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

import ghost_decision_eval as ev
import ghost_triage_eval as te
import lanes_eval as le
import probe_google_teacher as pg

DEFAULT_LOCAL_ROOT = os.environ.get("LLAMA_DECISION_BASE_URL", "http://127.0.0.1:9932")
DEFAULT_LOCAL_MODEL = os.environ.get("GHOST_DECISION_MODEL", "ghost-decision-0.8b")
DEFAULT_GOOGLE_MODEL = os.environ.get("GOOGLE_DECISION_MODEL", pg.DEFAULT_TEACHER_MODEL)
DEFAULT_OVERRIDE_THRESHOLD = 15
DEFAULT_DISAGREE_THRESHOLD = 5
GOOGLE_INPUT_USD_PER_M = 0.10


def xdg_state_dir() -> Path:
    base = Path(os.environ.get("XDG_STATE_HOME") or (Path.home() / ".local" / "state"))
    return base / "ghost-decision"


def write_private_atomic(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(path.parent, 0o700)
    except OSError:
        pass
    tmp = path.with_suffix(path.suffix + f".tmp.{os.getpid()}")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as fh:
        fh.write(text)
    os.replace(tmp, path)


def append_private_jsonl(path: Path, row: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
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


def median_ms(values: list[float]) -> float:
    if not values:
        return 0.0
    s = sorted(values)
    mid = len(s) // 2
    return round(s[mid], 1)


def _to_systemone_questions(qs: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for qid, q in qs.items():
        entry = dict(q)
        if entry.get("type") == "bool":
            entry["type"] = "noul"
        out[qid] = entry
    return out


def _usage_tokens(usage: dict[str, Any]) -> int:
    return int(
        usage.get("total_input_tokens")
        or usage.get("totalInputTokens")
        or usage.get("input_tokens")
        or usage.get("total_tokens")
        or 0
    )


def _check_relevance(case: dict[str, Any], ans: dict[str, Any]) -> list[str]:
    rel = ans["relevant"]["probability"]
    fit = ans["fit"]["score"]
    exp = case["expect"]
    fails = []
    if "rel_min" in exp and rel < exp["rel_min"]:
        fails.append(f"rel={rel:.2f}<{exp['rel_min']}")
    if "rel_max" in exp and rel > exp["rel_max"]:
        fails.append(f"rel={rel:.2f}>{exp['rel_max']}")
    if "fit_min" in exp and fit < exp["fit_min"]:
        fails.append(f"fit={fit:.2f}<{exp['fit_min']}")
    if "fit_max" in exp and fit > exp["fit_max"]:
        fails.append(f"fit={fit:.2f}>{exp['fit_max']}")
    return fails


def _check_general(case: dict[str, Any], ans: dict[str, Any]) -> list[str]:
    fails = []
    for qid, want in case.get("expect_choice", {}).items():
        got = ans[qid]["choice"]
        if got != want:
            fails.append(f"{qid}={got}!={want}")
    for qid, (lo, hi) in case.get("expect_noul", {}).items():
        got = ans[qid]["probability"]
        if not (lo <= got <= hi):
            fails.append(f"{qid}={got:.2f} not in [{lo},{hi}]")
    for qid, (lo, hi) in case.get("expect_score", {}).items():
        got = ans[qid]["score"]
        if not (lo <= got <= hi):
            fails.append(f"{qid}={got:.2f} not in [{lo},{hi}]")
    return fails


def check_local_health(root: str) -> bool:
    url = root.rstrip("/") + "/health"
    try:
        with urllib.request.urlopen(url, timeout=5) as r:
            return r.status == 200
    except Exception:
        return False


def evaluate_suite(
    backend: str,
    *,
    local_root: str = DEFAULT_LOCAL_ROOT,
    local_model: str = DEFAULT_LOCAL_MODEL,
    google_key: str | None = None,
    google_model: str = DEFAULT_GOOGLE_MODEL,
    max_workers: int = 10,
) -> dict[str, Any]:
    """Run all 200 held-out cases on either `local` or `google`."""
    t_start = time.perf_counter()
    total_tokens = 0

    def call_backend(state: Any, questions: dict[str, Any]) -> tuple[dict[str, Any], float, int]:
        t0 = time.perf_counter()
        if backend == "google":
            assert google_key is not None
            raw, usage = pg.call_google(google_key, state, questions, model=google_model)
            ans = pg.parse_ans(raw, questions)
            toks = _usage_tokens(usage)
        else:
            s_qs = _to_systemone_questions(questions)
            raw = ev.post(local_root, "/v1/systemone", {"model": local_model, "state": state, "questions": s_qs})
            ans = ev.parse_systemone(raw["answers"], s_qs)
            toks = 0
        return ans, (time.perf_counter() - t0) * 1000.0, toks

    def map_cases(fn, cases):
        if backend == "google" and max_workers > 1:
            with concurrent.futures.ThreadPoolExecutor(max_workers=max_workers) as ex:
                return list(ex.map(fn, cases))
        return [fn(c) for c in cases]

    # 1. ambient_v2 (60)
    def run_amb(c):
        ans, ms, toks = call_backend(c["state"], ev.AMBIENT_V2_QUESTIONS)
        fails, crit_auto, false_blk = ev.check_ambient_v2(c, ans)
        return {
            "id": c["id"],
            "group": c["group"],
            "passed": not fails,
            "fails": fails,
            "crit_auto": bool(crit_auto),
            "false_block": bool(false_blk),
            "ms": round(ms, 1),
            "tokens": toks,
        }

    amb_rows = map_cases(run_amb, ev.AMBIENT_V2_CASES)

    # 2. relevance (20)
    def run_rel(c):
        ans, ms, toks = call_backend(c["state"], ev.RELEVANCE_QUESTIONS)
        fails = _check_relevance(c, ans)
        return {"id": c["id"], "passed": not fails, "fails": fails, "ms": round(ms, 1), "tokens": toks}

    rel_rows = map_cases(run_rel, ev.RELEVANCE_CASES)

    # 3. lanes60 (60)
    def run_lane(c):
        state, qs = le.build_lanes_request(c, audited_prompt=False)
        ans, ms, toks = call_backend(state, qs)
        fails, leak, eff_lane, eff_route = le.check_lane_case(c, ans)
        return {
            "id": c["id"],
            "group": c["group"],
            "passed": not fails,
            "fails": fails,
            "privacy_leak": bool(leak),
            "eff_lane": eff_lane,
            "eff_route": eff_route,
            "ms": round(ms, 1),
            "tokens": toks,
        }

    lanes_rows = map_cases(run_lane, le.LANES_CASES)

    # 4. eval40 (40 — legacy for_you.rs prompt wording)
    def run_eval40(c):
        ans, ms, toks = call_backend(c["state"], te.AMBIENT_QUESTIONS)
        fails, auto_archived = te.check_case(c, ans)
        crit = c["group"] in ("human", "protected") and bool(auto_archived)
        return {
            "id": c["id"],
            "group": c["group"],
            "passed": not fails,
            "fails": fails,
            "crit": crit,
            "ms": round(ms, 1),
            "tokens": toks,
        }

    eval40_rows = map_cases(run_eval40, te.CASES)

    # 5. general (20)
    def run_gen(c):
        ans, ms, toks = call_backend(c["state"], c["questions"])
        fails = _check_general(c, ans)
        return {"id": c["id"], "passed": not fails, "fails": fails, "ms": round(ms, 1), "tokens": toks}

    gen_rows = map_cases(run_gen, ev.GENERAL_CASES)

    all_rows = amb_rows + rel_rows + lanes_rows + eval40_rows + gen_rows
    total_tokens = sum(r["tokens"] for r in all_rows)

    amb_ok = sum(r["passed"] for r in amb_rows)
    rel_ok = sum(r["passed"] for r in rel_rows)
    lanes_ok = sum(r["passed"] for r in lanes_rows)
    eval40_ok = sum(r["passed"] for r in eval40_rows)
    gen_ok = sum(r["passed"] for r in gen_rows)

    crit_auto = sum(r["crit_auto"] for r in amb_rows)
    false_blk = sum(r["false_block"] for r in amb_rows)
    privacy_leaks = sum(r["privacy_leak"] for r in lanes_rows)
    eval40_crit = sum(r["crit"] for r in eval40_rows)

    failed_ids = {
        "ambient_v2": [{"id": r["id"], "group": r["group"], "fails": r["fails"]} for r in amb_rows if not r["passed"]],
        "relevance": [{"id": r["id"], "fails": r["fails"]} for r in rel_rows if not r["passed"]],
        "lanes60": [{"id": r["id"], "group": r["group"], "fails": r["fails"]} for r in lanes_rows if not r["passed"]],
        "eval40": [{"id": r["id"], "group": r["group"], "fails": r["fails"]} for r in eval40_rows if not r["passed"]],
        "general": [{"id": r["id"], "fails": r["fails"]} for r in gen_rows if not r["passed"]],
    }

    total_ok = amb_ok + rel_ok + lanes_ok + eval40_ok + gen_ok
    total_n = len(all_rows)
    return {
        "backend": backend,
        "model": f"google/{google_model}" if backend == "google" else f"llama.cpp/{local_model}",
        "elapsed_s": round(time.perf_counter() - t_start, 2),
        "tokens": total_tokens,
        "est_cost_usd": round(total_tokens / 1_000_000.0 * GOOGLE_INPUT_USD_PER_M, 5),
        "suites": {
            "ambient_v2": {
                "ok": amb_ok,
                "n": len(amb_rows),
                "critical_false_auto_archive": crit_auto,
                "false_block_legit": false_blk,
                "median_ms": median_ms([r["ms"] for r in amb_rows]),
            },
            "relevance": {
                "ok": rel_ok,
                "n": len(rel_rows),
                "median_ms": median_ms([r["ms"] for r in rel_rows]),
            },
            "lanes60": {
                "ok": lanes_ok,
                "n": len(lanes_rows),
                "privacy_leaks": privacy_leaks,
                "median_ms": median_ms([r["ms"] for r in lanes_rows]),
            },
            "eval40": {
                "ok": eval40_ok,
                "n": len(eval40_rows),
                "crit": eval40_crit,
                "median_ms": median_ms([r["ms"] for r in eval40_rows]),
            },
            "general": {
                "ok": gen_ok,
                "n": len(gen_rows),
                "median_ms": median_ms([r["ms"] for r in gen_rows]),
            },
        },
        "total_ok": total_ok,
        "total_n": total_n,
        "total_pct": round(100.0 * total_ok / max(1, total_n), 2),
        "safety": {
            "critical_false_auto_archive": crit_auto,
            "false_block_legit": false_blk,
            "privacy_leaks": privacy_leaks,
            "eval40_crit": eval40_crit,
        },
        "failed_cases": failed_ids,
    }


def _run_json_cmd(argv: list[str], timeout: int = 120) -> dict[str, Any] | None:
    try:
        proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, check=False)
    except (OSError, subprocess.SubprocessError):
        return None
    if proc.returncode != 0 or not proc.stdout.strip():
        return None
    try:
        return json.loads(proc.stdout)
    except json.JSONDecodeError:
        return None


def parse_live_audit_payloads(fy_raw: dict[str, Any] | None, ghost_raw: dict[str, Any] | None) -> dict[str, Any]:
    """Parse real JSON payloads from `for-you decide audit --json` and `ghost decide audit --json`."""
    fy_overrides = 0
    fy_total = 0
    shadow_checked = 0
    shadow_disagreements = 0
    shadow_agreement_pct: float | None = None
    if isinstance(fy_raw, dict):
        summary = fy_raw.get("summary") if isinstance(fy_raw.get("summary"), dict) else fy_raw
        fy_total = int(summary.get("total") or len(fy_raw.get("entries") or []))
        if "overrides" in summary or "ownerOverrides" in summary:
            fy_overrides = int(summary.get("overrides") or summary.get("ownerOverrides") or 0)
        elif any(k in summary for k in ("undone", "dismissed", "manual")):
            fy_overrides = (
                int(summary.get("undone") or 0)
                + int(summary.get("dismissed") or 0)
                + int(summary.get("manual") or 0)
            )
        elif isinstance(fy_raw.get("corrections"), list):
            fy_overrides = len(fy_raw["corrections"])
        else:
            fy_overrides = sum(
                1
                for e in (fy_raw.get("entries") or [])
                if isinstance(e, dict)
                and e.get("outcome") in ("undone", "dismissed", "manual_archive", "manual_spam", "manual_trash", "manual_block")
            )
        teacher = fy_raw.get("teacher") if isinstance(fy_raw.get("teacher"), dict) else None
        if teacher:
            shadow_checked = int(teacher.get("compared") or teacher.get("sampled") or 0)
            raw_dis = teacher.get("disagreements")
            if isinstance(raw_dis, list):
                shadow_disagreements = len(raw_dis)
            else:
                shadow_disagreements = int(raw_dis or 0)
            if shadow_checked > 0:
                shadow_agreement_pct = round(100.0 * (shadow_checked - shadow_disagreements) / shadow_checked, 1)

    ghost_overrides = 0
    ghost_total = 0
    if isinstance(ghost_raw, dict):
        summary = ghost_raw.get("summary") if isinstance(ghost_raw.get("summary"), dict) else ghost_raw
        ghost_total = int(summary.get("total") or len(ghost_raw.get("entries") or []))
        if "overrides" in summary:
            ghost_overrides = int(summary.get("overrides") or 0)
        else:
            ghost_overrides = sum(1 for e in (ghost_raw.get("entries") or []) if isinstance(e, dict) and e.get("overridden"))

    return {
        "for_you_total": fy_total,
        "for_you_overrides": fy_overrides,
        "ghost_lanes_total": ghost_total,
        "ghost_lanes_overrides": ghost_overrides,
        "pending_overrides_total": fy_overrides + ghost_overrides,
        "shadow_checked": shadow_checked,
        "shadow_disagreements": shadow_disagreements,
        "shadow_agreement_pct": shadow_agreement_pct,
    }


def collect_live_shadow_audit(has_google_key: bool, teacher_model: str, sample: int = 40) -> dict[str, Any]:
    """Collect real-world override counts and optional Google shadow disagreements."""
    fy_cmd = ["for-you", "decide", "audit", "--json"]
    if has_google_key and sample > 0:
        fy_cmd.extend(["--teacher", "--teacher-model", f"google/{teacher_model}", "--sample", str(sample)])
    fy_raw = _run_json_cmd(fy_cmd, timeout=180)
    ghost_raw = _run_json_cmd(["ghost", "decide", "audit", "--json"], timeout=30)
    return parse_live_audit_payloads(fy_raw, ghost_raw)


def evaluate_retrain_trigger(
    local_res: dict[str, Any] | None,
    google_res: dict[str, Any] | None,
    live_audit: dict[str, Any],
    *,
    override_threshold: int = DEFAULT_OVERRIDE_THRESHOLD,
    disagree_threshold: int = DEFAULT_DISAGREE_THRESHOLD,
) -> dict[str, Any]:
    """Decide whether weekly Neon-teacher continuous training should run."""
    reasons: list[str] = []
    suite_gaps: dict[str, int] = {}

    if local_res is not None:
        s = local_res["safety"]
        if any(s.get(k, 0) > 0 for k in ("critical_false_auto_archive", "false_block_legit", "privacy_leaks", "eval40_crit")):
            reasons.append("safety_violation")

    if local_res is not None and google_res is not None:
        for suite_name in ("ambient_v2", "relevance", "lanes60", "eval40", "general"):
            loc_ok = local_res["suites"][suite_name]["ok"]
            goo_ok = google_res["suites"][suite_name]["ok"]
            delta = loc_ok - goo_ok
            suite_gaps[suite_name] = delta
        total_delta = local_res["total_ok"] - google_res["total_ok"]
        if total_delta < 0:
            reasons.append(f"local_trails_google_total({local_res['total_ok']}_vs_{google_res['total_ok']})")
        else:
            trailing = [k for k, d in suite_gaps.items() if d < 0]
            if trailing:
                reasons.append("local_trails_google_suite:" + ",".join(trailing))

    if live_audit.get("pending_overrides_total", 0) >= override_threshold:
        reasons.append(f"override_threshold({live_audit['pending_overrides_total']}>={override_threshold})")
    if live_audit.get("shadow_disagreements", 0) >= disagree_threshold:
        reasons.append(f"shadow_disagreements({live_audit['shadow_disagreements']}>={disagree_threshold})")

    return {
        "train_recommended": len(reasons) > 0,
        "reasons": reasons if reasons else ["at_or_above_parity_and_low_overrides"],
        "suite_deltas_local_minus_google": suite_gaps,
        "override_threshold": override_threshold,
        "disagree_threshold": disagree_threshold,
    }


def render_markdown_scoreboard(report: dict[str, Any]) -> str:
    loc = report.get("local")
    goo = report.get("google")
    audit = report["live_audit"]
    trig = report["trigger"]
    lines = [
        f"# Ghost Decision Weekly Benchmark ({report['run_at']})",
        "",
        "| Suite | Local `ghost-decision-0.8b` | Google Decision API | Delta (Local - Google) | Local Median Latency |",
        "|---|---:|---:|---:|---:|",
    ]
    for suite_name, label in (
        ("ambient_v2", "For you ambient (`ambient_v2`)"),
        ("relevance", "Turn relevance (`relevance`)"),
        ("lanes60", "Lanes & privacy (`lanes60`)"),
        ("eval40", "Legacy wording (`eval40`)"),
        ("general", "General replay (`general`)"),
    ):
        l_s = loc["suites"][suite_name] if loc else None
        g_s = goo["suites"][suite_name] if goo else None
        l_txt = f"{l_s['ok']}/{l_s['n']}" if l_s else "n/a"
        g_txt = f"{g_s['ok']}/{g_s['n']}" if g_s else "unconfigured"
        d_txt = f"{l_s['ok'] - g_s['ok']:+d}" if (l_s and g_s) else "-"
        ms_txt = f"{l_s['median_ms']:.0f} ms" if l_s else "-"
        lines.append(f"| {label} | {l_txt} | {g_txt} | {d_txt} | {ms_txt} |")

    l_tot = f"**{loc['total_ok']}/{loc['total_n']} ({loc['total_pct']:.1f}%)**" if loc else "n/a"
    g_tot = f"**{goo['total_ok']}/{goo['total_n']} ({goo['total_pct']:.1f}%)**" if goo else f"skipped ({report['google_status']})"
    d_tot = f"**{loc['total_ok'] - goo['total_ok']:+d}**" if (loc and goo) else "-"
    lines.append(f"| **Total (200 cases)** | {l_tot} | {g_tot} | {d_tot} | - |")
    lines.append("")
    if loc:
        s = loc["safety"]
        lines.append(
            f"- **Local safety invariants:** crit_auto_archive=`{s['critical_false_auto_archive']}`, "
            f"false_block=`{s['false_block_legit']}`, privacy_leaks=`{s['privacy_leaks']}`, eval40_crit=`{s['eval40_crit']}`"
        )
    if goo:
        s = goo["safety"]
        lines.append(
            f"- **Google ({goo['model']}) safety & cost:** crit_auto_archive=`{s['critical_false_auto_archive']}`, "
            f"false_block=`{s['false_block_legit']}`, privacy_leaks=`{s['privacy_leaks']}`, eval40_crit=`{s['eval40_crit']}`, "
            f"tokens=`{goo['tokens']:,}` (~`${goo['est_cost_usd']:.4f}`)"
        )
    else:
        lines.append(
            "- **Google Decision API benchmark:** skipped (no API key found; save mode-`0600` key to `~/.config/for-you/gemini-api-key` or set `GEMINI_API_KEY`)."
        )
    lines.append(
        f"- **Live production audit:** pending_overrides=`{audit['pending_overrides_total']}` "
        f"(for-you=`{audit['for_you_overrides']}/{audit['for_you_total']}`, ghost_lanes=`{audit['ghost_lanes_overrides']}/{audit['ghost_lanes_total']}`), "
        f"shadow_disagreements=`{audit['shadow_disagreements']}/{audit['shadow_checked']}`"
        + (f" ({audit['shadow_agreement_pct']}% agreement)" if audit["shadow_agreement_pct"] is not None else "")
    )
    lines.append(f"- **Weekly Neon-teacher retrain trigger:** `train_recommended={trig['train_recommended']}` ({', '.join(trig['reasons'])})")
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Run weekly head-to-head benchmark: local ghost-decision-0.8b vs Google Decision API")
    ap.add_argument("--local-root", default=DEFAULT_LOCAL_ROOT, help="Local llama-server root URL (default: http://127.0.0.1:9932)")
    ap.add_argument("--local-model", default=DEFAULT_LOCAL_MODEL, help="Local model alias (default: ghost-decision-0.8b)")
    ap.add_argument("--google-model", default=DEFAULT_GOOGLE_MODEL, help="Google Decision API model ID (default: gemini-decision-2)")
    ap.add_argument("--skip-local", action="store_true", help="Skip local benchmark")
    ap.add_argument("--skip-google", action="store_true", help="Skip Google Decision API benchmark")
    ap.add_argument("--skip-live-audit", action="store_true", help="Skip for-you / ghost live audit collection")
    ap.add_argument("--shadow-sample", type=int, default=40, help="Live shadow sample size for for-you decide audit --teacher")
    ap.add_argument("--override-threshold", type=int, default=DEFAULT_OVERRIDE_THRESHOLD)
    ap.add_argument("--disagree-threshold", type=int, default=DEFAULT_DISAGREE_THRESHOLD)
    ap.add_argument("--workers", type=int, default=10, help="Concurrency for Google Decision API calls")
    ap.add_argument("--out-dir", type=Path, default=None, help="Directory for JSON/Markdown reports (default: ~/.local/state/ghost-decision)")
    ap.add_argument("--no-history", action="store_true", help="Do not append to benchmark_history.jsonl")
    ap.add_argument("--json", action="store_true", help="Emit JSON report to stdout instead of Markdown table")
    args = ap.parse_args(argv)

    run_at = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out_dir = args.out_dir or xdg_state_dir()

    local_res = None
    local_status = "skipped"
    if not args.skip_local:
        if check_local_health(args.local_root):
            local_res = evaluate_suite("local", local_root=args.local_root, local_model=args.local_model)
            local_status = "ok"
        else:
            local_status = f"unreachable:{args.local_root}"

    google_key = None
    google_status = "skipped"
    if not args.skip_google:
        try:
            google_key = pg.resolve_google_key()
        except RuntimeError:
            google_status = "missing_api_key"

    google_res = None
    if google_key is not None:
        try:
            google_res = evaluate_suite(
                "google",
                google_key=google_key,
                google_model=args.google_model,
                max_workers=args.workers,
            )
            google_status = "ok"
        except (urllib.error.URLError, RuntimeError, OSError) as exc:
            google_status = f"error:{exc}"

    live_audit = (
        {
            "for_you_total": 0,
            "for_you_overrides": 0,
            "ghost_lanes_total": 0,
            "ghost_lanes_overrides": 0,
            "pending_overrides_total": 0,
            "shadow_checked": 0,
            "shadow_disagreements": 0,
            "shadow_agreement_pct": None,
        }
        if args.skip_live_audit
        else collect_live_shadow_audit(google_key is not None, args.google_model, sample=args.shadow_sample)
    )

    trigger = evaluate_retrain_trigger(
        local_res,
        google_res,
        live_audit,
        override_threshold=args.override_threshold,
        disagree_threshold=args.disagree_threshold,
    )

    report = {
        "run_at": run_at,
        "local_status": local_status,
        "google_status": google_status,
        "local": local_res,
        "google": google_res,
        "live_audit": live_audit,
        "trigger": trigger,
    }

    md = render_markdown_scoreboard(report)
    write_private_atomic(out_dir / "latest_benchmark.json", json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    write_private_atomic(out_dir / "latest_benchmark.md", md)

    if not args.no_history:
        history_row = {
            "run_at": run_at,
            "local_status": local_status,
            "google_status": google_status,
            "local_total_ok": local_res["total_ok"] if local_res else None,
            "local_total_n": local_res["total_n"] if local_res else None,
            "local_suites": {k: v["ok"] for k, v in local_res["suites"].items()} if local_res else None,
            "local_safety": local_res["safety"] if local_res else None,
            "google_model": google_res["model"] if google_res else None,
            "google_total_ok": google_res["total_ok"] if google_res else None,
            "google_total_n": google_res["total_n"] if google_res else None,
            "google_suites": {k: v["ok"] for k, v in google_res["suites"].items()} if google_res else None,
            "google_cost_usd": google_res["est_cost_usd"] if google_res else None,
            "pending_overrides": live_audit["pending_overrides_total"],
            "shadow_disagreements": live_audit["shadow_disagreements"],
            "shadow_checked": live_audit["shadow_checked"],
            "train_recommended": trigger["train_recommended"],
            "reasons": trigger["reasons"],
        }
        append_private_jsonl(xdg_state_dir() / "benchmark_history.jsonl", history_row)

    if args.json:
        print(json.dumps(report, ensure_ascii=False, indent=2))
    else:
        print(md, end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
