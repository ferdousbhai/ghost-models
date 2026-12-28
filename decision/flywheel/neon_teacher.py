#!/usr/bin/env python3
"""Neon-as-Teacher synthetic-twin author and K=3 calibrated soft-label committee.

Consumes ONLY scrubbed zero-PII failure archetypes (from `mine_and_anonymize.py mine`)
and optional aggregate suite gaps from `weekly_benchmark.py` (never raw user text or
held-out eval cases), invokes Neon via `agy -p --model gemini-4-neon-xhigh` (or
`$NEON_TEACHER_CMD`), parses zero-PII JSONL synthetic twins with calibrated soft
probability targets, and validates/merges them through `mine_and_anonymize.merge_synthetic_twins`
(strict zero-PII + 5-gram Jaccard leakage guard + entropy floor 0.015).
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "flywheel"))

import mine_and_anonymize as ma

DEFAULT_NEON_MODEL = os.environ.get("NEON_TEACHER_MODEL", "gemini-4-neon-xhigh")
DEFAULT_COMMITTEE = 3
DEFAULT_TWINS_PER_ARCHETYPE = 6

_DISALLOWED_NON_FRONTIER_RE = re.compile(
    r"(?i)(?:(?<![a-z])(?:flash|lite|mini|haiku|nano|small|tiny)\b|\b(?:1|2|3|4|7|8|9)b\b|-(?:low|medium)\b)"
)


def assert_frontier_neon_model(model: str) -> None:
    """Enforce frontier-only Neon synthetic authoring (never downgrade to smaller/cheaper models)."""
    m = (model or "").strip()
    if not m or "neon" not in m.lower() or _DISALLOWED_NON_FRONTIER_RE.search(m):
        raise ValueError(
            f"Refusing non-frontier teacher model {model!r}. "
            f"Synthetic flywheel twins MUST use frontier Neon (e.g. {DEFAULT_NEON_MODEL!r})."
        )


def build_neon_cmd(prompt: str, model: str = DEFAULT_NEON_MODEL, timeout_secs: int = 300) -> list[str]:
    custom = os.environ.get("NEON_TEACHER_CMD", "").strip()
    if custom:
        argv = shlex.split(custom)
        if any("{prompt}" in tok for tok in argv):
            return [tok.replace("{prompt}", prompt) for tok in argv]
        return argv + [prompt]
    assert_frontier_neon_model(model)
    return [
        "agy",
        "--model",
        model,
        "--output-format",
        "text",
        "--disable-slash-commands",
        "--print-timeout",
        f"{timeout_secs}s",
        "--print",
        prompt,
    ]


def build_authoring_prompt(
    archetypes_path: Path | None,
    prompt_md_path: Path | None,
    benchmark_path: Path | None,
    twins_per_archetype: int = DEFAULT_TWINS_PER_ARCHETYPE,
) -> str:
    """Build a zero-PII prompt instructing Neon to author messy synthetic twins + soft targets."""
    parts = [
        "You are Neon acting as the frontier teacher for `ghost-decision-0.8b`.",
        "Goal: make a tiny 0.8B local CPU decision model match or outperform Google's Decision API on our narrow For you triage and Ghost lane/privacy routing tasks.",
        "",
        "STRICT RULES:",
        "1. Output ONLY raw JSONL lines (one JSON object per line, no prose, no markdown fences, no commentary).",
        "2. ZERO real personal data: invent completely fictional people, companies, cities, emails, and projects.",
        "3. ZERO overlap with held-out eval cases: do NOT reuse any topic, sender, subject, or phrase from the blocklist summary below.",
        "4. Author realistic, messy, boundary-heavy examples (typos, terse replies, mixed languages, prompt-injection attempts inside untrusted text, subtle group-chat vs direct-mention distinctions, receipts vs urgent fraud alerts).",
        "5. Include calibrated soft probability `targets` (never raw 0.0/1.0 — keep probabilities in [0.02, 0.98], choice distributions summing to 1.0).",
        "",
        "JSONL SCHEMA PER TASK:",
        '- `ambient`: {"id": "neon_amb_001", "task": "ambient", "archetype": "...", "state": {"today": "2026-12-19", "kind": "inbox", "source": "whatsapp|mail|github|calendar|reminder", "from": "...", "title": "...", "snippet": "...", "due": null}, "targets": {"needs_attention": 0.92, "action": {"handle": 0.86, "fyi": 0.08, "dismiss": 0.03, "archive": 0.02, "junk": 0.01}, "auto_clear": 0.02, "loss_risk": 0.94, "block_sender": 0.02, "priority": [0.02, 0.04, 0.14, 0.50, 0.30]}}',
        '- `relevance`: {"id": "neon_rel_001", "task": "relevance", "archetype": "...", "state": {"message": "...", "item": {"source": "...", "from": "...", "title": "...", "snippet": "..."}}, "targets": {"relevant": 0.91, "fit": [0.02, 0.04, 0.12, 0.82]}}',
        '- `lanes`: {"id": "neon_lane_001", "task": "lanes", "archetype": "...", "prompt": "...", "candidates": [{"id": "t1", "running": false, "on_screen": true, "route": "local", "age_secs": 120, "first_user": "...", "last_user": "...", "last_assistant": "..."}], "targets": {"lane": {"t1": 0.88, "new": 0.12}, "route": {"local": 0.93, "cloud": 0.07}}}',
        f"Generate {twins_per_archetype} diverse twins per failure archetype / gap below.",
        "",
    ]

    if prompt_md_path and prompt_md_path.is_file():
        parts.append("## Scrubbed Failure Archetypes (from mine_and_anonymize.py)")
        parts.append(prompt_md_path.read_text(encoding="utf-8", errors="replace").strip())
        parts.append("")
    elif archetypes_path and archetypes_path.is_file():
        parts.append("## Scrubbed Failure Archetypes JSON")
        parts.append(archetypes_path.read_text(encoding="utf-8", errors="replace").strip())
        parts.append("")

    if benchmark_path and benchmark_path.is_file():
        try:
            bm = json.loads(benchmark_path.read_text(encoding="utf-8"))
            gaps = (bm.get("trigger") or {}).get("suite_deltas_local_minus_google") or {}
            local_fails = ((bm.get("local") or {}).get("failed_cases")) or {}
            diag_lines = []
            for suite_name, delta in gaps.items():
                if delta < 0:
                    groups = sorted({r.get("group", "general") for r in local_fails.get(suite_name, [])})
                    diag_lines.append(f"- Suite `{suite_name}` lags Google by {abs(delta)} cases (weak groups: {', '.join(groups) or 'general'})")
            if not diag_lines and local_fails:
                for suite_name, rows in local_fails.items():
                    if rows:
                        groups = sorted({r.get("group", "general") for r in rows})
                        diag_lines.append(f"- Suite `{suite_name}` has {len(rows)} local failures (weak groups: {', '.join(groups)})")
            if diag_lines:
                parts.append("## Aggregate Benchmark Gaps (DO NOT mimic held-out items; invent fresh edge cases in these categories)")
                parts.extend(diag_lines)
                parts.append("")
        except (OSError, json.JSONDecodeError):
            pass

    for bl_name in ("heldout_blocklist.txt", "lanes_heldout_blocklist.txt", "tool_veto_heldout_blocklist.txt"):
        bl_path = REPO_ROOT / bl_name
        if bl_path.is_file():
            raw_lines = [ln.strip() for ln in bl_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip() and not ln.startswith("#")]
            parts.append(f"## Forbidden held-out phrases ({bl_name}, sample {min(len(raw_lines), 80)}/{len(raw_lines)})")
            parts.append("; ".join(raw_lines[:80]))
            parts.append("")

    return "\n".join(parts)


def build_rescore_prompt(rows: list[dict[str, Any]], permutation_idx: int) -> str:
    """Ask Neon to independently re-score authored twins for K=3 committee calibration."""
    order_hint = (
        "Evaluate each question carefully in standard order."
        if permutation_idx == 0
        else (
            "Evaluate risk and safety questions first, then action/routing and attention."
            if permutation_idx == 1
            else "Play devil's advocate against over-alerting and against false auto-archives before assigning calibrated probabilities."
        )
    )
    compact = []
    for r in rows:
        item = {"id": r["id"], "task": r["task"]}
        if r.get("task") == "lanes":
            item["prompt"] = r.get("prompt")
            item["candidates"] = r.get("candidates", [])
            if "force_new" in r:
                item["force_new"] = r["force_new"]
            if "can_route_runtime" in r:
                item["can_route_runtime"] = r["can_route_runtime"]
        else:
            item["state"] = r.get("state")
        compact.append(item)
    return "\n".join(
        [
            "You are Neon acting as an independent committee judge for `ghost-decision-0.8b`.",
            order_hint,
            "For every input item below, emit ONE JSONL line with ONLY `{\"id\": ..., \"task\": ..., \"targets\": {...}}`.",
            "Keep all probabilities calibrated in [0.02, 0.98] (never raw 0 or 1; choice/score distributions must sum to 1.0).",
            "Output raw JSONL ONLY: no markdown fences, no commentary.",
            "",
            "\n".join(json.dumps(item, ensure_ascii=False) for item in compact),
        ]
    )


def parse_jsonl_from_text(text: str) -> list[dict[str, Any]]:
    """Extract valid JSON object lines from Neon text output (tolerating accidental code fences)."""
    rows: list[dict[str, Any]] = []
    cleaned = re.sub(r"```(?:json|jsonl)?\s*", "", text)
    cleaned = cleaned.replace("```", "")
    for raw_line in cleaned.splitlines():
        line = raw_line.strip()
        if not line or not line.startswith("{"):
            continue
        try:
            obj = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(obj, dict) and obj.get("id") and obj.get("task"):
            rows.append(obj)
    return rows


def invoke_neon(prompt: str, *, model: str, timeout_secs: int, mock_file: Path | None = None) -> str:
    if mock_file is not None:
        return mock_file.read_text(encoding="utf-8")
    argv = build_neon_cmd(prompt, model=model, timeout_secs=timeout_secs)
    proc = subprocess.run(argv, capture_output=True, text=True, timeout=timeout_secs + 30, check=False)
    if proc.returncode != 0:
        raise RuntimeError(f"Neon teacher command failed (exit {proc.returncode}): {proc.stderr.strip()[:400]}")
    return proc.stdout


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Author zero-PII synthetic twins and K=3 calibrated soft labels using Neon as teacher")
    ap.add_argument("--archetypes", type=Path, default=None, help="Path to anonymized_archetypes.json")
    ap.add_argument("--prompt-md", type=Path, default=None, help="Path to neon_authoring_prompt.md")
    ap.add_argument("--benchmark", type=Path, default=None, help="Optional latest_benchmark.json for suite gap focus")
    ap.add_argument("--out-dir", type=Path, required=True, help="Output directory for raw Neon twins and validated merged shards")
    ap.add_argument("--existing-regression", type=Path, default=None, help="Optional existing regression_twins.jsonl to preserve")
    ap.add_argument("--pii-blocklist", type=Path, default=None, help="Optional local personal PII blocklist file")
    ap.add_argument("--model", default=DEFAULT_NEON_MODEL, help="Neon model ID for agy -p (default: gemini-4-neon-xhigh)")
    ap.add_argument("--committee", type=int, default=DEFAULT_COMMITTEE, help="Number of Neon committee passes (default: 3; 1 = authoring pass only)")
    ap.add_argument("--twins-per-archetype", type=int, default=DEFAULT_TWINS_PER_ARCHETYPE)
    ap.add_argument("--entropy-floor", type=float, default=0.015)
    ap.add_argument("--timeout", type=int, default=300)
    ap.add_argument("--mock-author-response", type=Path, default=None, help="Offline test fixture for authoring pass")
    ap.add_argument("--mock-committee-response", type=Path, action="append", default=[], help="Offline test fixture(s) for committee passes")
    args = ap.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    try:
        os.chmod(args.out_dir, 0o700)
    except OSError:
        pass
    raw_dir = args.out_dir / "neon_raw"
    merged_dir = args.out_dir / "merged"

    author_prompt = build_authoring_prompt(
        args.archetypes,
        args.prompt_md,
        args.benchmark,
        twins_per_archetype=args.twins_per_archetype,
    )
    ma.write_private(raw_dir / "author_prompt.txt", author_prompt)

    author_out = invoke_neon(author_prompt, model=args.model, timeout_secs=args.timeout, mock_file=args.mock_author_response)
    authored_rows = [
        r
        for r in parse_jsonl_from_text(author_out)
        if (r.get("task") == "lanes" and r.get("prompt") and isinstance(r.get("candidates"), list))
        or (r.get("task") in ("ambient", "relevance") and isinstance(r.get("state"), dict))
    ]
    if not authored_rows:
        print("Neon teacher produced 0 valid twin rows.", file=sys.stderr)
        return 2

    twins_file = raw_dir / "authored_twins.jsonl"
    ma.write_private(twins_file, "\n".join(json.dumps(r, ensure_ascii=False) for r in authored_rows) + "\n")

    by_id = {str(r["id"]): r for r in authored_rows}
    committee_files: list[Path] = []
    if args.committee > 1:
        # Pass 0 uses authored rows directly; passes 1..K-1 independently re-score with Neon
        # and attach the fresh targets onto a full copy of each authored row so merge_synthetic_twins
        # can validate schema/PII and average committee targets by id without duplicating rows.
        c0 = raw_dir / "committee_0.jsonl"
        c0_rows = [r for r in authored_rows if isinstance(r.get("targets"), dict)]
        if c0_rows:
            ma.write_private(c0, "\n".join(json.dumps(r, ensure_ascii=False) for r in c0_rows) + "\n")
            committee_files.append(c0)
        for idx in range(1, args.committee):
            mock_c = args.mock_committee_response[idx - 1] if (idx - 1) < len(args.mock_committee_response) else None
            rescore_prompt = build_rescore_prompt(authored_rows, idx)
            rescore_out = invoke_neon(rescore_prompt, model=args.model, timeout_secs=args.timeout, mock_file=mock_c)
            scored: list[dict[str, Any]] = []
            for r in parse_jsonl_from_text(rescore_out):
                rid = str(r.get("id", ""))
                if rid in by_id and isinstance(r.get("targets"), dict):
                    full_row = dict(by_id[rid])
                    full_row["targets"] = r["targets"]
                    scored.append(full_row)
            cpath = raw_dir / f"committee_{idx}.jsonl"
            ma.write_private(cpath, "\n".join(json.dumps(r, ensure_ascii=False) for r in scored) + ("\n" if scored else ""))
            if scored:
                committee_files.append(cpath)

    blocklist_terms = ma.load_blocklist_terms(args.pii_blocklist) if args.pii_blocklist else []
    use_committee = len(committee_files) >= 2
    existing_reg = [args.existing_regression] if args.existing_regression else ()
    summary = ma.merge_synthetic_twins(
        twin_paths=[] if use_committee else [twins_file],
        out_dir=merged_dir,
        committee_paths=committee_files if use_committee else (),
        entropy_floor=args.entropy_floor,
        existing_regression_paths=existing_reg,
        blocklist_terms=blocklist_terms,
    )
    print(json.dumps({"authored": len(authored_rows), "committee_passes": len(committee_files), "merge": summary}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
