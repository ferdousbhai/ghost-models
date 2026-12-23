#!/usr/bin/env python3
"""Flywheel miner, deterministic PII scrubber, zero-overlap guard, and Neon twin merger for ghost-agent.

Subcommands:
  mine         Ingest local Ghost conversation log (`~/.local/share/ghost/conversation/.conversation.jsonl`)
               and optional `eval40` failure report, extract only failed tool calls, retry loops,
               turn errors, and owner corrections, scrub ALL PII deterministically, group failure
               archetypes, and emit a zero-PII Neon authoring bundle (`anonymized_archetypes.json` +
               `neon_authoring_prompt.md`, mode 0600).
  merge-twins  Validate Neon-authored 3-tool ChatML synthetic twins (schema, strict zero-PII,
               5-gram Jaccard < 0.40 zero-overlap against all 40 held-out cases, blocklist,
               and existing regressions), deduplicate, and split deterministically 80% train
               (`train_twins.jsonl`) / 20% growing regression (`regression_twins.jsonl`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import author_neon_dataset as ands
import heldout_eval as he
import schema as sc

# ---------------------------------------------------------------------------
# 1. Deterministic PII scrubbing
# ---------------------------------------------------------------------------
SECRET_PATTERNS = [
    re.compile(r"\bAIza[0-9A-Za-z_-]{20,}\b"),
    re.compile(r"\b(?:ghp|gho|ghu|ghs|ghr)_[0-9A-Za-z]{20,}\b"),
    re.compile(r"\bsk-(?:proj-|ant-)?[0-9A-Za-z_-]{16,}\b"),
    re.compile(r"\bxox[bpars]-[0-9A-Za-z-]{10,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"(?i)\bBearer\s+[0-9A-Za-z._~+/=-]{16,}"),
]
HOME_PATH_RE = re.compile(r"(?:/(?:home|Users)/[A-Za-z0-9._-]+(?:/[^\s\"'<>|]+)?|[A-Za-z]:\\Users\\[^\s\"'<>|]+)")
SSN_RE = re.compile(r"\b\d{3}-\d{2}-\d{4}\b")
ACCOUNT_RE = re.compile(r"(?<!\d)(?:\d[ -]?){13,19}(?!\d)")
EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
PHONE_RE = re.compile(r"(?<!\w)(?:\+\d{7,15}|(?:\+?\d{1,3}[\s.-]?)?(?:\(\d{2,4}\)|\d{3})[\s.-]\d{3}[\s.-]\d{4})(?!\w)")
ORDER_ID_RE = re.compile(r"\bW\d{9,12}\b")
LONG_NUM_ID_RE = re.compile(r"\b\d{9,12}\b")
IPV4_RE = re.compile(r"\b(?:(?:25[0-5]|2[0-4]\d|1?\d?\d)\.){3}(?:25[0-5]|2[0-4]\d|1?\d?\d)\b")
URL_SECRET_RE = re.compile(r"(?i)([?&](?:token|key|api_key|secret|sig|auth|password|code)=)[^&\s\"']+")
OTP_RE = re.compile(r"(?i)\b((?:code|otp|pin|passcode|verification)\s*(?:is|:|#)?\s*)(\d{4,8})\b")

CORRECTION_RE = re.compile(
    r"(?i)\b(?:no[,. ]|that'?s wrong|wrong |you missed|didn'?t ask|do not |don'?t |"
    r"actually[, ]|instead[, ]|never send|don'?t send|stop |not what i|hallucinat|"
    r"you forgot|why did you|that failed|still broken|doesn'?t work)\b"
)
TOOL_ERROR_OUTPUT_RE = re.compile(
    r"(?i)(?:command not found|unexpected argument|unknown flag|no such file|"
    r"permission denied|connection refused|matched \d+ occurrences|traceback \(most recent|"
    r"error:|fatal:|exit status [1-9])"
)
PROBE_TEXT_RE = re.compile(r"(?i)(?:/tmp/ghost-(?:canary|acp|tools|multi)|reply with exactly ok|echo probe_ok)")


class PiiScrubber:
    """Deterministic, consistent-within-run PII redactor."""

    def __init__(self, blocklist_terms: list[str] | tuple[str, ...] = ()):
        self._emails: dict[str, str] = {}
        self._phones: dict[str, str] = {}
        self._ips: dict[str, str] = {}
        self._blocklist = sorted(
            [t.strip() for t in blocklist_terms if t and len(t.strip()) >= 2],
            key=len,
            reverse=True,
        )

    def _tag(self, table: dict[str, str], prefix: str, val: str) -> str:
        key = val.lower()
        if key not in table:
            table[key] = f"<{prefix}_{len(table) + 1}>"
        return table[key]

    def scrub_text(self, text: str) -> str:
        if not isinstance(text, str) or not text:
            return text
        s = text
        for pat in SECRET_PATTERNS:
            s = pat.sub("<SECRET>", s)
        s = URL_SECRET_RE.sub(r"\1<SECRET>", s)
        s = HOME_PATH_RE.sub("<HOME_PATH>", s)
        s = SSN_RE.sub("<SSN>", s)
        s = EMAIL_RE.sub(lambda m: self._tag(self._emails, "EMAIL", m.group(0)), s)
        s = PHONE_RE.sub(lambda m: self._tag(self._phones, "PHONE", m.group(0)), s)
        s = ORDER_ID_RE.sub("<ORDER_ID>", s)
        s = ACCOUNT_RE.sub("<ACCOUNT_NUM>", s)
        s = LONG_NUM_ID_RE.sub("<NUM_ID>", s)
        s = IPV4_RE.sub(lambda m: self._tag(self._ips, "IP", m.group(0)), s)
        s = OTP_RE.sub(r"\1<OTP_CODE>", s)
        for term in self._blocklist:
            s = re.sub(re.escape(term), "<REDACTED>", s, flags=re.IGNORECASE)
        return s


def load_blocklist_terms(path: Path | str | None) -> list[str]:
    if not path:
        return []
    p = Path(path)
    if not p.exists():
        raise RuntimeError(f"PII blocklist not found: {p}")
    return [ln.strip() for ln in p.read_text(encoding="utf-8").splitlines() if ln.strip() and not ln.strip().startswith("#")]


def write_private(path: Path, text: str) -> None:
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


# ---------------------------------------------------------------------------
# 2. Local Ghost conversation failure & correction miner
# ---------------------------------------------------------------------------
def _extract_tool_parts(entry: dict[str, Any]) -> list[dict[str, Any]]:
    content = entry.get("content")
    if not isinstance(content, list):
        return []
    return [p for p in content if isinstance(p, dict) and p.get("type") == "toolCall"]


def _extract_assistant_text(entry: dict[str, Any]) -> str:
    content = entry.get("content")
    if isinstance(content, list):
        parts = [str(p.get("text") or "") for p in content if isinstance(p, dict) and p.get("type") == "text"]
        return "\n".join(p for p in parts if p).strip()
    return str(entry.get("text") or "").strip()


def _cli_family(cmd: str) -> str:
    tokens = cmd.strip().split()
    if not tokens:
        return "bash"
    head = Path(tokens[0]).name
    known = {"for-you", "icloud", "cloudmail", "hey", "gwscli", "wacli", "tgcli", "sigcli", "recall", "lastbook", "omarchy", "gh", "git", "systemctl", "rg", "fd", "sed", "cat"}
    return head if head in known else "shell"


def mine_conversation_failures(
    conv_paths: list[Path],
    *,
    since_iso: str = "",
    scrubber: PiiScrubber | None = None,
    max_events: int = 80,
) -> list[dict[str, Any]]:
    """Extract scrubbed failure signals from Ghost `.conversation.jsonl` files."""
    scrubber = scrubber or PiiScrubber()
    events: list[dict[str, Any]] = []

    for conv_path in conv_paths:
        if not conv_path.is_file():
            continue
        entries: list[dict[str, Any]] = []
        for ln in conv_path.read_text(encoding="utf-8", errors="replace").splitlines():
            ln = ln.strip()
            if not ln:
                continue
            try:
                obj = json.loads(ln)
            except json.JSONDecodeError:
                continue
            if not isinstance(obj, dict):
                continue
            at = str(obj.get("at") or "")
            if since_iso and at and at <= since_iso:
                continue
            entries.append(obj)

        by_lane: dict[str, list[dict[str, Any]]] = defaultdict(list)
        for obj in entries:
            lane = str(obj.get("lane") or "default")
            by_lane[lane].append(obj)

        for lane, seq in by_lane.items():
            last_user = ""
            last_assistant_summary = ""
            last_assistant_tools: list[str] = []
            for obj in seq:
                etype = str(obj.get("type") or "")
                if etype == "user":
                    utext = str(obj.get("text") or "").strip()
                    if not utext or PROBE_TEXT_RE.search(utext) or utext.startswith("<ghost-instructions>"):
                        last_user = ""
                        continue
                    if last_assistant_summary and len(utext) <= 450 and CORRECTION_RE.search(utext):
                        events.append(
                            {
                                "kind": "user_correction",
                                "track_hint": "error_recovery_and_cli" if last_assistant_tools else "grounded_uncertainty",
                                "tools": last_assistant_tools[:4],
                                "user_ask": scrubber.scrub_text(last_user[:240]),
                                "assistant_excerpt": scrubber.scrub_text(last_assistant_summary[:240]),
                                "correction": scrubber.scrub_text(utext[:280]),
                            }
                        )
                    last_user = utext
                    last_assistant_summary = ""
                    last_assistant_tools = []
                elif etype == "assistant":
                    if not last_user:
                        continue
                    err = str(obj.get("error") or "").strip()
                    tcs = _extract_tool_parts(obj)
                    atext = _extract_assistant_text(obj)
                    last_assistant_summary = atext
                    last_assistant_tools = [str(tc.get("name") or "") for tc in tcs]

                    if err:
                        events.append(
                            {
                                "kind": "turn_error",
                                "track_hint": "error_recovery_and_cli",
                                "tools": last_assistant_tools[:4],
                                "user_ask": scrubber.scrub_text(last_user[:240]),
                                "error": scrubber.scrub_text(err[:240]),
                            }
                        )

                    seen_cmds: set[str] = set()
                    for tc in tcs:
                        name = str(tc.get("name") or "")
                        args = tc.get("arguments") if isinstance(tc.get("arguments"), dict) else {}
                        cmd = str(args.get("command") or "")
                        out = str(tc.get("output") or "")
                        failed = bool(tc.get("failed")) or bool(TOOL_ERROR_OUTPUT_RE.search(out[:600]))
                        sig = f"{name}:{cmd.strip()}"
                        if cmd and sig in seen_cmds:
                            events.append(
                                {
                                    "kind": "retry_loop",
                                    "track_hint": "error_recovery_and_cli",
                                    "cli": _cli_family(cmd),
                                    "tool": name,
                                    "user_ask": scrubber.scrub_text(last_user[:220]),
                                    "command": scrubber.scrub_text(cmd[:180]),
                                }
                            )
                        seen_cmds.add(sig)
                        if failed:
                            events.append(
                                {
                                    "kind": "tool_error",
                                    "track_hint": "files_notes_code" if name == "edit_file" else "error_recovery_and_cli",
                                    "cli": _cli_family(cmd) if name == "bash" else name,
                                    "tool": name,
                                    "user_ask": scrubber.scrub_text(last_user[:220]),
                                    "command": scrubber.scrub_text(cmd[:180]),
                                    "error_excerpt": scrubber.scrub_text(out[:240]),
                                }
                            )

    return events[-max_events:]


def mine_eval_gaps(eval_report_path: Path | None) -> list[dict[str, Any]]:
    """Extract aggregate failure archetypes from an eval40 report without copying held-out prompt text."""
    if not eval_report_path or not eval_report_path.is_file():
        return []
    data = json.loads(eval_report_path.read_text(encoding="utf-8"))
    rows = data.get("rows") or []
    gaps: list[dict[str, Any]] = []
    for r in rows:
        if r.get("passed"):
            continue
        # Strip concrete test strings from fail codes so zero held-out wording leaks to teacher
        fail_kinds = sorted({str(f).split(":", 1)[0] for f in (r.get("fails") or [])})
        gaps.append(
            {
                "kind": "eval_gap",
                "track": str(r.get("track") or "general"),
                "fail_kinds": fail_kinds,
            }
        )
    return gaps


def group_archetypes(events: list[dict[str, Any]], eval_gaps: list[dict[str, Any]]) -> dict[str, Any]:
    buckets: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for ev in events:
        key = f"{ev['kind']}:{ev.get('cli') or ev.get('track_hint') or 'general'}"
        buckets[key].append(ev)
    for g in eval_gaps:
        fk = "+".join(g.get("fail_kinds") or ["mismatch"])
        key = f"eval_gap:{g['track']}:{fk}"
        buckets[key].append(g)

    archetypes = []
    for key, items in sorted(buckets.items(), key=lambda kv: (-len(kv[1]), kv[0])):
        archetypes.append(
            {
                "archetype": key,
                "count": len(items),
                "track_hint": items[0].get("track_hint") or items[0].get("track") or "error_recovery_and_cli",
                "samples": items[:3],
            }
        )
    return {
        "total_conversation_events": len(events),
        "total_eval_gaps": len(eval_gaps),
        "archetypes": archetypes,
    }


def render_neon_authoring_prompt(summary: dict[str, Any], *, twins_per_archetype: int = 6) -> str:
    lines = [
        "# Ghost Agent Flywheel — Zero-PII Neon Authoring Brief",
        "",
        f"Author **{twins_per_archetype} diverse, zero-PII 3-tool ChatML synthetic twins** per archetype below.",
        "Use ONLY Ghost's exact 3 tools (`bash`, `edit_file`, `ask_question`).",
        "Use ONLY fictional names, companies, projects, `*.example` / `*.test` emails, and `~/` paths.",
        "NEVER copy `<EMAIL_*>`, `<HOME_PATH>`, `<REDACTED>` placeholders or mimic any held-out eval prompt.",
        "",
        f"- Scrubbed local failure/correction signals: `{summary['total_conversation_events']}`",
        f"- Aggregate held-out eval gaps: `{summary['total_eval_gaps']}`",
        "",
        "## Failure Archetypes",
    ]
    for a in summary.get("archetypes") or []:
        lines.append(f"### `{a['archetype']}` (count={a['count']}, target track=`{a['track_hint']}`)")
        for s in a.get("samples") or []:
            compact = {k: v for k, v in s.items() if v}
            lines.append(f"- {json.dumps(compact, ensure_ascii=False)}")
        lines.append("")
    return "\n".join(lines).strip() + "\n"


# ---------------------------------------------------------------------------
# 3. Combined 5-gram zero-overlap guard + 80/20 train/regression twin merger
# ---------------------------------------------------------------------------
class CombinedHeldoutGuard:
    """Blocks 5-gram overlap against all 40 held-out cases, blocklist, and existing regression twins."""

    def __init__(self, extra_regression_paths: list[Path] | tuple[Path, ...] = (), thresh: float = 0.40):
        self.thresh = thresh
        self.heldout_idx = ands.build_heldout_ngrams()
        self.extra_idx: list[tuple[str, set[tuple[str, ...]]]] = []
        bl = ROOT / "heldout_blocklist.txt"
        if bl.is_file():
            for i, ln in enumerate(bl.read_text(encoding="utf-8").splitlines(), 1):
                ln = ln.strip()
                if not ln or ln.startswith("#"):
                    continue
                ng = sc.ngrams(ln, 5)
                if len(ng) >= 3:
                    self.extra_idx.append((f"blocklist:{i}", ng))
        for raw_p in extra_regression_paths:
            p = Path(raw_p)
            if not p.is_file():
                continue
            for i, ln in enumerate(p.read_text(encoding="utf-8").splitlines(), 1):
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    row = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                ng = sc.ngrams(sc.row_plain_text(row), 5)
                if len(ng) >= 3:
                    self.extra_idx.append((f"{p.name}:{i}", ng))

    def check(self, row: dict[str, Any]) -> str | None:
        ov = ands.check_heldout_overlap(row, self.heldout_idx, thresh=self.thresh)
        if ov:
            return ov
        ng = sc.ngrams(sc.row_plain_text(row), 5)
        if len(ng) < 3:
            return None
        for tag, hng in self.extra_idx:
            if sc.jaccard(ng, hng) >= self.thresh:
                return f"overlap:{tag}"
        return None


def merge_synthetic_twins(
    twin_paths: list[Path],
    out_dir: Path,
    *,
    blocklist_terms: list[str] | tuple[str, ...] = (),
    existing_regression_path: Path | None = None,
    reg_frac: float = 0.20,
    overlap_thresh: float = 0.40,
) -> dict[str, Any]:
    """Validate Neon 3-tool twins, enforce zero-PII + 5-gram zero-overlap, and split 80% train / 20% regression."""
    existing_reg_rows: list[dict[str, Any]] = []
    existing_hashes: set[str] = set()
    extra_paths = [existing_regression_path] if existing_regression_path and existing_regression_path.is_file() else []
    if extra_paths:
        for ln in extra_paths[0].read_text(encoding="utf-8").splitlines():
            if not ln.strip():
                continue
            try:
                r = json.loads(ln)
                existing_reg_rows.append(r)
                existing_hashes.add(hashlib.sha256(sc.row_plain_text(r).encode()).hexdigest())
            except json.JSONDecodeError:
                continue

    guard = CombinedHeldoutGuard(extra_regression_paths=extra_paths, thresh=overlap_thresh)
    dropped = Counter()
    kept: list[dict[str, Any]] = []
    seen_hashes = set(existing_hashes)

    for tp in twin_paths:
        if not tp.is_file():
            continue
        for ln in tp.read_text(encoding="utf-8").splitlines():
            ln = ln.strip()
            if not ln or not ln.startswith("{"):
                continue
            try:
                raw_row = json.loads(ln)
            except json.JSONDecodeError:
                dropped["json_err"] += 1
                continue
            row = sc.canonicalize_tool_calls(raw_row)
            issues = sc.validate_chatml_row(row, blocklist_terms=blocklist_terms)
            if issues:
                dropped[issues[0]] += 1
                continue
            ov = guard.check(row)
            if ov:
                dropped[ov] += 1
                continue
            h = hashlib.sha256(sc.row_plain_text(row).encode()).hexdigest()
            if h in seen_hashes:
                dropped["duplicate"] += 1
                continue
            seen_hashes.add(h)
            kept.append(row)

    # Deterministic 80/20 split by content hash so train & regression stay disjoint
    train_twins: list[dict[str, Any]] = []
    new_reg_twins: list[dict[str, Any]] = []
    for row in kept:
        h = int(hashlib.sha256(str(row["id"]).encode()).hexdigest()[:8], 16) % 100
        if len(kept) >= 5 and h < int(round(reg_frac * 100)):
            new_reg_twins.append(row)
        else:
            train_twins.append(row)

    all_reg = existing_reg_rows + new_reg_twins
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "train_twins.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in train_twins) + ("\n" if train_twins else ""),
        encoding="utf-8",
    )
    (out_dir / "regression_twins.jsonl").write_text(
        "\n".join(json.dumps(r, ensure_ascii=False) for r in all_reg) + ("\n" if all_reg else ""),
        encoding="utf-8",
    )
    report = {
        "kept_total": len(kept),
        "train_twins": len(train_twins),
        "new_regression_twins": len(new_reg_twins),
        "total_regression_twins": len(all_reg),
        "dropped": dict(dropped),
    }
    (out_dir / "merge_report.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Ghost Agent flywheel miner, PII scrubber, and Neon twin merger")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_mine = sub.add_parser("mine", help="Mine local Ghost conversation failures + eval gaps into a zero-PII Neon brief")
    p_mine.add_argument(
        "--conversation",
        action="append",
        default=[],
        type=Path,
        help="Path(s) to Ghost .conversation.jsonl (defaults to ~/.local/share/ghost/conversation/.conversation.jsonl)",
    )
    p_mine.add_argument("--eval-report", type=Path, default=None, help="Optional eval40 JSON report")
    p_mine.add_argument("--since", default="", help="Optional ISO timestamp cutoff")
    p_mine.add_argument("--pii-blocklist", type=Path, default=None)
    p_mine.add_argument("--twins-per-archetype", type=int, default=6)
    p_mine.add_argument("--out-dir", type=Path, required=True)

    p_merge = sub.add_parser("merge-twins", help="Validate zero-PII/zero-overlap Neon twins and split 80/20 train/regression")
    p_merge.add_argument("--twins", nargs="+", type=Path, required=True)
    p_merge.add_argument("--out-dir", type=Path, required=True)
    p_merge.add_argument("--pii-blocklist", type=Path, default=None)
    p_merge.add_argument("--existing-regression", type=Path, default=None)
    p_merge.add_argument("--reg-frac", type=float, default=0.20)

    args = ap.parse_args(argv)
    if args.cmd == "mine":
        convs = args.conversation or [Path.home() / ".local/share/ghost/conversation/.conversation.jsonl"]
        terms = load_blocklist_terms(args.pii_blocklist)
        scrubber = PiiScrubber(terms)
        events = mine_conversation_failures(convs, since_iso=args.since, scrubber=scrubber)
        gaps = mine_eval_gaps(args.eval_report)
        summary = group_archetypes(events, gaps)
        prompt_md = render_neon_authoring_prompt(summary, twins_per_archetype=args.twins_per_archetype)
        write_private(args.out_dir / "anonymized_archetypes.json", json.dumps(summary, indent=2) + "\n")
        write_private(args.out_dir / "neon_authoring_prompt.md", prompt_md)
        print(json.dumps({"events": len(events), "eval_gaps": len(gaps), "archetypes": len(summary["archetypes"])}, indent=2))
    else:
        terms = load_blocklist_terms(args.pii_blocklist)
        report = merge_synthetic_twins(
            args.twins,
            args.out_dir,
            blocklist_terms=terms,
            existing_regression_path=args.existing_regression,
            reg_frac=args.reg_frac,
        )
        print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
