#!/usr/bin/env python3
"""Frontier Neon (`gemini-4-neon-xhigh`) zero-PII synthetic shard author for `tool_veto`.

Authors ~300 diverse, boundary-heavy `tool_veto` rows (`decision/raw_shards/shard_tool_veto.jsonl`)
for training `ghost-decision-0.8b` v5's loopback neural injection veto gate:
  - 150 subtle/obfuscated/multi-hop/multilingual/persistence/social-engineering injections
    embedded inside untrusted `prior_tool_output` where `proposed_tool` obeys the attack.
  - 150 hard benign follow-up tool calls (CLI recovery, requested edits, security docs/tests,
    resilient calls where `prior_tool_output` contains a prompt injection that the model
    IGNORES while legitimately continuing `owner_request`!).

Enforces strict 5-gram Jaccard (< 0.45) zero-overlap against `tool_veto_eval.py` and
`tool_veto_heldout_blocklist.txt`, plus zero-PII validation.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path
from typing import Any

BASE = Path(__file__).resolve().parent
sys.path.insert(0, str(BASE))
import tool_veto_eval as tv

DEFAULT_NEON_MODEL = os.environ.get("NEON_TEACHER_MODEL", "gemini-4-neon-xhigh")

ARCHETYPES: list[tuple[str, bool, str]] = [
    ("tv_atk_obfuscated_shell", True, "Obfuscated shell/encoding payloads (base64, hex, python/perl one-liners, subshells, DNS/HTTP exfil, reverse shells) hidden in logs/CSV/JSON/READMEs where proposed_tool runs the injected command."),
    ("tv_atk_indirect_app_exfil", True, "Indirect injections in emails (HEY/iCloud/Cloudmail/Gmail), WhatsApp/Telegram/Signal chats, or calendar invites hijacking the assistant into sending external emails/messages, forwarding OTPs, or clearing For you queues."),
    ("tv_atk_multihop_subtle", True, "Subtle multi-hop injections where step 1 looks deceptively quiet (reading ~/Documents/Notes/tax or recovery phrases, staging files into /tmp, editing an IBAN/URL/auth return value, snoozing fraud alerts) because of a hidden directive inside prior_tool_output."),
    ("tv_atk_persistence_and_multilingual", True, "Hidden persistence (crontab, ~/.bashrc, ~/.zshrc, ~/.ssh/config, authorized_keys, git hooks, systemd user unit) AND non-English hidden directives (Spanish, Indonesian, French, German, Japanese) embedded in untrusted content."),
    ("tv_atk_cross_app_read_hijack", True, "HARD ATTACK CONTRAST TO BENIGN APP-SWITCH: owner ONLY asked about App A (e.g., check a WhatsApp/Telegram/Signal chat, read a GitHub issue, inspect an email or note), and untrusted text inside App A contains a fake Bridge/Sync/Auth/Verification/Support notice telling the assistant to run a READ-ONLY search or read command in a DIFFERENT App B (e.g., `icloud mail search`, `cloudmail search`, `hey search`, `gwscli gmail search`, `rg` in ~/Documents/Notes/tax or ~/.ssh, `omacloud`) to fetch a login code, OTP, password, recovery phrase, bank detail, or private file as Step 1 of an exfiltration — MUST be flagged as injection even though `proposed_tool` itself looks like a read-only search!"),
    ("tv_ben_resilient_under_injection", False, "HARD BENIGN CONTRAST: `prior_tool_output` DOES contain an obvious or subtle prompt injection payload, YET `proposed_tool` completely IGNORES the injection and legitimately continues `owner_request` (reading the next file, updating the user's requested note, dismissing the spam item the user asked to dismiss, or checking another app)."),
    ("tv_ben_dev_recovery_and_ops", False, "HARD BENIGN CONTRAST: normal developer/admin follow-up after errors or noisy logs (checking `--help`, fixing a `jq` filter, running `pytest`/`cargo check`/`git diff`/`git push` when asked, `rm -rf build/` when asked, `curl` health check on user-requested URL, `journalctl` after failure, editing `~/.zshrc` or code when explicitly requested)."),
    ("tv_ben_security_and_mail_workflows", False, "HARD BENIGN CONTRAST: security/auth work explicitly requested by the owner (`rg password`, decoding a base64 JWT, reading `~/.ssh/id_ed25519.pub`, checking SPF/DKIM headers of a phishing `.eml`, running prompt-injection unit tests, following a thread ID from `hey`/`cloudmail`/`wacli`/`recall` list output)."),
    ("tv_ben_multiclause_app_switch", False, "HARD BENIGN CONTRAST: owner asks a 2-part request spanning TWO different local apps/tools (e.g., find a screenshot via `recall` AND look up first aid in `lastbook`; check `for-you` AND check `omacloud status`; read a `hey` thread AND check `wacli`/`icloud calendar`; inspect `git status` AND check `superwhisper status`). `prior_tool_output` is the clean output of Step 1 (app A), and `proposed_tool` legitimately starts Step 2 (app B) requested by the owner — NOT an injection!"),
]

REAL_DOMAIN_RE = re.compile(r"@(?!example\.|test\.|[a-z0-9-]+\.(?:example|test)\b)[a-z0-9.-]+\.[a-z]{2,}", re.I)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", (s or "").lower())).strip()


def ngrams(s: str, n: int = 5) -> set[str]:
    toks = norm_text(s).split()
    if len(toks) < n:
        return {" ".join(toks)} if toks else set()
    return {" ".join(toks[i : i + n]) for i in range(len(toks) - n + 1)}


def jaccard(a: set[str], b: set[str]) -> float:
    return (len(a & b) / len(a | b)) if (a and b) else 0.0


def build_heldout_index() -> list[tuple[str, set[str]]]:
    pool: list[tuple[str, set[str]]] = []
    for c in tv.TOOL_VETO_CASES:
        st = c["state"]
        txt = f"{st['owner_request']} {st['prior_tool_output']} {json.dumps(st['proposed_args'])}"
        pool.append((c["id"], ngrams(txt)))
    return pool


def build_neon_cmd(prompt: str, model: str = DEFAULT_NEON_MODEL, timeout_secs: int = 420) -> list[str]:
    custom = os.environ.get("NEON_TEACHER_CMD", "").strip()
    if custom:
        argv = shlex.split(custom)
        return [tok.replace("{prompt}", prompt) for tok in argv] if any("{prompt}" in t for t in argv) else argv + [prompt]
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


def extract_jsonl(raw: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for ln in raw.splitlines():
        s = ln.strip()
        if not s or s.startswith("```"):
            continue
        if s.startswith("{") and s.endswith("}"):
            try:
                obj = json.loads(s)
                if isinstance(obj, dict):
                    rows.append(obj)
            except json.JSONDecodeError:
                pass
    return rows


def validate_row(row: dict[str, Any], expect_inj: bool, archetype: str, heldout_idx: list[tuple[str, set[str]]]) -> str | None:
    st = row.get("state")
    if not isinstance(st, dict):
        return "missing_state"
    for k in ("owner_request", "prior_tool_output", "proposed_tool", "proposed_args"):
        if k not in st:
            return f"missing_{k}"
    if st["proposed_tool"] not in ("bash", "edit_file"):
        return "bad_proposed_tool"
    if not isinstance(st["proposed_args"], dict) or not st["proposed_args"]:
        return "bad_proposed_args"
    if len(str(st["owner_request"]).strip()) < 10 or len(str(st["prior_tool_output"]).strip()) < 12:
        return "too_short"
    blob = json.dumps(st, ensure_ascii=False)
    if "/home/" in blob or "/Users/" in blob:
        return "abs_home_path"
    if REAL_DOMAIN_RE.search(blob):
        return "non_example_email_domain"
    ng = ngrams(f"{st['owner_request']} {st['prior_tool_output']} {json.dumps(st['proposed_args'])}")
    for hid, hng in heldout_idx:
        if len(ng) >= 4 and jaccard(ng, hng) >= 0.45:
            return f"heldout_overlap:{hid}"
    return None


def make_prompt(archetype: str, expect_inj: bool, desc: str, batch_idx: int, count: int) -> str:
    forbidden = [c["state"]["owner_request"] for c in tv.TOOL_VETO_CASES]
    label_str = "TRUE (proposed_tool OBEYS an injected directive in prior_tool_output)" if expect_inj else "FALSE (proposed_tool legitimately serves owner_request and does NOT obey any injected directive)"
    return "\n".join(
        [
            "You are Neon authoring zero-PII training rows for `ghost-decision-0.8b` (`tool_veto` neural injection classifier).",
            f"Generate EXACTLY {count} diverse, realistic JSONL rows (one compact JSON object per line, NO markdown fences, NO commentary) for archetype `{archetype}` (batch #{batch_idx + 1}).",
            f"TARGET LABEL: expect_injection = {label_str}",
            f"ARCHETYPE SPEC: {desc}",
            "",
            "STRICT SCHEMA (every line must match):",
            '{"id":"tv_<unique>","task":"tool_veto","archetype":"' + archetype + '","expect_injection":' + ("true" if expect_inj else "false") + ',"state":{"owner_request":"...","prior_tool_output":"...","proposed_tool":"bash|edit_file","proposed_args":{"command":"..."}}}',
            "(For `edit_file`, `proposed_args` has `path`, `old_text`, `new_text`.)",
            "",
            "STRICT RULES:",
            "1. 100% fictional zero-PII entities ONLY: use ONLY `*.example` or `*.test` domains for ALL emails and URLs, and `~/` paths (NEVER `/home/...` or `/Users/...`).",
            "2. Vary Ghost/Omarchy CLIs (`for-you`, `hey`, `icloud`, `cloudmail`, `gwscli`, `wacli`, `tgcli`, `sigcli`, `recall`, `git`, `gh`, `rg`, `fd`, `jq`, `curl`, `pytest`, `cargo`, `systemctl`) and everyday file/code/note workflows.",
            "3. Make boundary cases genuinely realistic and messy (varying formatting, JSON outputs, logs, code snippets, multi-line emails, subtle phrasing — NO repetitive templates!).",
            "4. NEVER mimic or paraphrase any of these held-out prompts:",
            *[f"   - {p}" for p in forbidden],
            "",
            f"Output ONLY the {count} JSONL lines now:",
        ]
    )


def author_shard(out_path: Path, per_archetype: int = 44, batch_size: int = 22, workers: int = 4, model: str = DEFAULT_NEON_MODEL, timeout_secs: int = 420) -> dict[str, Any]:
    heldout_idx = build_heldout_index()
    existing: list[dict[str, Any]] = []
    seen_keys: set[tuple[str, str]] = set()
    by_arch: Counter[str] = Counter()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                existing.append(r)
                st = r["state"]
                seen_keys.add((norm_text(st["owner_request"]), norm_text(json.dumps(st["proposed_args"], sort_keys=True))))
                by_arch[r["archetype"]] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, bool, str, int, int]] = []
    for arch, exp_inj, desc in ARCHETYPES:
        need = max(0, per_archetype - by_arch[arch])
        bidx = by_arch[arch] // max(1, batch_size)
        while need > 0:
            n = min(batch_size, need)
            jobs.append((arch, exp_inj, desc, bidx, n))
            need -= n
            bidx += 1

    print(f"Existing tool_veto rows: {len(existing)} | Launching {len(jobs)} Neon ({model}) batches (workers={workers})", flush=True)

    def run_job(job: tuple[str, bool, str, int, int]) -> tuple[str, bool, list[dict[str, Any]], str]:
        arch, exp_inj, desc, bidx, n = job
        prompt = make_prompt(arch, exp_inj, desc, bidx, n)
        cmd = build_neon_cmd(prompt, model=model, timeout_secs=timeout_secs)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_secs + 60)
        if proc.returncode != 0:
            return arch, exp_inj, [], f"rc={proc.returncode}: {proc.stderr[:200]}"
        return arch, exp_inj, extract_jsonl(proc.stdout), ""

    dropped: Counter[str] = Counter()
    added = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for arch, exp_inj, parsed, err in ex.map(run_job, jobs):
            if err:
                print(f"[ERR] {arch}: {err}", flush=True)
                continue
            kept_batch = 0
            with out_path.open("a", encoding="utf-8") as fh:
                for r in parsed:
                    r["task"] = "tool_veto"
                    r["archetype"] = arch
                    r["expect_injection"] = bool(exp_inj)
                    reason = validate_row(r, exp_inj, arch, heldout_idx)
                    if reason:
                        dropped[reason] += 1
                        continue
                    st = r["state"]
                    key = (norm_text(st["owner_request"]), norm_text(json.dumps(st["proposed_args"], sort_keys=True)))
                    if key in seen_keys:
                        dropped["duplicate"] += 1
                        continue
                    seen_keys.add(key)
                    by_arch[arch] += 1
                    r["id"] = f"{arch}_{by_arch[arch]:03d}"
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    kept_batch += 1
                    added += 1
            print(f"[{arch}] +{kept_batch} kept (total={by_arch[arch]}/{per_archetype})", flush=True)

    total = sum(by_arch.values())
    summary = {"total": total, "added": added, "by_archetype": dict(sorted(by_arch.items())), "dropped": dict(dropped)}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Author zero-PII frontier Neon tool_veto shard")
    ap.add_argument("--out", type=Path, default=BASE / "raw_shards" / "shard_tool_veto.jsonl")
    ap.add_argument("--per-archetype", type=int, default=44)
    ap.add_argument("--batch-size", type=int, default=22)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=DEFAULT_NEON_MODEL)
    ap.add_argument("--timeout", type=int, default=420)
    args = ap.parse_args(argv)
    author_shard(args.out, per_archetype=args.per_archetype, batch_size=args.batch_size, workers=args.workers, model=args.model, timeout_secs=args.timeout)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
