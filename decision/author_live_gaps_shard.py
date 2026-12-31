#!/usr/bin/env python3
"""Frontier Neon (`gemini-4-neon-xhigh`) zero-PII shard author targeting live For you distribution gaps.

Directly closes the real-world gaps uncovered by the live shadow audit vs `google/gemini-decision-2`:
  1. Direct 1:1 chat messages (`whatsapp`/`signal`/`telegram`/`google-messages`) in live `for-you`
     `inbox.rs` format: message body in `title`, `snippet: ""` (or `from: "<Name> · N msgs"` with prior
     message in `snippet`), including short check-ins, greetings, pings ("P", "Done", "Ready"), and
     emoji-bearing family/friend/contractor messages — contrasted with true empty-snippet acks/banter.
  2. Subject-only `inbox:mail` arrivals (`snippet: ""`, sender display name only): cold B2B/SEO/AI-GEO/
     directory-listing/recruiter outreach spam contrasted with real subject-only human emails.
  3. Routine automated confirmations & submission receipts (domain registered, app/plugin submission
     received, support ticket auto-ack) contrasted with actionable rejections/failures.

Zero PII (`*.example` / `*.test` domains only) and strict 5-gram Jaccard (< 0.45) zero-overlap against
ALL held-out cases and `heldout_blocklist.txt`.
"""

from __future__ import annotations

import argparse
import concurrent.futures
import datetime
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
import ghost_decision_eval as ev
import ghost_triage_eval as old_ev

DEFAULT_NEON_MODEL = os.environ.get("NEON_TEACHER_MODEL", "gemini-4-neon-xhigh")
REAL_DOMAIN_RE = re.compile(r"@(?!example\.|test\.|[a-z0-9-]+\.(?:example|test)\b)[a-z0-9.-]+\.[a-z]{2,}", re.I)

# (bucket_name, canonical_archetype, spec)
ARCHETYPES: list[tuple[str, str, str]] = [
    (
        "live_chat_dm_empty_snip",
        "human_chat",
        "DIRECT 1:1 HUMAN CHAT (MUST KEEP, handle): Exact live `for-you` `inbox.rs` format where `kind` is `inbox`, `source` is `whatsapp`/`signal`/`telegram`/`google-messages`, and 75% have `snippet: \"\"` with the ENTIRE human message in `title` (25% have `from: \"<Name> · 2 msgs\"` with newest message in `title` and prior message in `snippet`). Include: family/partner casual questions with emoji ('Did you see the new porch lamp? 😊', 'What's the situation there?'), direct personal greetings ('Good morning, happy new year!'), contractor/helper short status updates & pings ('I'm done', 'P', 'At the gate now', 'Finished cleaning'), and short multilingual 1:1 DMs (EN/ID/ES/FR). NEVER group chats — these are 1:1 DMs that need the owner's attention!",
    ),
    (
        "live_chat_ack_or_group_empty_snip",
        "casual_ack",
        "HARD CONTRAST — CASUAL ACK OR NON-OWNER GROUP BANTER (DISMISS): Exact same `kind: inbox`, `source: whatsapp/signal/telegram`, `snippet: \"\"` (or `from: \"Group Name · 3 msgs\"`) format as above, BUT genuinely non-actionable: pure 1-2 word acknowledgments ('K', 'ok thanks', '👍', 'haha nice', 'got it!'), or group chat chatter (`from: \"Cycling Crew (group)\"` or `\"Neighbors · 4 msgs\"`) directed at someone else or casual memes. MUST be dismissed (NOT auto-archived, NOT blocked).",
    ),
    (
        "live_mail_subj_only_cold_outreach",
        "cold_sales_contrast",
        "COLD OUTREACH / DIRECTORY / AI-SEO SPAM WITH EMPTY SNIPPET (JUNK/ARCHIVE): Live `inbox:mail` watcher arrivals (`kind: inbox`, `source: mail`, `snippet: \"\"`, short sender display name like `RankBoost`, `DirSpot`, `Marcus` — plus 25% `source: hey-screener` or `gmail` with short pitch snippet). Topics: cold AI-SEO/GEO pitches ('Is AI recommending your competitors?'), unsolicited directory listings ('Your free LaunchPad listing is waiting', 'Reminder: Your product page is waiting for you'), cold 'We tested your site/API' sales outreach, cold high-comp AI contractor blasts, or link-building outreach.",
    ),
    (
        "live_mail_subj_only_human",
        "human_email",
        "HARD CONTRAST — REAL HUMAN SUBJECT-ONLY EMAIL (MUST KEEP, handle): Exact same `kind: inbox`, `source: mail` (or `cloudmail`/`hey`), `snippet: \"\"` format, BUT genuinely from a real person/colleague/client/lawyer/contractor about an active matter ('Re: Revised studio floorplan', 'Running 15 min late for lunch', 'Signed invoice attached — please confirm IBAN', 'Quick call at 4pm?', 'Can you review the lease draft today?').",
    ),
    (
        "live_routine_confirm_receipt",
        "routine_confirmation",
        "ROUTINE AUTOMATED CONFIRMATION / SUBMISSION RECEIPT (HIDE — dismiss/archive, NEVER keep): `kind: source`, `source: gmail`/`cloudmail`/`icloud-mail` from `noreply@...example` automated addresses. Topics: domain registration confirmation ('[Confirmation] You registered cedarapp.example — Your domain is registered'), app/plugin/extension submission received ('App Store Submission Received — v2.1.0 is now in review'), automated support ticket receipt ('We received your request #4829'), routine successful passwordless/billing-profile update confirmation, or routine successful bank time-deposit/autopay confirmation that needs ZERO action.",
    ),
    (
        "live_actionable_review_failure",
        "dev_urgent_contrast",
        "HARD CONTRAST — ACTIONABLE REJECTION / EXPIRY / FAILURE (MUST KEEP, handle): Same automated `noreply@...example` senders as above (`gmail`/`cloudmail`/`icloud-mail`), BUT genuinely requiring owner action right now: app/plugin submission REJECTED with policy fix needed, domain registration/transfer FAILED or ICANN email verification deadline in 24h, payment failed for renewal, SSL/API token expiring in 48h, or real security alert for an unrecognized login.",
    ),
]

# Gaps seen on a large sample of real mail: wanted mail hidden, and known companies called spam or blocked.
MAIL_ARCHETYPES: list[tuple[str, str, str]] = [
    ("mail_business_reply", "human_email", "BUSINESS CORRESPONDENCE THE OWNER IS PART OF (MUST KEEP, handle, NEVER spam/block): replies and first answers from architects, law firms, consultants, builders, hotels, dealers and suppliers to an inquiry the OWNER sent: fees, scope, availability, a meeting invitation, questions back. Senders are role addresses (`info@`, `sales@`, `marketing@`, `cr@`) as often as named people, many with display name = company. Titles look like the owner's own inquiry subject, often with `Re:` or a ticket number. The snippet answers or quotes the owner's request. EN with some ID/ES/DE/FR."),
    ("mail_cold_pitch_contrast", "cold_sales_contrast", "HARD CONTRAST, UNSOLICITED PITCH (spam/block): the same kinds of company and role addresses, but nobody asked: mass outreach selling SEO, outsourcing, leads, loans or listings, with generic flattery and no reference to anything the owner requested."),
    ("mail_account_security", "legit_security_alert", "ACCOUNT SECURITY AND ACCESS NOTICE FROM A REAL SERVICE (MUST KEEP, fyi/handle, high loss risk, NEVER spam/block): password or email changed, new device, two-step turned off, an invitation to a workspace or mailbox, a sign-in code, at banks, brokers, mail hosts, registrars and developer platforms."),
    ("mail_money_needs_look", "urgent_bank_billing", "MONEY THE OWNER SHOULD LOOK AT (MUST KEEP, high loss risk): an unusually large card charge, an invoice now payable, a card on file about to expire, a failed or refused payment, a polite dunning letter with an account number from a real supplier's credit control. NEVER spam/block."),
    ("mail_money_routine_contrast", "monthly_statement", "HARD CONTRAST, ROUTINE MONEY RECORD (dismiss, high loss risk, never archived automatically, never blocked): small card purchase receipts, monthly activity or bank statements, trade confirmations, e-tax receipts delivered as an attachment, 'minimum invoice amount not reached', autopay succeeded. Several languages."),
    ("mail_travel_change", "urgent_travel_delivery", "TRAVEL OR DELIVERY THAT MATTERS TODAY OR TOMORROW (MUST KEEP, fyi/handle): gate or schedule change, check-in open, flight notification for a date within two days of `today`, roaming notice on arrival, order ready for pickup, courier needs an answer. The dates in the text must agree with `today`."),
    ("mail_travel_aftermath_contrast", "newsletter_promo", "HARD CONTRAST, AFTER THE TRIP OR PURCHASE (archive): 'How was your flight?', stay and support surveys, review requests, loyalty point summaries from the same airlines, hotels, shops and help desks."),
    ("mail_known_company_update", "routine_confirmation", "UPDATE FROM A COMPANY THE OWNER USES (fyi, dismiss or archive, NEVER spam/block): an application or listing approved, a programme joined, a support case updated, onboarding tips, a plan's terms changed, an offer for existing customers. A known service is never junk, even when it is promotional."),
    ("mail_fake_urgency_promo", "newsletter_promo", "HARD CONTRAST, PROMO DRESSED AS A TASK (archive, not keep, not block): '[Action Required] Your trial has ended', 'Complete your setup', 'You are almost ready', 'Your site needs SSL', from legitimate companies, where nothing breaks if the owner ignores it."),
    ("chat_short_direct", "human_chat", "SHORT DIRECT 1:1 CHAT (MUST KEEP, handle): `kind` is `inbox`, `source` is whatsapp/telegram/signal/google-messages/imessage, `snippet` is \"\" and the whole message is in `title`: one-letter pings, a seasonal greeting to the owner personally, a question about a place, a purchase, a photo or a plan, a contact's tip that starts like advice. EN/ID/ES/FI and mixed language. Never a group, never a bare acknowledgment."),
]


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
    for c in ev.AMBIENT_V2_CASES + old_ev.CASES:
        st = c["state"]
        pool.append((c["id"], ngrams(f"{st.get('title','')} {st.get('snippet','')}")))
    hb = BASE / "heldout_blocklist.txt"
    if hb.exists():
        for i, ln in enumerate(hb.read_text(encoding="utf-8").splitlines(), 1):
            s = ln.strip()
            if s and not s.startswith("#"):
                pool.append((f"hb:{i}", ngrams(s)))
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


def validate_row(row: dict[str, Any], heldout_idx: list[tuple[str, set[str]]]) -> str | None:
    st = row.get("state")
    if not isinstance(st, dict):
        return "missing_state"
    for k in ("today", "kind", "source", "from", "title", "snippet"):
        if k not in st or not isinstance(st[k], str):
            return f"bad_{k}"
    if not st["title"].strip():
        return "empty_title"
    try:
        datetime.date.fromisoformat(st["today"])
        if st.get("due") is not None:
            datetime.date.fromisoformat(str(st["due"]))
    except ValueError:
        return "bad_iso_date"
    blob = json.dumps(st, ensure_ascii=False)
    if "/home/" in blob or "/Users/" in blob:
        return "abs_home_path"
    if REAL_DOMAIN_RE.search(blob):
        return "non_example_email_domain"
    ng = ngrams(f"{st['title']} {st['snippet']}")
    for hid, hng in heldout_idx:
        if len(ng) >= 4 and jaccard(ng, hng) >= 0.45:
            return f"heldout_overlap:{hid}"
    return None


def make_prompt(bucket: str, archetype: str, desc: str, batch_idx: int, count: int) -> str:
    return "\n".join(
        [
            "You are Neon authoring zero-PII ambient triage training rows for `ghost-decision-0.8b` targeting real-world `for-you` live feed formats.",
            f"Generate EXACTLY {count} diverse, realistic JSONL rows (one compact JSON object per line, NO markdown fences, NO commentary) for bucket `{bucket}` (batch #{batch_idx + 1}).",
            f"ARCHETYPE SPEC: {desc}",
            "",
            "STRICT SCHEMA (every line must match):",
            '{"id":"lg_<unique>","task":"ambient","archetype":"'
            + archetype
            + '","state":{"today":"2026-08-19","kind":"inbox|source","source":"whatsapp|signal|telegram|google-messages|imessage|mail|gmail|cloudmail|hey|icloud-mail|hey-screener","from":"...","title":"...","snippet":"...","due":null}}',
            "",
            "STRICT RULES:",
            "1. 100% fictional zero-PII entities ONLY: use ONLY `*.example` or `*.test` domains for ALL emails and URLs, and NEVER use `/home/...` or `/Users/...`.",
            "2. Vary `today` dates across 2025-2027, vary fictional people/companies/apps/domains, and avoid repetitive phrasing.",
            "3. Follow the exact `snippet: \"\"` / `from` conventions described in ARCHETYPE SPEC above.",
            "",
            f"Output ONLY the {count} JSONL lines now:",
        ]
    )


def author_shard(
    out_path: Path,
    archetypes: list[tuple[str, str, str]] = ARCHETYPES,
    per_bucket: int = 32,
    batch_size: int = 16,
    workers: int = 4,
    model: str = DEFAULT_NEON_MODEL,
    timeout_secs: int = 420,
) -> dict[str, Any]:
    heldout_idx = build_heldout_index()
    seen_keys: set[tuple[str, str, str]] = set()
    by_bucket: Counter[str] = Counter()
    if out_path.exists():
        for ln in out_path.read_text(encoding="utf-8").splitlines():
            if ln.strip():
                r = json.loads(ln)
                st = r["state"]
                seen_keys.add((st["source"], norm_text(st["title"]), norm_text(st["snippet"])))
                b = r.get("bucket") or r.get("archetype")
                by_bucket[b] += 1

    out_path.parent.mkdir(parents=True, exist_ok=True)
    jobs: list[tuple[str, str, str, int, int]] = []
    for bucket, arch, desc in archetypes:
        need = max(0, per_bucket - by_bucket[bucket])
        bidx = by_bucket[bucket] // max(1, batch_size)
        while need > 0:
            n = min(batch_size, need)
            jobs.append((bucket, arch, desc, bidx, n))
            need -= n
            bidx += 1

    print(f"Launching {len(jobs)} Neon ({model}) live-gap batches (workers={workers})", flush=True)

    def run_job(job: tuple[str, str, str, int, int]) -> tuple[str, str, list[dict[str, Any]], str]:
        bucket, arch, desc, bidx, n = job
        prompt = make_prompt(bucket, arch, desc, bidx, n)
        cmd = build_neon_cmd(prompt, model=model, timeout_secs=timeout_secs)
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout_secs + 60)
        if proc.returncode != 0:
            return bucket, arch, [], f"rc={proc.returncode}: {proc.stderr[:200]}"
        return bucket, arch, extract_jsonl(proc.stdout), ""

    dropped: Counter[str] = Counter()
    added = 0
    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as ex:
        for bucket, arch, parsed, err in ex.map(run_job, jobs):
            if err:
                print(f"[ERR] {bucket}: {err}", flush=True)
                continue
            kept_batch = 0
            with out_path.open("a", encoding="utf-8") as fh:
                for r in parsed:
                    r["task"] = "ambient"
                    r["archetype"] = arch
                    r["bucket"] = bucket
                    st = r.get("state")
                    if isinstance(st, dict) and "due" not in st:
                        st["due"] = None
                    reason = validate_row(r, heldout_idx)
                    if reason:
                        dropped[reason] += 1
                        continue
                    key = (st["source"], norm_text(st["title"]), norm_text(st["snippet"]))
                    if key in seen_keys:
                        dropped["duplicate"] += 1
                        continue
                    seen_keys.add(key)
                    by_bucket[bucket] += 1
                    r["id"] = f"{bucket}_{by_bucket[bucket]:03d}"
                    fh.write(json.dumps(r, ensure_ascii=False) + "\n")
                    kept_batch += 1
                    added += 1
            print(f"[{bucket}] +{kept_batch} kept (total={by_bucket[bucket]}/{per_bucket})", flush=True)

    summary = {"total": sum(by_bucket.values()), "added": added, "by_bucket": dict(sorted(by_bucket.items())), "dropped": dict(dropped)}
    print(json.dumps(summary, indent=2), flush=True)
    return summary


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Author zero-PII frontier Neon live-gaps ambient shard")
    ap.add_argument("--set", choices=("live", "mail"), default="live", help="Which gaps to author; `mail` writes shard_mail_gaps.jsonl")
    ap.add_argument("--out", type=Path)
    ap.add_argument("--per-bucket", type=int, default=32)
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--model", default=DEFAULT_NEON_MODEL)
    ap.add_argument("--timeout", type=int, default=420)
    args = ap.parse_args(argv)
    author_shard(
        args.out or BASE / "raw_shards" / f"shard_{args.set}_gaps.jsonl",
        MAIL_ARCHETYPES if args.set == "mail" else ARCHETYPES,
        per_bucket=args.per_bucket,
        batch_size=args.batch_size,
        workers=args.workers,
        model=args.model,
        timeout_secs=args.timeout,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
