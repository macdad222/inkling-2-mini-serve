#!/usr/bin/env python3
"""Measure DSpark/DSpec speculative-decode acceptance from a live vLLM server.

Why: raw tok/s conflates model speed with draft quality. The number that tells
you whether to change num_speculative_tokens is ACCEPTED TOKENS PER VERIFY STEP,
broken out by draft position. If the tail positions are still above break-even,
a longer draft is worth an A/B; if they've fallen below, shorten it.

Break-even logic (batch ~1): adding draft position k costs ~1/(k+1) of the
verify step (the step now processes k+2 tokens) and pays off if that position
accepts at least ~1/(k+1) of the time. At high batch the marginal cost shifts
toward KV reads, so treat the printed guidance as directional.

Usage:
    python3 measure_acceptance.py --host http://localhost:8000 --token TOKEN

No curl dependency (some of our hosts don't have it) — plain urllib.
"""
import argparse
import json
import sys
import urllib.request


def fetch_metrics(host: str, token: str) -> str:
    req = urllib.request.Request(
        host.rstrip("/") + "/metrics",
        headers={"Authorization": f"Bearer {token}"},
    )
    with urllib.request.urlopen(req, timeout=15) as resp:
        return resp.read().decode()


def parse_prom(text: str, prefix: str) -> dict:
    """Return {labels_string: float} for every metric line starting with prefix."""
    out = {}
    for line in text.splitlines():
        if line.startswith("#") or not line.startswith(prefix):
            continue
        name_part, _, value_part = line.rpartition(" ")
        try:
            out[name_part] = float(value_part)
        except ValueError:
            continue
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--host", default="http://localhost:8000")
    ap.add_argument("--token", required=True)
    args = ap.parse_args()

    text = fetch_metrics(args.host, args.token)

    drafts = parse_prom(text, "vllm:spec_decode_num_drafts_total")
    drafted = parse_prom(text, "vllm:spec_decode_num_draft_tokens_total")
    accepted = parse_prom(text, "vllm:spec_decode_num_accepted_tokens_total")
    per_pos = parse_prom(text, "vllm:spec_decode_num_accepted_tokens_per_pos_total")

    if not drafts or not accepted:
        print("No spec-decode metrics found — is speculative decoding enabled?")
        return 1

    engine = next(iter(drafts))  # labels incl. engine/model
    n_verify = drafts[engine]
    n_draft = drafted.get(engine, 0.0)
    n_accept = accepted.get(engine, 0.0)

    print(f"verify steps:            {n_verify:,.0f}")
    print(f"draft tokens / verify:   {n_draft / n_verify:.2f}")
    print(f"ACCEPTED tokens/verify:  {n_accept / n_verify:.2f}")
    print()
    print("per-position acceptance (fraction of verify steps where draft pos k was kept):")

    positions = {}
    for labels, value in per_pos.items():
        pos = labels.rsplit('position="', 1)[-1].rstrip('"')
        try:
            positions[int(pos)] = value
        except ValueError:
            continue

    for pos in sorted(positions):
        frac = positions[pos] / n_verify
        bar = "#" * int(frac * 40)
        breakeven = 1.0 / (pos + 2)  # directional, batch ~1
        flag = "  <- below break-even" if frac < breakeven else ""
        print(f"  pos {pos}: {frac:.2f} {bar}{flag}")

    print()
    tail = [positions[p] / n_verify for p in sorted(positions)[-2:]] if len(positions) >= 2 else []
    if tail:
        avg_tail = sum(tail) / len(tail)
        if avg_tail > 0.25:
            print(f"Tail acceptance {avg_tail:.2f} is well above break-even: "
                  "A/B a LONGER draft (num_speculative_tokens +2).")
        elif avg_tail < 0.12:
            print(f"Tail acceptance {avg_tail:.2f} is below break-even: "
                  "shorten the draft (num_speculative_tokens -2).")
        else:
            print(f"Tail acceptance {avg_tail:.2f} is near break-even: "
                  "current draft length looks balanced.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
