"""Offline replay test for decision models (Jev / Gemini Decision).

Offline (default) -- answers come only from recordings, nothing leaves the machine::

    uv run python scripts/decision_replay.py --backend jev \\
        --items tests/fixtures/decision_replay/sample.jsonl \\
        --recordings tests/fixtures/decision_replay/jev.recordings.jsonl

Live (needs an approved budget and approved data; sends the masked states)::

    DECISION_ROUTER_API_KEY=... uv run python scripts/decision_replay.py --backend gemini \\
        --items labelled.jsonl --live --record-to gemini.recordings.jsonl

Exit code 0 when the gate passes, 1 when it fails, 2 on bad input.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path

import httpx

from superdialog.llm.decision_replay import (
    DEFAULT_GATE,
    RecordingTransport,
    format_report,
    load_jsonl,
    recorded_transport,
    replay,
)
from superdialog.llm.decisions_api import DIALECTS, DecisionsApiClient


async def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--backend", required=True, choices=sorted(DIALECTS))
    ap.add_argument("--items", required=True, type=Path)
    ap.add_argument(
        "--recordings", type=Path, help="offline answers (required unless --live)"
    )
    ap.add_argument(
        "--live", action="store_true", help="call the real API (costs money)"
    )
    ap.add_argument(
        "--record-to", type=Path, help="with --live: save answers for offline replay"
    )
    ap.add_argument("--model", help="override the backend's default model id")
    ap.add_argument("--url", help="override the backend's documented endpoint")
    ap.add_argument("--min-prob", type=float, default=0.6)
    ap.add_argument("--timeout", type=float, default=10.0, help="per call, seconds")
    ap.add_argument(
        "--min-accuracy", type=float, default=DEFAULT_GATE["min_accuracy_answered"]
    )
    ap.add_argument(
        "--max-deferral", type=float, default=DEFAULT_GATE["max_deferral_rate"]
    )
    ap.add_argument(
        "--json", type=Path, help="write the full report (with per-item rows) here"
    )
    a = ap.parse_args(argv)

    try:
        items = load_jsonl(a.items)
    except (OSError, ValueError) as exc:
        print(f"bad --items: {exc}", file=sys.stderr)
        return 2
    recorder: RecordingTransport | None = None
    if a.live:
        key = os.environ.get("DECISION_ROUTER_API_KEY", "").strip()
        if not key:
            print("--live needs DECISION_ROUTER_API_KEY", file=sys.stderr)
            return 2
        recorder = RecordingTransport(a.backend)
        transport: httpx.AsyncBaseTransport = recorder
    else:
        if not a.recordings:
            print("offline replay needs --recordings (or pass --live)", file=sys.stderr)
            return 2
        key = "offline"  # never sent anywhere: the transport is a lookup table
        transport = recorded_transport(a.backend, load_jsonl(a.recordings))

    async with httpx.AsyncClient(transport=transport, timeout=a.timeout) as http:
        client = DecisionsApiClient(
            a.backend,
            key,
            url=a.url,
            model=a.model,
            timeout=a.timeout,
            min_prob=a.min_prob,
            client=http,
        )
        report = await replay(
            client,
            items,
            backend=a.backend,
            gate={
                "min_accuracy_answered": a.min_accuracy,
                "max_deferral_rate": a.max_deferral,
            },
        )
    if recorder and a.record_to:
        a.record_to.write_text(
            "".join(
                json.dumps(r, ensure_ascii=False) + "\n" for r in recorder.recordings
            ),
            encoding="utf-8",
        )
    print(format_report(report))
    if a.json:
        a.json.write_text(
            json.dumps(report.to_dict(with_items=True), indent=2), encoding="utf-8"
        )
    return 0 if report.gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
