"""Offline replay test for decision models (Jev / Gemini Decision).

Offline (default) -- answers come only from recordings, nothing leaves the machine::

    uv run python scripts/decision_replay.py --backend jev \\
        --items tests/fixtures/decision_replay/sample.jsonl \\
        --recordings tests/fixtures/decision_replay/jev.recordings.jsonl \\
        --min-exit-turns 5

Live (needs an approved budget and approved data; sends the masked states). The key
comes from TYPESAFE_API_KEY or GEMINI_API_KEY::

    uv run python scripts/decision_replay.py --backend gemini \\
        --items labelled.jsonl --live --record-to gemini.recordings.jsonl

Labelled turns and live recordings are caller data: keep them outside this repo.

Exit code 0 when the gate passes, 1 when it fails, 2 on bad input, including a
request that has no recording.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import sys
from pathlib import Path
from typing import TextIO

import httpx

from superdialog.llm.decision_replay import (
    DEFAULT_GATE,
    MissingRecording,
    RecordingTransport,
    check_items,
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
        "--record-to", type=Path, help="with --live: save answers to this new file"
    )
    ap.add_argument("--model", help="override the backend's default model id")
    ap.add_argument("--url", help="override the backend's documented endpoint")
    ap.add_argument("--min-prob", type=float, default=0.6)
    ap.add_argument("--timeout", type=float, default=1.5, help="per call, as live")
    ap.add_argument(
        "--min-accuracy", type=float, default=DEFAULT_GATE["min_accuracy_answered"]
    )
    ap.add_argument(
        "--max-deferral", type=float, default=DEFAULT_GATE["max_deferral_rate"]
    )
    ap.add_argument(
        "--min-exit-turns", type=int, default=DEFAULT_GATE["min_exit_turns"]
    )
    ap.add_argument(
        "--json", type=Path, help="write the full report (with per-item rows) here"
    )
    a = ap.parse_args(argv)

    recorder: RecordingTransport | None = None
    record_file: TextIO | None = None
    transport: httpx.AsyncBaseTransport
    try:
        items = load_jsonl(a.items)
        check_items(items)
        if a.json and not a.json.parent.is_dir():
            raise ValueError(f"--json: no folder {a.json.parent}")
        if a.live:
            key_env = DIALECTS[a.backend].key_env
            key = os.environ.get(key_env, "").strip()
            if not key:
                raise ValueError(f"--live needs {key_env}")
            if a.record_to:  # before any paid call; never over an earlier recording
                record_file = a.record_to.open("x", encoding="utf-8")
            transport = recorder = RecordingTransport(a.backend)
        else:
            if not a.recordings:
                raise ValueError("offline replay needs --recordings (or pass --live)")
            key = "offline"  # never sent anywhere: the transport is a lookup table
            transport = recorded_transport(a.backend, load_jsonl(a.recordings))
    except (OSError, ValueError, KeyError) as exc:
        print(f"bad input: {exc}", file=sys.stderr)
        return 2

    try:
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
                    "min_exit_turns": a.min_exit_turns,
                },
                timed=a.live,
            )
    except MissingRecording as exc:
        print(f"bad input: {exc}; record it again", file=sys.stderr)
        return 2
    finally:
        if recorder and record_file:  # also after a crash: the answers are paid for
            with record_file:
                for rec in recorder.recordings:
                    record_file.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(format_report(report))
    if a.json:
        try:
            a.json.write_text(
                json.dumps(report.to_dict(with_items=True), indent=2), encoding="utf-8"
            )
        except OSError as exc:
            print(f"cannot write --json: {exc}", file=sys.stderr)
            return 2
    return 0 if report.gate["passed"] else 1


if __name__ == "__main__":
    sys.exit(asyncio.run(main()))
