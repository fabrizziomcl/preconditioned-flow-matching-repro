#!/usr/bin/env python3
"""Redact a participant-supplied Codex or Session Trace JSONL export offline."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

from sanitize import clean


def redact(source, target):
    if source.resolve() == target.resolve() or target.exists():
        raise ValueError("use a new output path; the original trace is never overwritten")
    if any(part in {".codex", ".claude", ".factory"} for part in source.resolve().parts):
        raise ValueError("supply a separate project export, not a live agent-history path")
    records = []
    counts = Counter()
    fmt = None
    with source.open(encoding="utf-8") as f:
        for n, line in enumerate(f, 1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict) or not isinstance(row.get("type"), str):
                    raise ValueError
            except ValueError:
                raise ValueError(f"invalid JSONL record on line {n}") from None
            if fmt is None:
                if row["type"] == "session_meta":
                    fmt = "codex"
                elif row["type"] == "session" and row.get("harness") and row.get("id"):
                    fmt = "sts"
                else:
                    raise ValueError("unrecognized trace header")
            elif fmt == "sts":
                msg = row.get("message")
                if row["type"] != "message" or not isinstance(msg, dict) or (
                    msg.get("role") not in {"user", "assistant", "system", "tool"}
                    or not isinstance(msg.get("content"), str)
                ):
                    raise ValueError(f"invalid STS message on line {n}")
            scrubbed = clean(row)
            if scrubbed != row:
                counts["changed"] += 1
            counts["rows"] += 1
            records.append(json.dumps(scrubbed, ensure_ascii=False, allow_nan=False))
    if counts["rows"] < 2:
        raise ValueError("trace does not contain session events")
    with target.open("x", encoding="utf-8") as f:
        for entry in records:
            f.write(entry + "\n")
    return {"format": fmt, "records": counts["rows"], "records_redacted": counts["changed"],
            "status": "PRIVATE REVIEW REQUIRED"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("exported_project_jsonl", type=Path)
    p.add_argument("private_output_jsonl", type=Path)
    a = p.parse_args()
    try:
        print(json.dumps(redact(a.exported_project_jsonl, a.private_output_jsonl)))
    except (OSError, ValueError) as e:
        # Avoid leaking the filenames potentially included in system errors.
        msg = str(e) if isinstance(e, ValueError) else f"could not read or write: {e.strerror}"
        print(msg, file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
