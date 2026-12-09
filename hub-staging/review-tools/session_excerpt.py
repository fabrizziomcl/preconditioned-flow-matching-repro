#!/usr/bin/env python3
"""Turn selected exact project-chat message texts into a private STS review copy.

The source must be selected genuine user-visible messages, in original order.
This never reads agent history or creates synthetic events. Omissions must be
disclosed when the resulting excerpt is shared.
"""
import argparse
import json
from pathlib import Path
import uuid

from sanitize import clean_text


def export(selected, output, terms=()):
    if not isinstance(selected, list) or not selected:
        raise ValueError("use a nonempty JSON array of selected actual messages")
    if not terms:
        terms = ()
    if any(not isinstance(t, str) or not t for t in terms):
        raise ValueError("explicit redaction terms must be nonempty strings")
    rows = [{"type": "session", "harness": "openai-dot", "id": uuid.uuid4().hex,
             "name": "Preconditioned Flow Matching: selected user-visible messages",
             "excerpt": True, "source": "project-only visible chat; not native session log"}]
    changed = 0
    prev = None
    for i, entry in enumerate(selected, 1):
        if not isinstance(entry, dict) or entry.get("role") not in {"user", "assistant"}:
            raise ValueError(f"invalid role at source entry {i}; only user-visible messages allowed")
        if not isinstance(entry.get("content"), str) or not entry["content"].strip():
            raise ValueError(f"entry {i} is missing exact message content")
        text = clean_text(entry["content"])
        for term in sorted(terms, key=len, reverse=True):
            text = text.replace(term, "[REDACTED]")
        changed += text != entry["content"]
        msg = {"role": entry["role"], "content": text}
        if "timestamp_ms" in entry:
            stamp = entry["timestamp_ms"]
            if not isinstance(stamp, int) or isinstance(stamp, bool) or stamp < 0 or prev is not None and stamp < prev:
                raise ValueError(f"nonmonotonic or invalid timestamp at source entry {i}")
            prev = stamp
            msg["timestamp"] = stamp
        rows.append({"type": "message", "message": msg})
    with output.open("x", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, allow_nan=False) + "\n")
    return {"entries": len(selected), "redacted_messages": changed,
            "coverage": "selected user-visible excerpt only", "status": "PRIVATE REVIEW REQUIRED"}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("selected_genuine_messages", type=Path)
    p.add_argument("private_output_jsonl", type=Path)
    p.add_argument("--redactions", type=Path, help="local JSON array of explicit terms to redact")
    a = p.parse_args()
    source = json.loads(a.selected_genuine_messages.read_text(encoding="utf-8"))
    terms = json.loads(a.redactions.read_text(encoding="utf-8")) if a.redactions else ()
    print(json.dumps(export(source, a.private_output_jsonl, terms)))


if __name__ == "__main__":
    main()
