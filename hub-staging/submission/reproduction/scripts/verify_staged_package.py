"""Check the staged Table 1 evidence and redacted candidate logs, offline."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

# SHA-256 of the exact review bytes in replication-package at 7d43bd4.
EVIDENCE = {
    "README.md": "2c3ff53db557b9cee2427756df4f8ad2ed76e6571ab8090c3d5d483237bd39a4",
    "REPORT.md": "d3ece5d745d1559a02956c71d9d89d81652f58fb0efdc5055a089ac0e37e42e9",
    "billing.json": "2a80e0e624479479a2b2a0f47f2b7fc1326a2db95ddf45bf8cdb175732cec691",
    "results.json": "b297c5cfb9d2d3756112690e79c5d9ed24b6e8dbe29daa336d66792a5d3a5670",
}
INVENTORIES = {
    "pfm-candidate-20261209-recovery-s0": "d939d75fb4454a7e4f55a7545578b6ee17585791f9057eee08f8261ba2e66b79",
    "pfm-candidate-20261209-recovery-s1": "aa0c7b60cb4e35c6a31d56bd3c1a8369f69a7c4ebc251aee336371224f33017a",
    "pfm-candidate-20261209-s0": "fe4818d89ee1b5821d9e78d559891f6a1bf27bbd5297cfdb0b522d8cdcb38b8f",
}


def checked_bytes(path, digest):
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != digest:
        raise ValueError(f"SHA-256 mismatch for {path}")
    return data


def verify(package, reference):
    for name, digest in EVIDENCE.items():
        data = checked_bytes(package / "evidence/table1" / name, digest)
        if reference is not None and (reference / name).read_bytes() != data:
            raise ValueError(f"Reference copy differs for {name}")

    count = 0
    for run, digest in INVENTORIES.items():
        directory = package / "runs" / run
        rows = json.loads(checked_bytes(directory / "review-inventory.json", digest))
        listed = {row["path"] for row in rows}
        found = {p.relative_to(directory).as_posix() for p in directory.rglob("*.log")}
        if found != listed:
            raise ValueError(f"Log inventory differs in {run}: {sorted(found ^ listed)}")
        for row in rows:
            path = directory / row["path"]
            data = checked_bytes(path, row["redacted_sha256"])
            if len(data) != row["redacted_bytes"]:
                raise ValueError(f"Byte count mismatch for {path}")
        count += len(rows)
    return count


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--package", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--reference", type=Path, help="also compare the repository evidence/table1 copies")
    args = parser.parse_args()
    try:
        count = verify(args.package, args.reference)
    except (OSError, ValueError) as error:
        print(error, file=sys.stderr)
        return 1
    print(f"Verified {len(EVIDENCE)} pinned evidence files, {len(INVENTORIES)} inventories and {count} redacted logs.")
    if args.reference is not None:
        print("All four repository evidence copies are byte-identical.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
