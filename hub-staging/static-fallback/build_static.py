"""Assemble local static alternatives from the approved repository review tree."""
from argparse import ArgumentParser
import json
from pathlib import Path
import re
import shutil

HERE = Path(__file__).resolve().parent
RUN = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,63}")


def read(path):
    with path.open(encoding="utf-8") as handle:
        return json.load(handle)


def child(root, rel):
    rel = Path(rel)
    if rel.is_absolute() or ".." in rel.parts:
        raise ValueError("unsafe relative artifact path")
    dest = (root / rel).resolve()
    if not dest.is_relative_to(root.resolve()):
        raise ValueError("unsafe artifact path")
    return dest


def copy_reviewed(source, dest):
    skip = {".git", "__pycache__", ".upstream"}
    for path in source.rglob("*"):
        if not path.is_file() or path.is_symlink() or not path.resolve().is_relative_to(source.resolve()):
            continue
        part = path.relative_to(source)
        if skip.intersection(part.parts) or part.suffix in {".jsonl", ".pt", ".pth", ".safetensors", ".pyc"}:
            continue
        out = dest / part
        out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(path, out)


def assemble(source, out):
    if out.exists():
        raise ValueError("choose a new local output folder")
    for kind in ("explainer", "submission"):
        target = out / kind
        target.mkdir(parents=True)
        for name in ("README.md", "index.html", "style.css"):
            shutil.copyfile(HERE / kind / name, target / name)
    results = read(source / "submission/results.json")
    data = {"reference": results["reference"], "runs": []}
    runs = source / "explainer/data/runs"
    for mp in sorted(runs.glob("*/manifest.json")):
        run = mp.parent
        if not RUN.fullmatch(run.name) or not run.resolve().is_relative_to(runs.resolve()):
            continue
        record = read(mp)
        v = {}
        for tag, variant in record.get("variants", {}).items():
            points = {}
            for name, point in variant.get("points", {}).items():
                fields = {}
                for key in ("metrics", "timing"):
                    rel = point.get(key)
                    if rel and child(run, rel).is_file():
                        fields[key] = read(child(run, rel))
                rel = point.get("grid")
                if rel and child(run, rel).is_file() and child(run, rel).suffix == ".png":
                    dst = out / "explainer" / "grids" / run.name / rel
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copyfile(child(run, rel), dst)
                    fields["grid"] = dst.relative_to(out / "explainer").as_posix()
                points[name] = fields
            v[tag] = {"parameters": variant.get("parameters"), "points": points}
        data["runs"].append({"id": run.name, "profile": record.get("profile"), "status": record.get("status"), "variants": v})
    (out / "explainer/evidence-data.js").write_text(
        "window.pfmEvidence = " + json.dumps(data, ensure_ascii=False, allow_nan=False) + ";\n", encoding="utf-8")
    copy_reviewed(source / "submission/reproduction", out / "submission/reproduction")
    for name in ("evidence.json", "results.json"):
        shutil.copyfile(source / "submission" / name, out / "submission" / name)


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=HERE.parent)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    assemble(a.source, a.output)
