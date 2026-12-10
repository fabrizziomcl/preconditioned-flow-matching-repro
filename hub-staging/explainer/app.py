import json
import math
from pathlib import Path

ROOT = Path(__file__).resolve().parent / "data" / "runs"
VARIANTS = {
    "matched": "Enlarged baseline",
    "nf": "Normalizing flow (NF)",
    "fm": "Flow matching (FM)",
    "small": "Smaller baseline",
}
PAPER = [
    ["No preconditioning", "2.32M", 5.97, 77.10, .5774, .2856],
    ["Enlarged baseline", "3.37M", 5.42, 75.46, .5869, .2618],
    ["ZCA whitening", "2.32M", 4.20, 6.25, .6022, .3107],
    ["ZCA whitening, enlarged", "3.37M", 4.02, 7.02, .6117, .2885],
    ["Normalizing flow (NF)", "3.37M", 2.74, 2.95, .7271, .3561],
    ["Flow matching (FM)", "3.37M", 3.98, 3.02, .8440, .5486],
]
METRICS = {"FID": "fid", "MMD²": "mmd_squared", "Precision": "precision", "Recall": "recall"}
TIMINGS = ("main_ms", "inverse_ms", "decode_ms", "end_to_end_ms", "samples_per_second",
           "main_nfe", "inverse_nfe", "gpu", "batch_size", "main_solver", "inverse_solver")
COLORS = ("#818cf8", "#2dd4bf", "#fbbf24", "#fb7185")
BUDGETS = ["g7-anchor", "total-nfe-60", "total-nfe-120", "total-nfe-240", "common", "matched-nfe", "native"]


def obj(path):
    try:
        val = json.loads(path.read_text(encoding="utf-8"))
        return val if isinstance(val, dict) else {}
    except (OSError, ValueError):
        return {}


def choices(root=ROOT):
    return sorted(p.parent.name for p in root.glob("*/manifest.json") if obj(p))


def available_budgets(run, root=ROOT):
    if run not in choices(root):
        return []
    variants = obj(root / run / "manifest.json").get("variants", {})
    codes = {code for variant in variants.values() for code in variant.get("points", {})}
    return [code for code in BUDGETS if code in codes] or ["common"]


def number(x):
    if isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x):
        return x
    return None


def evidence_path(directory, rel, fallback):
    if not isinstance(rel, str):
        return fallback
    candidate = (directory / rel).resolve()
    return candidate if candidate.is_relative_to(directory.resolve()) else directory / ".invalid"


def show_run(run, variant, metric, budget="g7-anchor", root=ROOT):
    if run not in choices(root):
        return "No run evidence is staged yet.", None, [], [], ""
    directory = root / run
    man = obj(directory / "manifest.json")
    stage = str(man.get("profile", "unknown"))
    status = str(man.get("status", "unknown"))
    label = f"Profile: `{stage}` · Run status: `{status}`"
    research = stage == "candidate" and status == "complete"
    if budget not in available_budgets(run, root):
        return label + "\n\nSelect an available sampling comparison for this run.", None, [], [], ""
    if research and budget.startswith("total-nfe-"):
        label += "\n\nTiming only: no quality metrics were computed at this budget."
    elif research:
        label += "\n\nIndependent decoded-image metrics on a bounded protocol, not the paper metric implementation."
    elif stage.lower() != "full" or status.lower() not in {"complete", "completed", "success", "succeeded"}:
        label += "\n\n**Diagnostic or incomplete run. Do not use it to assess the claim.**"
    if stage.lower() == "calibration":
        label += "\n\nEngineering calibration only: observed timing and function evaluations, no quality scores."
    elif not research:
        label += "\n\nDecoded-image metrics are measured diagnostics, separate from the paper's Table 1 protocol."
    summary, timing, points = [], [], []
    grids, conditions = {}, set()
    variants = man.get("variants", {})
    variants = variants if isinstance(variants, dict) else {}
    for key, name in VARIANTS.items():
        v = variants.get(key, {})
        v = v if isinstance(v, dict) else {}
        vpoints = v.get("points", {})
        vpoints = vpoints if isinstance(vpoints, dict) else {}
        point = vpoints.get(budget, {})
        point = point if isinstance(point, dict) else {}
        if (vpoints or budget != "common") and not point:
            continue
        p = directory / key / "samples"
        values = obj(evidence_path(directory, point.get("metrics"), p / "metrics.json"))
        latency = obj(evidence_path(directory, point.get("timing"), p / "timing.json"))
        vals = values.get("metrics", values)
        vals = vals if isinstance(vals, dict) else {}
        row = [number(vals.get(k)) for k in METRICS.values()]
        params = v.get("parameters")
        if any(v is not None for v in row):
            summary.append([name, params, *row])
        if latency:
            timing.append([name, *(latency.get(k) for k in TIMINGS)])
        x, y = number(latency.get("end_to_end_ms")), number(vals.get(METRICS.get(metric, "fid")))
        if x is not None and x >= 0 and y is not None:
            points.append((key, x, y))
            conditions.add(tuple(str(latency.get(k)) for k in (
                "gpu", "device", "num_samples", "batch_size", "warmups", "end_to_end_repeats",
            )))
        grid = evidence_path(directory, point.get("grid"), p / "grid.png")
        if grid.is_file() and grid.resolve().is_relative_to(root.resolve()):
            grids[key] = str(grid)
    if len(conditions) > 1:
        chart = "<p>Chart withheld: hardware or benchmark conditions differ. See the timing table.</p>"
    else:
        chart = scatter(points, metric)
    return label, grids.get(variant), summary, timing, chart


def scatter(points, metric):
    if not points:
        return "<p>No paired metric and end-to-end timing available for this selection.</p>"
    maxx = max(x for _, x, _ in points) * 1.10 or 1
    low = min(y for _, _, y in points)
    high = max(y for _, _, y in points)
    margin = (high - low) * .10 or max(abs(low) * .10, .01)
    low, high = low - margin, high + margin
    svg = ['<svg viewBox="0 0 650 260" role="img" aria-label="Measured quality and latency scatter plot" style="width:100%;max-width:800px;background:#101628;border-radius:12px;color:#eef2ff;font:14px sans-serif">']
    svg += ['<path d="M83 26V200H615" fill="none" stroke="#9fa9c9"/>',
            f'<text x="19" y="30" fill="currentColor">{metric if metric in METRICS else "FID"}</text>',
            f'<text x="17" y="54" fill="currentColor">{high:.4g}</text>',
            f'<text x="17" y="197" fill="currentColor">{low:.4g}</text>',
            '<text x="85" y="224" fill="currentColor">0</text>',
            f'<text x="615" y="224" text-anchor="end" fill="currentColor">{maxx:.4g}</text>',
            '<text x="350" y="247" text-anchor="middle" fill="currentColor">End-to-end latency (ms per batch)</text>']
    for key, x, y in points:
        xx = 83 + 532*x/maxx
        yy = 200 - 174*(y-low)/(high-low)
        color = COLORS[list(VARIANTS).index(key)]
        svg.append(f'<circle cx="{xx:.1f}" cy="{yy:.1f}" r="8" fill="{color}"><title>{VARIANTS[key]}: {x:.4g} ms, {y:.4g}</title></circle>')
        align, offset = ("end", -12) if xx > 440 else ("start", 12)
        svg.append(f'<text x="{xx+offset:.1f}" y="{yy-10:.1f}" text-anchor="{align}" fill="{color}">{VARIANTS[key]}</text>')
    return "".join(svg) + "</svg>"


def build():
    import gradio as gr

    runs = choices()
    grid_runs = [run for run in runs if show_run(run, "matched", "FID", "g7-anchor")[1] is not None]
    initial = (grid_runs or runs or [None])[-1]
    with gr.Blocks(title="Latent MNIST: the price of preconditioning", theme=gr.themes.Base()) as demo:
        gr.Markdown("""# Latent MNIST: the price of preconditioning
### Does changing coordinates help at the same parameter count?
All three core models have the same parameter budget. The baseline spends it on a larger generator. NF and FM spend part of it on a reversible transform; generation in the transformed space is followed by inversion and VAE decoding.""")
        with gr.Tabs(selected="run"):
            with gr.Tab("Paper reference", id="paper"):
                gr.Markdown("**Published results only.** [Table 1, v5](https://arxiv.org/html/2603.02337v5#S5.T1). Lower is better for FID/MMD; higher is better for precision/recall. The paper's reference table does not provide measured latency.")
                gr.Dataframe(value=PAPER, headers=["Variant", "Parameters", "FID ↓", "MMD ×10³ ↓", "Precision ↑", "Recall ↑"], interactive=False)
            with gr.Tab("Run evidence", id="run"):
                with gr.Row():
                    run = gr.Dropdown(runs, value=initial, label="Staged run")
                    variant = gr.Dropdown([(v, k) for k, v in VARIANTS.items()], value="matched", label="Decoded sample grid")
                    metric = gr.Dropdown(list(METRICS), value="FID", label="Metric on chart")
                    budgets = available_budgets(initial)
                    budget = gr.Dropdown(budgets, value=budgets[0] if budgets else None, label="Sampling comparison")
                status = gr.Markdown()
                with gr.Row():
                    image = gr.Image(label="Decoded MNIST digits", interactive=False)
                    plot = gr.HTML()
                quality = gr.Dataframe(headers=["Variant", "Parameters", *METRICS], label="Independent metrics", interactive=False)
                timing = gr.Dataframe(headers=["Variant", *TIMINGS], label="Timing and function evaluations", interactive=False)
                args = [run, variant, metric, budget]
                outputs = [status, image, quality, timing, plot]
                def change_run(selected, selected_variant, selected_metric, previous_budget):
                    options = available_budgets(selected)
                    selected_budget = previous_budget if previous_budget in options else (options[0] if options else None)
                    data = show_run(selected, selected_variant, selected_metric, selected_budget)
                    return gr.update(choices=options, value=selected_budget), *data

                run.change(change_run, args, [budget, *outputs])
                budget.change(show_run, args, outputs, api_name="show_run")
                for component in [variant, metric]:
                    component.change(show_run, args, outputs, api_name=False)
                demo.load(show_run, args, outputs, api_name=False)
            with gr.Tab("How it works", id="method"):
                gr.Markdown("""1. **Encode digits.** One shared VAE maps 28×28 MNIST images into 64-dimensional latents.
    2. **Change coordinates.** NF and FM learn reversible maps. The large baseline keeps the original space.
    3. **Generate and invert.** Sample in the generator's coordinates, reverse the transform if present, and decode with the same VAE.

    **Same parameters, different cost.** A learned inverse can take extra time; a direct NF inverse still costs time even without ODE evaluations. Compare latency only across runs with matched hardware, batch size, and benchmark conditions.""")
    return demo


if __name__ == "__main__":
    build().launch()
