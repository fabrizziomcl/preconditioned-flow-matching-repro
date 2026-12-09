import json
from pathlib import Path

PAPER_URL = "https://arxiv.org/html/2603.02337v5#S5.T1"
ROOT = Path(__file__).resolve().parent


def evidence():
    p = ROOT / "evidence.json"
    try:
        item = json.loads(p.read_text(encoding="utf-8"))
        return item if isinstance(item, dict) else {}
    except (OSError, ValueError):
        return {}


def plot_readiness(item):
    checklist = {
        "Runnable experiment bundle present": (ROOT / "reproduction" / "README.md").is_file(),
        "Result summary recorded": bool(item.get("results_summary")),
        "All recorded diagnostic/calibration logs staged": item.get("all_referenced_logs_present") is True,
        "Bounded candidate results staged": item.get("candidate_results_present") is True,
        "Evidence-backed verdict": item.get("verdict") in {"verified", "falsified", "inconclusive"}
        and bool(item.get("verdict_evidence")),
        "Sanitized Hub trace linked": bool(item.get("agent_trace_url")),
        "Explainer linked": bool(item.get("explainer_url")),
        "Compute provider recorded": bool(item.get("compute_provider")),
    }
    return [[key, "Recorded" if ok else "Pending"] for key, ok in checklist.items()]


def build():
    import gradio as gr

    item = evidence()
    with gr.Blocks(title="Preconditioned Flow Matching | Reproduction") as demo:
        gr.Markdown(f"""# Preconditioned Flow Matching: Reproduction
[Table 1, arXiv:2603.02337v5]({PAPER_URL}) · Class-conditional latent MNIST

**Evidence status:** {item.get('stage', 'draft')} · **Verdict:** {item.get('verdict') or 'not yet assessed'}""")
        gr.Markdown("See reproduction/docs/CANDIDATE.md for frozen comparison and CLI steps. This Space is read-only; it has no paid-compute launch action.")
        gr.Dataframe(value=plot_readiness(item), headers=["Evidence item", "Status"], interactive=False)
        if item.get("results_summary"):
            gr.Markdown(item["results_summary"])
        if item.get("verdict_evidence"):
            gr.Markdown(item["verdict_evidence"])
        if item.get("agent_trace_url"):
            gr.Markdown(f"[Sanitized agent trace]({item['agent_trace_url']})")
        if item.get("explainer_url"):
            gr.Markdown(f"[Interactive Explainer]({item['explainer_url']})")
    return demo


if __name__ == "__main__":
    build().launch()
