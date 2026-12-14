---
title: What changes when we precondition a flow?
emoji: 🔬
colorFrom: indigo
colorTo: green
sdk: gradio
sdk_version: 5.49.1
python_version: "3.11"
app_file: app.py
pinned: false
---

# What changes when we precondition a flow?

Browse Table 1 from [Preconditioned Flow Matching (v5)](https://arxiv.org/html/2603.02337v5#S5.T1), then compare decoded MNIST samples and measured quality–cost tradeoffs when run evidence is present. No model training or inference runs from this Space. Paper results and reproduction measurements remain separate.

## Running locally

Use a Python 3.11 environment, then run `pip install -r requirements.txt && python app.py` in this directory. To display a run, put its sanitized evidence under `data/runs/<run-id>/` with the structure described in `data/README.md`.

## Personal note

<!-- Written by the participant before publication. -->
