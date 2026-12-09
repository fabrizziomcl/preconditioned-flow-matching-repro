# Explainer evidence

Place one sanitized run folder per actual execution in `data/runs`. The app looks for:

```
data/runs/<run-id>/manifest.json
data/runs/<run-id>/<variant>/samples/grid.png
data/runs/<run-id>/<variant>/samples/timing.json
data/runs/<run-id>/<variant>/samples/metrics.json
```

Variant IDs: `matched`, `nf`, `fm`, and optionally `small`. The manifest uses `profile`, `status`, and `variants.<variant>.parameters`. When present, `variants.<variant>.points.<budget>` supplies relative `metrics`, `timing`, and `grid` paths for each of `common`, `matched-nfe`, and `native`. The paths shown above are the fallback for a common-only run without point metadata. The chart is withheld when available rows differ in hardware or timing benchmark conditions. Measured timing fields include `main_ms`, `inverse_ms`, `decode_ms`, `end_to_end_ms`, `samples_per_second`, `gpu`, `main_nfe`, and `inverse_nfe`. All latency fields refer to measured inference batches. A reduced smoke run is never presented as reproduction evidence.

A `calibration` run may contain only timing points and a manifest. This is engineering evidence, not a quality comparison. No sample images or metric values are inferred for missing fields.
