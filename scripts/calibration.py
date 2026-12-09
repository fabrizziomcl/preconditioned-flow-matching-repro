"""Non-evidentiary instrumentation over the pinned release's fit path."""
from itertools import islice
from statistics import median
from time import perf_counter


class LimitedLoader:
    """Keep batch contents/shape and sampler; restrict only yielded batches."""
    def __init__(self, loader, cap):
        self.loader, self.cap = loader, cap

    def __len__(self):
        return min(len(self.loader), self.cap)

    def __iter__(self):
        return islice(self.loader, self.cap)

    def __getattr__(self, key):
        return getattr(self.loader, key)


class Calibration:
    def __init__(self, torch, mnist, runtime_module, options):
        self.torch, self.mnist, self.runtime_module = torch, mnist, runtime_module
        self.options = options
        self.current = None

    def install(self):
        mnist, upstream_runtime, torch = self.mnist, self.runtime_module, self.torch
        original_fit = mnist.fit
        original_loader = upstream_runtime.Runtime.loader
        original_optimizer = upstream_runtime._configure_optimizer

        def loader(runtime, dataset, batch_size, workers, **kwargs):
            d = original_loader(runtime, dataset, batch_size, workers, **kwargs)
            tag = self.current
            if tag is None or kwargs.get("shuffle"):
                return d
            # VAE validation and FM encoder cache are the only non-shuffled
            # data loads during instrumented training. Their data are not scored.
            if tag["stage"] in {"shared_vae", "fm_flow"}:
                cap = self.options["nontraining_batches"]
                tag.setdefault("capped_nontraining_loads", []).append(
                    {"batch_size": batch_size, "available_batches": len(d), "cap": cap}
                )
                return LimitedLoader(d, cap)
            return d

        def optimizer(model, settings, duration):
            opt, scheduler = original_optimizer(model, settings, duration)
            record = self.current
            if record is not None and "training" in record:
                def completed(_opt, _args, _kwargs):
                    train = record["training"]
                    sync(record)
                    t = perf_counter() - train.pop("_step_started")
                    train["completed_optimizer_steps"] += 1
                    train["step_seconds_model_and_optimizer"].append(t)
                opt.register_step_post_hook(completed)
            return opt, scheduler

        def sync(record):
            device = record["_device"]
            if device.type == "cuda":
                torch.cuda.synchronize(device)

        def fit(model, settings, config, runtime, stage, loss_for_batch, **kwargs):
            record = self.current
            if record is None:
                return original_fit(model, settings, config, runtime, stage, loss_for_batch, **kwargs)
            options = self.options
            loader = kwargs["loader"]
            if loader is None:
                raise RuntimeError("Calibration expects the released single-process MNIST batch loaders")
            full_batches = len(loader)
            if record["stage"] == "fm_flow":
                # FM cache is deliberately capped; restore the full batch count
                # for the released train+test dataset projection, not for execution.
                full_batches = 70000 // settings["batch_size"]
            full = settings.get("steps", settings.get("epochs", 0) * full_batches)
            steps = options["optimizer_steps"]
            train = {
                "original_batch_size": settings["batch_size"],
                "actual_batch_sizes": [],
                "planned_optimizer_steps": steps,
                "completed_optimizer_steps": 0,
                "step_seconds_model_and_optimizer": [],
                "pinned_full_optimizer_steps": full,
                "pinned_full_batches_per_pass": full_batches,
                "timing_caveat": "Includes synchronized forward/loss/backward/optimizer. Excludes data loading, post-step EMA, validation, and checkpoint I/O.",
            }
            record["training"] = train
            record["_device"] = runtime.device
            override = {**settings, "steps": steps, "save_every": steps, "log_every": steps, "save_at": []}
            evaluate = kwargs.get("evaluate")
            if evaluate is not None:
                def final_only(m, index):
                    if index == steps:
                        sync(record)
                        start = perf_counter()
                        result = evaluate(m, index)
                        sync(record)
                        elapsed = perf_counter() - start
                        capped = next(x for x in record["capped_nontraining_loads"])
                        record["validation_calibration"] = {
                            "measured_seconds": elapsed,
                            "measured_batches": capped["cap"],
                            "pinned_full_batches_per_validation": capped["available_batches"],
                            "projected_full_validation_seconds": elapsed * capped["available_batches"] * settings["epochs"] / capped["cap"],
                        }
                        return result
                    return {kwargs["best_metric"]: float("inf")}
                kwargs["evaluate"] = final_only

            def timed_loss(m, batch):
                sync(record)
                train["_step_started"] = perf_counter()
                train["actual_batch_sizes"].append(len(batch[0]))
                return loss_for_batch(m, batch)

            return original_fit(model, override, config, runtime, stage, timed_loss, **kwargs)

        upstream_runtime.Runtime.loader = loader
        upstream_runtime._configure_optimizer = optimizer
        mnist.fit = fit

    def begin(self, row, device):
        self.current = row
        row["_device"] = device
        if device.type == "cuda":
            self.torch.cuda.reset_peak_memory_stats(device)

    def finish(self, row):
        device = row.pop("_device")
        if device.type == "cuda":
            row["cuda_peak_allocated_bytes"] = self.torch.cuda.max_memory_allocated(device)
            row["cuda_peak_reserved_bytes"] = self.torch.cuda.max_memory_reserved(device)
            row["cuda_total_device_bytes"] = self.torch.cuda.get_device_properties(device).total_memory
        training = row.get("training")
        if training is not None:
            training.pop("_step_started", None)
            steady = training["step_seconds_model_and_optimizer"][self.options["warmup_steps"]:]
            if len(steady) >= 2:
                med = median(steady)
                training["steady_model_and_optimizer_seconds_per_step"] = med
                training["projected_model_and_optimizer_seconds"] = med * training["pinned_full_optimizer_steps"]
        self.current = None
