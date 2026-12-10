"""Independent evaluation of decoded MNIST images; not the authors' metric code."""
from __future__ import annotations

import argparse
import hashlib
import json
import platform
import time
from urllib.parse import urlparse
from collections import Counter
from pathlib import Path

import numpy as np


def _matrix(a):
    a = np.asarray(a, dtype=np.float64, order="C")
    if a.ndim != 2 or len(a) < 2 or not np.isfinite(a).all():
        raise ValueError("expected a finite 2D matrix with at least two observations")
    return a


def _d2(a, b):
    out = (a * a).sum(1)[:, None] + (b * b).sum(1)[None, :] - 2 * (a @ b.T)
    return np.maximum(out, 0, out=out)


def frechet(real, generated):
    """Gaussian Fréchet distance with unbiased covariance and PSD eigensolver.

    For high dimension and few samples, use the equivalent nuclear norm of
    centered cross-products instead of taking a large rank-deficient sqrt.
    """
    x, y = _matrix(real), _matrix(generated)
    if x.shape[1] != y.shape[1]:
        raise ValueError("features must have the same dimension")
    mu_x, mu_y = x.mean(0), y.mean(0)
    a, b = (x - mu_x) / np.sqrt(len(x) - 1), (y - mu_y) / np.sqrt(len(y) - 1)
    tr = (a * a).sum() + (b * b).sum()
    if max(len(x), len(y)) <= a.shape[1]:
        cross = np.linalg.svd(a @ b.T, compute_uv=False).sum()
    else:
        c, d = a.T @ a, b.T @ b
        eigen, vec = np.linalg.eigh(c)
        root = (vec * np.sqrt(np.maximum(eigen, 0))) @ vec.T
        middle = root @ d @ root
        eigen = np.linalg.eigvalsh((middle + middle.T) * 0.5)
        atol = np.finfo(np.float64).eps * len(eigen) * max(float(eigen.max()), 0.0)
        cross = np.sqrt(np.where(eigen > atol, eigen, 0)).sum()
    value = np.square(mu_x - mu_y).sum() + tr - 2 * cross
    if value < -1e-7 * max(tr, 1.0):
        raise ArithmeticError(f"unstable Fréchet distance: {value}")
    return max(float(value), 0.0)


def rbf_bandwidth(real, seed=42, pair_count=16384):
    """Reference-only median nonzero Euclidean distance, shared across variants."""
    x = _matrix(real)
    rng = np.random.default_rng(seed)
    i = rng.integers(len(x), size=pair_count)
    j = (i + rng.integers(1, len(x), size=pair_count)) % len(x)
    d2 = np.concatenate([np.square(x[i[k:k+512]] - x[j[k:k+512]]).sum(1)
                         for k in range(0, pair_count, 512)])
    if not (d2 > 0).any():
        raise ValueError("all real feature pairs are identical; no RBF bandwidth")
    return float(np.sqrt(np.median(d2[d2 > 0])))


def mmd_squared(real, generated, bandwidth, chunk=512):
    """Unbiased two-sample MMD² (U-statistic), including valid negative estimates."""
    x, y = _matrix(real), _matrix(generated)
    if not np.isfinite(bandwidth) or bandwidth <= 0 or chunk < 1:
        raise ValueError("invalid bandwidth or chunk size")
    inv = -0.5 / bandwidth**2

    def kernel_sum(a, b, exclude_diagonal):
        result = 0.0
        for i in range(0, len(a), chunk):
            for j in range(0, len(b), chunk):
                dist = _d2(a[i:i+chunk], b[j:j+chunk])
                np.exp(inv * dist, out=dist)
                if exclude_diagonal and i == j:
                    np.fill_diagonal(dist, 0.0)
                result += dist.sum(dtype=np.float64)
        return result

    n, m = len(x), len(y)
    return float(kernel_sum(x, x, True) / (n * (n - 1))
                 + kernel_sum(y, y, True) / (m * (m - 1))
                 - 2 * kernel_sum(x, y, False) / (n * m))


def improved_pr(real, generated, k=3, chunk=512):
    """Kynkäänniemi et al. (2019): membership in closed k-NN balls."""
    x, y = _matrix(real), _matrix(generated)
    if not 1 <= k < min(len(x), len(y)) or chunk < 1:
        raise ValueError("require 1 <= k < each sample count and positive chunk")

    def radii(a):
        answer = np.empty(len(a))
        for i in range(0, len(a), chunk):
            rows = a[i:i+chunk]
            nearest = np.full((len(rows), k), np.inf)
            for j in range(0, len(a), chunk):
                dist = _d2(rows, a[j:j+chunk])
                if i == j:
                    np.fill_diagonal(dist, np.inf)
                nearest = np.partition(np.concatenate((nearest, dist), axis=1), k-1, axis=1)[:, :k]
            answer[i:i+len(rows)] = nearest.max(1)
        return answer

    def covered(query, centers, radius):
        total = 0
        for i in range(0, len(query), chunk):
            rows = query[i:i+chunk]
            hits = np.zeros(len(rows), dtype=bool)
            for j in range(0, len(centers), chunk):
                if hits.all():
                    break
                d2 = _d2(rows[~hits], centers[j:j+chunk])
                r = radius[j:j+d2.shape[1]]
                # Tolerance handles roundoff at closed ball boundaries only.
                hits[~hits] = (d2 <= r + 1e-12 * np.maximum(1.0, r)).any(1)
            total += hits.sum()
        return float(total / len(query))

    return covered(y, x, radii(x)), covered(x, y, radii(y))


def _images(path):
    if path.is_dir():
        from PIL import Image

        files = sorted(path.rglob("*.png"))
        if not files:
            raise ValueError(f"no PNGs in {path}")
        rows = []
        for file in files:
            with Image.open(file) as im:
                if im.size != (28, 28):
                    raise ValueError(f"{file} is not an individual 28x28 decoded image")
                rows.append(np.array(im.convert("L")))
        return np.stack(rows)
    return np.load(path, allow_pickle=False, mmap_mode="r")


def _layout(images):
    x = np.asarray(images)
    if x.ndim == 4 and x.shape[1] == 1:
        x = x[:, 0]
    elif x.ndim == 4 and x.shape[-1] == 1:
        x = x[..., 0]
    if x.ndim != 3 or x.shape[1:] != (28, 28):
        raise ValueError(f"expected [N,28,28] or single-channel NCHW/NHWC; got {x.shape}")
    if x.dtype == np.uint8:
        return x.astype(np.float32) / 255.0
    x = x.astype(np.float32)
    if not np.isfinite(x).all() or x.min() < 0 or x.max() > 1:
        raise ValueError("decoded pixels must be uint8 or float in [0,1]")
    return x


def _select(n, cap, rng, labels=None):
    if cap is None:
        cap = n
    if cap < 2 or cap > n:
        raise ValueError(f"requested {cap} samples, have {n}")
    if labels is None:
        return rng.permutation(n)[:cap]
    labels = np.asarray(labels)
    if labels.shape != (n,) or not np.issubdtype(labels.dtype, np.integer):
        raise ValueError("label file must be a length-N integer array")
    if (labels < 0).any() or (labels > 9).any() or cap % 10 != 0:
        raise ValueError("balanced digit sampling requires labels 0..9 and a multiple of 10")
    pools = [np.flatnonzero(labels == digit) for digit in range(10)]
    if min(map(len, pools)) < cap // 10:
        raise ValueError("insufficient examples in at least one digit class")
    return rng.permutation(np.concatenate([rng.permutation(p)[:cap//10] for p in pools]))


def _features(real, generated, smoke, device, batch_size):
    if smoke:
        from scipy.fft import dctn

        def dct(x):
            return dctn(x, axes=(1, 2), norm="ortho")[:, :7, :7].reshape(len(x), -1)
        return dct(real), dct(generated), {
            "name": "DCT 7x7 low-frequency coefficients (including DC)",
            "dimensions": 49, "execution_device": "cpu", "decode_input": "28x28 grayscale [0,1]",
        }

    import torch
    import torchvision
    from torchvision.models import Inception_V3_Weights, inception_v3

    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    accelerator = torch.device(device)
    weights = Inception_V3_Weights.IMAGENET1K_V1
    model = inception_v3(weights=weights, progress=False).eval().to(accelerator)
    weights_file = Path(torch.hub.get_dir()) / "checkpoints" / Path(urlparse(weights.url).path).name
    with weights_file.open("rb") as stream:
        weights_sha256 = hashlib.file_digest(stream, "sha256").hexdigest()
    if weights_sha256 != "0cc3c7bd75056d25e46cba549dc184522069b81e9787eff6df84f397bd52a5ef":
        raise ValueError("Inception-v3 weights do not match the pinned SHA-256")
    model.fc = torch.nn.Identity()
    transform = weights.transforms()

    @torch.inference_mode()
    def encode(x):
        out = []
        for i in range(0, len(x), batch_size):
            batch = torch.from_numpy(x[i:i+batch_size, None]).to(accelerator)
            out.append(model(transform(batch.repeat(1, 3, 1, 1))).cpu().numpy())
        return np.concatenate(out)

    metadata = {
        "name": "torchvision Inception-v3 avgpool (pre-classifier)",
        "weights": weights.name, "weights_url": weights.url, "weights_sha256": weights_sha256,
        "dimensions": 2048,
        "decode_input": "28x28 grayscale [0,1] replicated into RGB",
        "preprocess": str(transform), "execution_device": str(accelerator),
        "versions": {"torch": str(torch.__version__), "torchvision": torchvision.__version__},
    }
    return encode(real), encode(generated), metadata


def _digest(a):
    a = np.ascontiguousarray(a)
    return hashlib.sha256(memoryview(a).cast("B")).hexdigest()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--images", type=Path, required=True, help="decoded .npy or tree of 28x28 PNGs")
    p.add_argument("--labels", type=Path, help=".npy generated class conditioning labels, in image order")
    p.add_argument("--data-dir", type=Path, default=Path("data/mnist"))
    p.add_argument("--reference", type=Path, help="override MNIST with decoded .npy or PNG directory")
    p.add_argument("--reference-labels", type=Path, help="optional .npy labels with --reference")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="auto")
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--samples", type=int, default=1000, help="generated sample count; also reference count unless overridden")
    p.add_argument("--reference-samples", type=int, help="reference count; defaults to --samples")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--k", type=int, default=3)
    p.add_argument("--chunk", type=int, default=512)
    p.add_argument("--smoke", action="store_true", help="cheap DCT metrics, plumbing only")
    args = p.parse_args()
    start = time.perf_counter()
    labels = np.load(args.labels, allow_pickle=False) if args.labels else None
    generated_images = _images(args.images)

    if args.reference:
        real_images = _images(args.reference)
        real_labels = np.load(args.reference_labels, allow_pickle=False) if args.reference_labels else None
        split = "explicit local reference; caller must document provenance"
    else:
        if args.reference_labels:
            p.error("--reference-labels requires --reference")
        from torchvision.datasets import MNIST
        mnist = MNIST(args.data_dir, train=False, download=True)
        real_images, real_labels, split = mnist.data.numpy(), mnist.targets.numpy(), "torchvision MNIST test"
    reference_samples = args.reference_samples if args.reference_samples is not None else args.samples
    if args.batch_size < 1 or args.chunk < 1 or not 1 <= args.k < min(args.samples, reference_samples):
        p.error("require positive batch/chunk and k smaller than the sample count")
    ri = _select(len(real_images), reference_samples, np.random.default_rng(args.seed), real_labels)
    gi = _select(len(generated_images), args.samples, np.random.default_rng(args.seed + 1), labels)
    real, generated = _layout(real_images[ri]), _layout(generated_images[gi])
    xf, yf, extractor = _features(real, generated, args.smoke, args.device, args.batch_size)
    sigma = rbf_bandwidth(xf, args.seed)
    prep_time = time.perf_counter() - start
    precision, recall = improved_pr(xf, yf, args.k, args.chunk)
    metrics = {
        "fid": frechet(xf, yf), "mmd_squared": mmd_squared(xf, yf, sigma, args.chunk),
        "precision": precision, "recall": recall,
    }
    meta = {
        "protocol": "smoke/independent-dct" if args.smoke else "independent/inception-v3-imagenet",
        "paper_protocol": False,
        "paper_comparability": ("Execution test only; not scientific evidence." if args.smoke else
            "Independent extractor/settings; compare variant rankings, not numerical equality with Table 1. "
            "Upstream training can include MNIST test, so these are reference images, not necessarily held out."),
        "metrics": metrics,
        "extractor": extractor,
        "reference_split": split,
        "reference_population": len(real_images), "generated_population": len(generated_images),
        "n_reference": len(xf), "n_generated": len(yf), "evaluation_seed": args.seed,
        "reference_selection": "balanced by digit" if real_labels is not None else "unstratified",
        "generated_selection": "balanced by conditioning label" if labels is not None else "unstratified",
        "generated_conditioning_histogram": dict(Counter(map(str, labels[gi]))) if labels is not None else None,
        "reference_conditioning_histogram": dict(Counter(map(str, real_labels[ri]))) if real_labels is not None else None,
        "reference_indices_sha256": _digest(ri), "generated_indices_sha256": _digest(gi),
        "reference_pixels_sha256": _digest(real), "generated_pixels_sha256": _digest(generated),
        "fid_settings": {"covariance_ddof": 1, "precision": "float64", "finite_sample_correction": False},
        "mmd_settings": {
            "estimator": "unbiased MMD-squared U statistic (can be negative)", "kernel": "single Gaussian RBF",
            "bandwidth_sigma": sigma,
            "bandwidth_rule": "median nonzero reference-only Euclidean distance, deterministic 16384 sampled pairs",
            "reported_scaling": 1,
        },
        "pr_settings": {"method": "Kynkäänniemi et al. (2019)", "radii": "exact Euclidean kNN, excluding self", "k": args.k},
        "timing_s": {"feature_pipeline": prep_time, "total_metrics": time.perf_counter() - start},
        "versions": {"python": platform.python_version(), "numpy": np.__version__},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(meta, indent=2, allow_nan=False) + "\n")
    print(json.dumps(metrics, allow_nan=False))


if __name__ == "__main__":
    main()
