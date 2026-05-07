"""
Nested Virtualisation CV Benchmark
====================================
Tests image processing performance across virtualisation layers.
Run this script on bare metal, L1 VM (Ubuntu on Windows), and L2 VM (Windows on Ubuntu)
to compare the effect of virtualisation on CV workloads.

Usage:
    python virt_cv_benchmark.py --image path/to/image.jpg --runs 10 --output results.json
    python virt_cv_benchmark.py --generate-test-image   # Creates a synthetic test image
    python virt_cv_benchmark.py --compare results_bare.json results_l1.json results_l2.json
"""

import cv2
import numpy as np
import time
import json
import argparse
import platform
import os
import sys
from pathlib import Path
from datetime import datetime


# ──────────────────────────────────────────────
# Utility helpers
# ──────────────────────────────────────────────

def get_env_info() -> dict:
    """Collect environment metadata for comparison."""
    return {
        "timestamp": datetime.now().isoformat(),
        "platform": platform.system(),
        "platform_version": platform.version(),
        "machine": platform.machine(),
        "processor": platform.processor(),
        "python_version": platform.python_version(),
        "opencv_version": cv2.__version__,
        "cpu_count": os.cpu_count(),
    }


def timer(func):
    """Decorator: returns (result, elapsed_ms)."""
    def wrapper(*args, **kwargs):
        start = time.perf_counter()
        result = func(*args, **kwargs)
        elapsed = (time.perf_counter() - start) * 1000  # ms
        return result, elapsed
    return wrapper


# ──────────────────────────────────────────────
# Individual CV operations (each returns elapsed ms)
# ──────────────────────────────────────────────

def bench_imread(path: str, runs: int) -> list[float]:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        img = cv2.imread(path)
        times.append((time.perf_counter() - t0) * 1000)
    assert img is not None, f"Could not read image: {path}"
    return times


def bench_resize(img: np.ndarray, runs: int) -> list[float]:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.resize(img, (640, 480), interpolation=cv2.INTER_LINEAR)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_grayscale(img: np.ndarray, runs: int) -> list[float]:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_gaussian_blur(img: np.ndarray, runs: int) -> list[float]:
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.GaussianBlur(img, (15, 15), 0)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_canny(img: np.ndarray, runs: int) -> list[float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.Canny(gray, 100, 200)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_threshold(img: np.ndarray, runs: int) -> list[float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_dft(img: np.ndarray, runs: int) -> list[float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY).astype(np.float32)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.dft(gray, flags=cv2.DFT_COMPLEX_OUTPUT)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_feature_detection(img: np.ndarray, runs: int) -> list[float]:
    """ORB feature detection — CPU-intensive."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    orb = cv2.ORB_create(nfeatures=500)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        orb.detectAndCompute(gray, None)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_morphology(img: np.ndarray, runs: int) -> list[float]:
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.morphologyEx(gray, cv2.MORPH_OPEN, kernel)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_hough_lines(img: np.ndarray, runs: int) -> list[float]:
    edges = cv2.Canny(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 50, 150)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.HoughLinesP(edges, 1, np.pi / 180, threshold=80,
                        minLineLength=30, maxLineGap=10)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_contours(img: np.ndarray, runs: int) -> list[float]:
    _, binary = cv2.threshold(
        cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), 127, 255, cv2.THRESH_BINARY)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.findContours(binary, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_histogram(img: np.ndarray, runs: int) -> list[float]:
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.calcHist([gray], [0], None, [256], [0, 256])
        times.append((time.perf_counter() - t0) * 1000)
    return times


def bench_warp_perspective(img: np.ndarray, runs: int) -> list[float]:
    h, w = img.shape[:2]
    src_pts = np.float32([[0, 0], [w, 0], [w, h], [0, h]])
    dst_pts = np.float32([[50, 50], [w - 50, 20], [w - 30, h - 40], [20, h - 30]])
    M = cv2.getPerspectiveTransform(src_pts, dst_pts)
    times = []
    for _ in range(runs):
        t0 = time.perf_counter()
        cv2.warpPerspective(img, M, (w, h))
        times.append((time.perf_counter() - t0) * 1000)
    return times


# ──────────────────────────────────────────────
# Stats helper
# ──────────────────────────────────────────────

def stats(times: list[float]) -> dict:
    arr = np.array(times)
    return {
        "mean_ms":   round(float(arr.mean()), 4),
        "median_ms": round(float(np.median(arr)), 4),
        "std_ms":    round(float(arr.std()), 4),
        "min_ms":    round(float(arr.min()), 4),
        "max_ms":    round(float(arr.max()), 4),
        "raw_ms":    [round(t, 4) for t in times],
    }


# ──────────────────────────────────────────────
# Main benchmark runner
# ──────────────────────────────────────────────

BENCHMARKS = {
    "imread":            bench_imread,           # special: takes path
    "resize":            bench_resize,
    "grayscale":         bench_grayscale,
    "gaussian_blur":     bench_gaussian_blur,
    "canny":             bench_canny,
    "threshold":         bench_threshold,
    "dft":               bench_dft,
    "orb_features":      bench_feature_detection,
    "morphology":        bench_morphology,
    "hough_lines":       bench_hough_lines,
    "contours":          bench_contours,
    "histogram":         bench_histogram,
    "warp_perspective":  bench_warp_perspective,
}


def run_benchmarks(image_path: str, runs: int, label: str = "unknown") -> dict:
    print(f"\n{'='*60}")
    print(f"  Nested Virtualisation CV Benchmark")
    print(f"  Layer label : {label}")
    print(f"  Image       : {image_path}")
    print(f"  Runs/test   : {runs}")
    print(f"{'='*60}\n")

    img = cv2.imread(image_path)
    if img is None:
        raise FileNotFoundError(f"Cannot read image: {image_path}")

    h, w, c = img.shape
    file_size_kb = Path(image_path).stat().st_size / 1024
    print(f"  Image size  : {w}x{h}, {c} channels, {file_size_kb:.1f} KB\n")

    results = {
        "label":       label,
        "env":         get_env_info(),
        "image_info":  {"path": image_path, "width": w, "height": h,
                        "channels": c, "size_kb": round(file_size_kb, 2)},
        "runs":        runs,
        "benchmarks":  {},
    }

    width = max(len(k) for k in BENCHMARKS) + 2
    print(f"  {'Operation':<{width}}  {'Mean (ms)':>10}  {'Std (ms)':>9}  {'Min':>8}  {'Max':>8}")
    print(f"  {'-'*width}  {'-'*10}  {'-'*9}  {'-'*8}  {'-'*8}")

    for name, fn in BENCHMARKS.items():
        try:
            if name == "imread":
                times = fn(image_path, runs)
            else:
                times = fn(img, runs)
            s = stats(times)
            results["benchmarks"][name] = s
            print(f"  {name:<{width}}  {s['mean_ms']:>10.3f}  {s['std_ms']:>9.3f}"
                  f"  {s['min_ms']:>8.3f}  {s['max_ms']:>8.3f}")
        except Exception as e:
            print(f"  {name:<{width}}  ERROR: {e}")
            results["benchmarks"][name] = {"error": str(e)}

    print()
    return results


# ──────────────────────────────────────────────
# Comparison report
# ──────────────────────────────────────────────

def compare_results(result_files: list[str]):
    datasets = []
    for f in result_files:
        with open(f) as fh:
            datasets.append(json.load(fh))

    ops = list(datasets[0]["benchmarks"].keys())
    labels = [d["label"] for d in datasets]

    print(f"\n{'='*70}")
    print("  VIRTUALISATION PERFORMANCE COMPARISON")
    print(f"  Layers: {' | '.join(labels)}")
    print(f"{'='*70}\n")

    col = 22
    header = f"  {'Operation':<{col}}" + "".join(f"  {l:>12}" for l in labels)
    print(header)
    print("  " + "-" * (col + 14 * len(labels)))

    for op in ops:
        row = f"  {op:<{col}}"
        base = None
        for d in datasets:
            b = d["benchmarks"].get(op, {})
            mean = b.get("mean_ms")
            if mean is None:
                row += f"  {'ERR':>12}"
            else:
                if base is None:
                    base = mean
                    row += f"  {mean:>10.3f}ms"
                else:
                    overhead = ((mean - base) / base) * 100
                    sign = "+" if overhead >= 0 else ""
                    row += f"  {mean:>7.3f}ms({sign}{overhead:.1f}%)"
        print(row)

    print(f"\n  * Overhead % is relative to '{labels[0]}' (baseline)\n")


# ──────────────────────────────────────────────
# Synthetic test image generator
# ──────────────────────────────────────────────

def generate_test_image(path: str = "test_image.jpg", size: tuple = (1920, 1080)):
    """Generate a rich synthetic image good for all CV tests."""
    w, h = size
    img = np.zeros((h, w, 3), dtype=np.uint8)

    # gradient background
    for y in range(h):
        img[y, :] = [int(y / h * 80), int(y / h * 120), int(180 - y / h * 100)]

    # random geometric shapes
    rng = np.random.default_rng(42)
    for _ in range(80):
        pt1 = tuple(rng.integers([0, 0], [w, h]))
        pt2 = tuple(rng.integers([0, 0], [w, h]))
        color = tuple(int(c) for c in rng.integers(50, 255, 3))
        cv2.rectangle(img, pt1, pt2, color, -1)

    for _ in range(60):
        center = tuple(rng.integers([0, 0], [w, h]))
        radius = int(rng.integers(10, 120))
        color = tuple(int(c) for c in rng.integers(50, 255, 3))
        cv2.circle(img, center, radius, color, -1)

    # edges/lines for Hough
    for _ in range(40):
        pt1 = tuple(rng.integers([0, 0], [w, h]))
        pt2 = tuple(rng.integers([0, 0], [w, h]))
        cv2.line(img, pt1, pt2, (255, 255, 255), 2)

    # add noise
    noise = rng.integers(0, 30, img.shape, dtype=np.uint8)
    img = cv2.add(img, noise)

    cv2.imwrite(path, img, [cv2.IMWRITE_JPEG_QUALITY, 95])
    print(f"Generated test image → {path}  ({w}x{h})")
    return path


# ──────────────────────────────────────────────
# CLI
# ──────────────────────────────────────────────

def main():
    parser = argparse.ArgumentParser(
        description="CV benchmark for nested virtualisation experiments")

    parser.add_argument("--image", type=str,
                        help="Path to input image")
    parser.add_argument("--runs", type=int, default=20,
                        help="Number of repetitions per benchmark (default: 20)")
    parser.add_argument("--label", type=str, default="unknown",
                        help="Layer label e.g. bare_metal, l1_vm, l2_vm")
    parser.add_argument("--output", type=str,
                        help="Save results to JSON file")
    parser.add_argument("--generate-test-image", action="store_true",
                        help="Generate a synthetic test image and exit")
    parser.add_argument("--compare", nargs="+", metavar="JSON",
                        help="Compare two or more result JSON files")
    parser.add_argument("--image-size", type=str, default="1920x1080",
                        help="Size for generated test image e.g. 1920x1080")

    args = parser.parse_args()

    # ── generate test image ──
    if args.generate_test_image:
        w, h = map(int, args.image_size.split("x"))
        generate_test_image("test_image.jpg", (w, h))
        return

    # ── comparison mode ──
    if args.compare:
        compare_results(args.compare)
        return

    # ── benchmark mode ──
    if not args.image:
        print("No image specified. Generating synthetic test image...")
        img_path = generate_test_image()
    else:
        img_path = args.image

    results = run_benchmarks(img_path, args.runs, args.label)

    if args.output:
        with open(args.output, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results saved → {args.output}")
    else:
        # auto-save with label
        out = f"results_{args.label}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.json"
        with open(out, "w") as f:
            json.dump(results, f, indent=2)
        print(f"Results auto-saved → {out}")


if __name__ == "__main__":
    main()
