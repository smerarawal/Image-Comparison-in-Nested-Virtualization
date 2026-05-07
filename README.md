# Nested Virtualisation CV Benchmark

A benchmarking tool for quantifying the performance overhead of nested virtualisation on computer vision workloads. The script runs a suite of OpenCV operations across multiple virtualisation layers and produces structured JSON results that can be directly compared.

---

## Project Background

This project investigates the performance degradation introduced by nested virtualisation. The setup consists of three layers:

- **Bare metal** — the native Windows host
- **L1 VM** — Ubuntu installed on Windows (first virtualisation layer)
- **L2 VM** — Windows installed inside the Ubuntu VM (second virtualisation layer, nested)

The benchmark measures thirteen distinct computer vision operations on identical input images across all three layers. Results are collected as JSON and compared via a built-in reporting mode to isolate the overhead attributable to each virtualisation level.

---

## Requirements

- Python 3.9 or higher
- OpenCV with Python bindings
- NumPy

Install dependencies on all layers being tested:

```bash
pip install opencv-python numpy
```

---

## Usage

### Step 1 — Generate a test image

A synthetic test image is included to ensure all layers operate on identical input. Generate it once and copy the file to all VMs before running benchmarks.

```bash
python virt_cv_benchmark.py --generate-test-image
```

By default this produces `test_image.jpg` at 1920x1080. To specify a different resolution:

```bash
python virt_cv_benchmark.py --generate-test-image --image-size 3840x2160
```

### Step 2 — Run the benchmark on each layer

Execute the script on each environment, providing a distinct label for each. The label is embedded in the output JSON and used in the comparison report.

```bash
# On bare metal Windows
python virt_cv_benchmark.py --image test_image.jpg --label bare_metal --output results_bare.json

# On L1 VM (Ubuntu on Windows)
python virt_cv_benchmark.py --image test_image.jpg --label l1_ubuntu --output results_l1.json

# On L2 VM (Windows on Ubuntu)
python virt_cv_benchmark.py --image test_image.jpg --label l2_windows --output results_l2.json
```

The `--runs` flag controls how many repetitions are performed per operation. The default is 20. Higher values reduce the effect of transient load spikes on mean times.

```bash
python virt_cv_benchmark.py --image test_image.jpg --label bare_metal --runs 50 --output results_bare.json
```

### Step 3 — Compare results

Pass two or more result files to the comparison mode. The first file is treated as the baseline. All subsequent layers are reported with percentage overhead relative to it.

```bash
python virt_cv_benchmark.py --compare results_bare.json results_l1.json results_l2.json
```

---

## Benchmarked Operations

Each operation is chosen to stress a different aspect of CPU and memory performance, allowing the analysis to determine whether virtualisation overhead is uniform or concentrated in specific workload types.

| Operation | Description |
|---|---|
| `imread` | JPEG decode and disk read |
| `resize` | Linear interpolation, memory bandwidth |
| `grayscale` | Colour space conversion (BGR to gray) |
| `gaussian_blur` | Separable convolution, SIMD instructions |
| `canny` | Multi-stage edge detection pipeline |
| `threshold` | Per-pixel binary classification |
| `dft` | Discrete Fourier Transform, floating-point math |
| `orb_features` | ORB keypoint detection and descriptor extraction |
| `morphology` | Morphological opening with elliptical kernel |
| `hough_lines` | Probabilistic Hough line transform |
| `contours` | Connected component contour tracing |
| `histogram` | Greyscale intensity histogram computation |
| `warp_perspective` | Perspective warp, matrix multiply and interpolation |

---

## Output Format

Each result file is a JSON document with the following structure:

```json
{
  "label": "l1_ubuntu",
  "env": {
    "timestamp": "2025-01-15T14:32:00",
    "platform": "Linux",
    "platform_version": "...",
    "python_version": "3.11.2",
    "opencv_version": "4.9.0",
    "cpu_count": 4
  },
  "image_info": {
    "width": 1920,
    "height": 1080,
    "channels": 3,
    "size_kb": 312.4
  },
  "runs": 20,
  "benchmarks": {
    "gaussian_blur": {
      "mean_ms": 4.821,
      "median_ms": 4.790,
      "std_ms": 0.213,
      "min_ms": 4.612,
      "max_ms": 5.344,
      "raw_ms": [...]
    }
  }
}
```

The `raw_ms` array contains the individual timing for every run, enabling external statistical analysis if needed.

---

## Comparison Report Format

The comparison report prints each operation in a single row. The baseline layer shows the absolute mean in milliseconds. Each subsequent layer shows its absolute mean alongside the percentage overhead relative to the baseline.

```
  Operation              bare_metal      l1_ubuntu       l2_windows
  -----------------------------------------------------------------------
  imread               12.340ms    14.201ms(+15.1%)   19.882ms(+61.1%)
  gaussian_blur         4.821ms     5.103ms(+5.8%)     7.640ms(+58.5%)
  orb_features         38.402ms    41.200ms(+7.3%)    59.100ms(+53.9%)
```

---

## Methodology Notes

**Use identical hardware timing conditions.** Avoid running benchmarks while other processes are under heavy load. For fair comparison, record results on all layers within the same session where possible.

**Cold vs warm cache.** The first run of each operation is included in timing. If you want to exclude cold-cache effects, increase `--runs` so that early outliers are diluted in the mean. You can also examine the `raw_ms` arrays directly to observe warm-up behaviour.

**Hypervisor configuration matters.** Results will differ based on whether nested virtualisation is explicitly enabled in your hypervisor settings (Intel VT-x nested or AMD-V nested must be on for L2 to have hardware-assisted virtualisation rather than pure software emulation).

**OpenCV thread count.** By default OpenCV uses all available cores. For controlled experiments, fix the thread count before running:

```python
import cv2
cv2.setNumThreads(1)
```

Or set the environment variable before invoking the script:

```bash
OMP_NUM_THREADS=1 python virt_cv_benchmark.py ...
```

---

## File Reference

```
.
├── virt_cv_benchmark.py   # Main benchmark script
├── test_image.jpg         # Generated synthetic test image (after --generate-test-image)
├── results_bare.json      # Example output from bare metal run
├── results_l1.json        # Example output from L1 VM run
├── results_l2.json        # Example output from L2 VM run
└── README.md              # This file
```

---

## License

MIT
