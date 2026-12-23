"""Timing helpers for the 30-series notebooks: numpy, Pillow and the
standard library only, so every environment here can import them."""

import csv
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

DATA = Path(
    r"D:\images\tnia-python-images\imagesc\2026_12_22_potato_starch_eyepiece"
)
RESULTS = Path(__file__).parent / "results"
COLUMNS = [
    "method", "image", "objects", "runs",
    "warmup_s", "average_s", "fastest_s", "slowest_s", "error",
]


def load_image(name):
    """RGB uint8 (Y, X, 3), EXIF rotation applied, as Fiji opens it."""
    image = ImageOps.exif_transpose(Image.open(DATA / name))
    return np.asarray(image.convert("RGB"))


def count(labels):
    """Objects in a label image, background 0."""
    return len(np.unique(labels[labels > 0]))


def time_methods(methods, run, image_name, runs=5):
    """For each (name, settings): run(name, settings) once to warm up, then
    `runs` times, timed. One row per method; a failure goes in `error`."""
    rows = []
    for name, settings in methods:
        row = dict.fromkeys(COLUMNS, "")
        row.update(method=name, image=image_name, objects=0, runs=runs)
        try:
            print(f"{name}: warm-up", flush=True)
            start = time.perf_counter()
            labels = run(name, settings)
            row["warmup_s"] = time.perf_counter() - start
            times = []
            for k in range(runs):
                print(f"{name}: run {k + 1} of {runs}", flush=True)
                start = time.perf_counter()
                labels = run(name, settings)
                times.append(time.perf_counter() - start)
            row.update(
                objects=count(np.asarray(labels)),
                average_s=sum(times) / len(times),
                fastest_s=min(times),
                slowest_s=max(times),
            )
        except Exception as problem:  # one failure must not stop the rest
            row["error"] = repr(problem)
            print(f"{name} failed: {problem!r}", flush=True)
        rows.append(row)
    return rows


def _cell(value):
    return f"{value:.2f}" if isinstance(value, float) else str(value)


def show(rows):
    """Print the rows as a table."""
    header = ["method", "objects", "warmup_s", "average_s", "fastest_s",
              "slowest_s", "error"]
    table = [header] + [[_cell(r[c]) for c in header] for r in rows]
    widths = [max(len(line[k]) for line in table) for k in range(len(header))]
    for line in table:
        print("  ".join(v.ljust(w) for v, w in zip(line, widths)))


def save(rows, name):
    """Write the rows to results/<name>.csv."""
    RESULTS.mkdir(exist_ok=True)
    path = RESULTS / f"{name}.csv"
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=COLUMNS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Saved {path}")


def load(name):
    """Rows from results/<name>.csv, or [] if it is not there yet."""
    path = RESULTS / f"{name}.csv"
    if not path.exists():
        return []
    with open(path, newline="") as f:
        return list(csv.DictReader(f))
