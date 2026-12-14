"""Check the reported gaps using just the CSVs and Python's standard library."""
from pathlib import Path
from statistics import mean
import csv
import math

DATA = Path(__file__).resolve().parents[1] / "docs" / "data"


def rows(name):
    with (DATA / name).open() as f:
        return list(csv.DictReader(f))


def gap(af, bp):
    return 100 * (af / bp - 1)


def check(name, observed, expected):
    if not math.isclose(observed, expected, abs_tol=.005):
        raise ValueError(f"{name}: calculated {observed}, expected {expected}")
    print(f"{name}: +{observed:.2f}%")


for row in rows("af124-100x.csv"):
    check("AF-124M " + row["horizon_x"] + "x",
          gap(float(row["af_bpb"]), float(row["bp_c100_bpb"])), float(row["gap_percent"]))
for row in rows("af3b-1x.csv"):
    if row["metric"] == "dev_bpb":
        check("AF-3B step " + row["last_step"], gap(float(row["af"]), float(row["backprop"])),
              float(row["gap_percent"]))
runs = [r for r in rows("af124-five-way.csv") if r["step"] == "10000"]
def score(name):
    selected = [r for r in runs if r["method"] == name]
    if sorted(r["seed"] for r in selected) != ["100", "101"]:
        raise ValueError("Need both seeds exactly once for " + name)
    return mean(float(r["bpb"]) for r in selected)
for method, expected in [("Raw K10", 20.05), ("K10 without replay", 7.02),
                         ("K10 with replay", 6.24), ("ProxyProp-style", 8.02)]:
    check(method, gap(score(method), score("Backprop")), expected)
