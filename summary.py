"""Read raw correct counts and reproduce the figure and both tables using the standard library."""

import csv
import sys
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

SEEDS = (42, 123, 456)
CELLS = ("AAA", "BAA", "AAB", "BAB")
RADII = (0.2, 1.0, 3.0)


def read(path):
    groups = defaultdict(dict)
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            key = (
                int(row["seed"]),
                row["cell"],
                float(row["R"]),
                row["control"],
                int(row["rep"]),
            )
            tag = row["tag"]
            n = int(row["correct"])
            if tag in groups[key] or not 0 <= n <= 5000:
                raise ValueError((key, tag))
            groups[key][tag] = n
    expected = set()
    for seed, cell in product(SEEDS, CELLS):
        for r, ctrl in product(RADII, ("base", "common")):
            expected.add((seed, cell, r, ctrl, -1))
        for rep, ctrl in product(range(10), ("gaussian", "gaussian_common")):
            expected.add((seed, cell, 1.0, ctrl, rep))
    tags = {"".join(t) for t in product("NC", repeat=3)}
    if set(groups) != expected or any(set(q) != tags for q in groups.values()):
        raise ValueError("Missing or unexpected model, condition or factorial cell")
    return groups


def contrasts(q):
    # Tags are ordered by geometric, fitted and residual source. 50 images per pp.
    swap_n = q["NCC"] - q["NNN"]
    swap_c = q["CCC"] - q["CNN"]
    m_n = (q["CNN"] - q["NNN"] + q["CNC"] - q["NNC"]) / 2
    m_c = (q["CCN"] - q["NCN"] + q["CCC"] - q["NCC"]) / 2
    # Give equal weight to replacing the fitted part first or second.
    fit = mean(q[g + "C" + e] - q[g + "N" + e] for g, e in product("NC", repeat=2))
    rest = mean(q[g + l + "C"] - q[g + l + "N"] for g, l in product("NC", repeat=2))
    if fit + rest != (swap_n + swap_c) / 2:
        raise ValueError("Inconsistent direction decomposition")
    vals = {
        "N": q["NNN"],
        "C": q["CCC"],
        "gap": q["CCC"] - q["NNN"],
        "swap_N": swap_n,
        "swap_C": swap_c,
        "direction": (swap_n + swap_c) / 2,
        "fit": fit,
        "rest": rest,
        "m_n": m_n,
        "m_c": m_c,
        "interaction": m_c - m_n,
        "accuracy": mean(q.values()),
    }
    return {k: v / 50 for k, v in vals.items()}


def summarize(groups):
    measurements = defaultdict(list)
    for (seed, cell, r, ctrl, _), q in groups.items():
        for key, val in contrasts(q).items():
            measurements[r, ctrl, key, seed, cell].append(val)

    def stat(r, ctrl, key):
        # Average draws inside a model, then configurations within each seed.
        values = [[mean(measurements[r, ctrl, key, s, c]) for c in CELLS] for s in SEEDS]
        seeds = [mean(line) for line in values]
        return mean(seeds), seeds, sum(x > 1e-10 for line in values for x in line)

    print("Table 1 | Accuracy (%) and changes (pp)")
    cols = ("N", "C", "gap", "swap_N", "swap_C", "direction")
    print("   R", *(f"{k:>10}" for k in cols), "  positive")
    for r in RADII:
        v = [stat(r, "base", k)[0] for k in cols]
        print(f"{r:4.1f}", *(f"{x:10.4f}" for x in v), f"  {stat(r, 'base', 'direction')[2]}/12")
    print("\nTable 2 | L and E replacements, joint change and interaction (pp)")
    metrics = ("fit", "rest", "direction", "interaction", "m_n", "m_c", "accuracy")
    print("   R             rule", *(f"{k:>11}" for k in metrics), "  I positive")
    for r in RADII:
        for ctrl in ("base", "common", "gaussian", "gaussian_common"):
            if "gaussian" in ctrl and r != 1:
                continue
            nums = [stat(r, ctrl, key)[0] for key in metrics]
            pos = stat(r, ctrl, "interaction")[2]
            print(f"{r:4.1f} {ctrl:>16}", *(f"{x:11.4f}" for x in nums), f"   {pos}/12")
    for name in ("direction", "interaction"):
        print(name, "by seed at R=1 (base):", *(f"{x:.4f}" for x in stat(1, "base", name)[1]))


def summarize_depth(path):
    """Probe contrasts in validation accuracy, averaged only after pairing."""
    scores = {}
    with path.open(encoding="utf-8-sig", newline="") as data:
        for row in csv.DictReader(data):
            key = int(row["seed"]), row["cell"], int(row["block"])
            if key in scores or not 0 <= int(row["correct"]) <= 5000:
                raise ValueError(key)
            scores[key] = int(row["correct"])
    if set(scores) != set(product(SEEDS, CELLS, range(1, 13))):
        raise ValueError("Expected 12 blocks for each of the 12 checkpoints")
    print("Figure 1 | Changing U from A to B, validation accuracy difference (pp)")
    print("Blocks      G=A       G=B          G=A by seed               G=B by seed")
    intervals = [(str(i), [i]) for i in range(1, 13)] + [("5-8", range(5, 9))]
    for name, blocks in intervals:

        def delta(g, s, blocks=blocks):
            return mean((scores[s, "BA" + g, i] - scores[s, "AA" + g, i]) / 50 for i in blocks)

        da = [delta("A", s) for s in SEEDS]
        db = [delta("B", s) for s in SEEDS]
        print(f"{name:>5} {mean(da):9.4f} {mean(db):9.4f}   ", *(f"{v:8.3f}" for v in da + db))
    print("Cell   Blocks 5-8 (%)    Block 12 (%)     Change (pp)")
    for cell in CELLS:
        mid = mean(scores[s, cell, b] for s in SEEDS for b in range(5, 9)) / 50
        end = mean(scores[s, cell, 12] for s in SEEDS) / 50
        print(f"{cell:>4} {mid:16.4f} {end:15.4f} {end - mid:15.4f}")
    print()


if __name__ == "__main__":
    source = (
        Path(sys.argv[1]) if len(sys.argv) > 1 else Path(__file__).parent / "data" / "scores.csv"
    )
    depth = source.with_name("depth.csv")
    if depth.exists():
        summarize_depth(depth)
    summarize(read(source))
