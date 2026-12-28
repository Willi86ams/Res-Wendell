"""Additional paired contrasts in sections 4 to 6. Units: percentage points."""

import csv
from pathlib import Path
from statistics import mean

from summary import CELLS, RADII, SEEDS, contrasts, read


def show(label, values):
    print(f"{label:18}", *(f"{v:9.4f}" for v in values), f"{mean(values):9.4f}")


def parts(q, geom):
    # Average the two orders of replacing L (fitted part) and E (remainder).
    fitted = mean(q[geom + "C" + e] - q[geom + "N" + e] for e in "NC") / 50
    rest = mean(q[geom + fit + "C"] - q[geom + fit + "N"] for fit in "NC") / 50
    joint = (q[geom + "CC"] - q[geom + "NN"]) / 50
    assert abs(fitted + rest - joint) < 1e-10
    return fitted, rest, joint


def main():
    data = Path(__file__).resolve().parent / "data"
    groups = read(data / "scores.csv")
    with (data / "depth.csv").open(encoding="utf-8-sig", newline="") as f:
        depth = {
            (int(r["seed"]), r["cell"], int(r["block"])): int(r["correct"])
            for r in csv.DictReader(f)
        }
    assert len(depth) == 144

    def get(seed, cell, r):
        return groups[seed, cell, r, "base", -1]

    print("BAB minus AAB (G=B) and mean swap changes, in pp")
    print(f"{'Condition':18}", *(f"{s:9d}" for s in SEEDS), f"{'Mean':>9}")
    for block in (7, 12):
        delta = [(depth[s, "BAB", block] - depth[s, "AAB", block]) / 50 for s in SEEDS]
        show(f"Block {block}", delta)
    for r in RADII:
        for tag in ("NNN", "CCC"):
            delta = [(get(s, "BAB", r)[tag] - get(s, "AAB", r)[tag]) / 50 for s in SEEDS]
            show(f"R={r} path {tag[0]}", delta)
    print("Direction swap averaged over all four settings within each seed")
    for r in RADII:
        show(
            f"R={r}",
            [mean(contrasts(get(s, c, r))["direction"] for c in CELLS) for s in SEEDS],
        )
    print("R=1, by fixed geometry (pp)")
    print("Geometry          L          E       Joint")
    results = {}
    for geom in "NC":
        vals = [parts(get(s, c, 1.0), geom) for s in SEEDS for c in CELLS]
        results[geom] = [mean(col) for col in zip(*vals)]
        print(f"{geom:8}", *(f"{x:10.6f}" for x in results[geom]))
    diff = [a - b for a, b in zip(results["C"], results["N"])]
    print("C - N   ", *(f"{x:10.6f}" for x in diff))
    assert abs(sum(diff[:2]) - diff[2]) < 1e-10
    interaction = mean(
        contrasts(get(s, c, 1.0))["interaction"] for s in SEEDS for c in CELLS
    )
    assert abs(diff[0] - interaction) < 1e-10



    print("Section 4.2 | Peak of mean accuracy by configuration")
    for c in CELLS:
        curve = [mean(depth[s, c, k] for s in SEEDS) / 50 for k in range(1, 13)]
        peak = 1 + curve.index(max(curve))
        print(c, "peak", peak, f"{max(curve):.4f}%", "last", f"{curve[-1]:.4f}%",
              "nonmonotone", any(x > y for x, y in zip(curve, curve[1:])))

    print("Exploratory block windows and two paired effects (pp)")
    for left in (5, 6):
        for g in "AB":
            diff = [
                sum(depth[s, "BA" + g, k] - depth[s, "AA" + g, k]
                    for k in range(left, left + 4)) / 200 for s in SEEDS
            ]
            show(f"{left}-{left+3} gain {g}", diff)
    print("Difference between the paired effects at block 12 (pp)")
    show("A minus B", [(depth[s, "BAA", 12] - depth[s, "AAA", 12]
                         - depth[s, "BAB", 12] + depth[s, "AAB", 12]) / 50 for s in SEEDS])

    print("Table 1 | BAB minus AAB, keeping N geometry in each model (pp)")
    print("The columns are seeds 42, 123, 456, and the mean.")
    for r in RADII:
        for tag, label in (("NNN", "before"), ("NCC", "after")):
            delta = [(get(s,"BAB",r)[tag] - get(s,"AAB",r)[tag]) / 50 for s in SEEDS]
            show(f"R={r} {label}", delta)
    larger = sum(contrasts(get(s,c,1.0))["swap_C"] > contrasts(get(s,c,1.0))["swap_N"]
                 for c in CELLS for s in SEEDS)
    print("R=1, swap gain larger for fixed C geometry:", larger, "out of 12")


if __name__ == "__main__":
    main()
