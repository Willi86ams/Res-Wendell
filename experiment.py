"""Train the four variants, then evaluate the two direction rules."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from model import fit, get_data, inputs

CELLS = ("AAA", "BAA", "AAB", "BAB")
RADII = (0.2, 1.0, 3.0)
M = 45000
D = 192


def center(x):
    return x - x[:M].mean(0)


def length(x):
    return x.norm(dim=1, keepdim=True)


def stem(net, x):
    h = net.embed(inputs(x)) + net.pos[:, 1:]
    h = torch.cat([net.cls.expand(len(x), -1, -1), h], dim=1)
    for layer in net.layers[:14]:
        h = layer(h)
    return h


def tail(net, h, factor):
    for layer in net.layers[14:]:
        if not factor:
            h = h * layer.a
            continue
        old = layer.b
        try:
            layer.b = old * float(factor)
            h = layer(h)
        finally:
            layer.b = old
    return h[:, 1:].mean(1).float()


def calibrate(net, x):
    # Label-free calibration with the first 2,000 training images.
    states = [stem(net, b) for b in x[:2000].split(256)]

    def ends(a):
        return center(torch.cat([tail(net, h, a) for h in states]).double())

    s = ends(0.0)

    def distance(a):
        return float((ends(a) - s).norm() / s.norm())

    grid = np.unique(
        np.r_[
            np.geomspace(1e-5, 1.0, 23), [0, 0.005, 0.01, 0.025, 0.05, 0.1, 0.25, 0.5, 0.75, 1.0]
        ]
    )
    vals = np.array([distance(a) for a in grid])
    for r in RADII:
        if vals.max() < r:
            raise ValueError("R outside calibration range")
        i = np.flatnonzero(vals >= r)[0]
        lo, hi = grid[i - 1 : i + 1]
        left, right = vals[i - 1 : i + 1]
        trials = [(abs(left - r), lo), (abs(right - r), hi)]
        for _ in range(12):
            if min(trials)[0] < 0.0008 * r:
                break
            a = lo + (hi - lo) * np.clip((r - left) / (right - left), 0.15, 0.85)
            val = distance(a)
            trials.append((abs(val - r), a))
            if val < r:
                lo, left = a, val
            else:
                hi, right = a, val
        error, alpha = min(trials)
        if error > 0.01 * r:
            raise ValueError("Unmatched update")
        yield alpha


def extract(net, tr, va):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        factors = [0.0, 1.0, *calibrate(net, tr)]

        def features(data):
            out = []
            for b in data.split(256):
                h = stem(net, b)
                out.append(torch.stack([tail(net, h, a) for a in factors]).cpu())
            return torch.cat(out, dim=1)

        return features(tr), features(va)


def predict(x, y, t):
    x = center(x)
    x = x / x[:M].std(0).clamp_min(1e-10)
    a = x[:M]
    gram = a.T @ a
    gram.diagonal().add_(M * 0.01)
    weights = torch.linalg.solve(gram, a.T @ y)
    return int(((x[M:] @ weights).argmax(1) == t).sum())


def evaluate(s, dn, dc, y, t):
    # Geometry index i, regression index j and residual index k.
    u = F.normalize(s, dim=1)
    ds = torch.cat([dn, dc], dim=1)
    fitted = s @ torch.linalg.lstsq(s[:M], ds[:M], driver="gels").solution
    L = fitted.chunk(2, 1)
    E = (ds - fitted).chunk(2, 1)

    def split(d):
        a = (d * u).sum(1, keepdim=True)
        return a, d - a * u

    geom = [(a, length(v)) for a, v in (split(dn), split(dc))]
    shared = ((geom[0][1].square() + geom[1][1].square()) * 0.5).sqrt()
    for j, k in itertools.product(range(2), repeat=2):
        _, v = split(L[j] + E[k])
        for rule, denom in [("base", length(v)), ("common", shared)]:
            direction = v / denom.clamp_min(1e-24)
            for i, (a, b) in enumerate(geom):
                tag = "NC"[i] + "NC"[j] + "NC"[k]
                z = s + a * u + b * direction
                if rule == "base":
                    assert (
                        length(z - s) / (a.square() + b.square()).sqrt() - 1
                    ).abs().max() < 1e-8
                yield rule, tag, predict(z, y, t)


def gaussian(s, dn, dc, y, seed, cell):
    # Fit only on training pairs. The generated validation set contains no real images.
    joint = torch.cat([s[:M], dn[:M], dc[:M]], 1)
    means = (y.T @ joint) / y.sum(0)[:, None]
    joint -= means[y.argmax(1)]
    val, vec = torch.linalg.eigh((joint.T @ joint / M).cpu())
    root = (val.clamp_min(0).sqrt()[:, None] * vec.T).to(s.device)
    ids = torch.arange(50000, device=s.device) % 10
    labels = F.one_hot(ids[:M], 10).double()
    for rep in range(10):
        key = 3100729 + seed * 100000 + CELLS.index(cell) * 10000 + rep
        g = torch.Generator(device=s.device).manual_seed(key)
        # Keep the original RNG offset from an earlier isotropic control.
        torch.randn((4, 50000 * D), generator=g, device=s.device, dtype=s.dtype)
        z = torch.randn((50000, 3 * D), generator=g, device=s.device, dtype=s.dtype)
        joint_sample = center(z @ root + means[ids])
        for rule, tag, n in evaluate(*joint_sample.chunk(3, 1), labels, ids[M:]):
            yield ("gaussian" if rule == "base" else "gaussian_common"), rep, tag, n


@torch.inference_mode()
def measure(net, train, val, seed, cell):
    (tr, labels), (va, t) = train, val
    X, Q = extract(net, tr, va)
    y = F.one_hot(labels, 10).double()

    def get(i):
        return center(torch.cat((X[i], Q[i])).to(device=tr.device, dtype=torch.double))

    s = get(0)
    delta = get(1) - s
    for i, r in enumerate(RADII, 2):
        dn = get(i) - s
        dc = delta * (r * center(s[:2000]).norm() / center(delta[:2000]).norm())
        for rule, tag, n in evaluate(s, dn, dc, y, t):
            yield seed, cell, r, rule, -1, tag, n
        if r == 1.0:
            for record in gaussian(s, dn, dc, y, seed, cell):
                yield seed, cell, r, *record


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("runs/cifar"))
    args = parser.parse_args()
    if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
        parser.error("Full regeneration requires CUDA BF16. Use summary.py for CPU.")
    torch.set_num_threads(4)
    args.work.mkdir(exist_ok=True, parents=True)
    train, val = get_data(args.data, torch.device("cuda"))
    tmp = args.work / "scores.part"
    with tmp.open("w", encoding="utf-8", newline="") as f:
        out = csv.writer(f)
        out.writerow(["seed", "cell", "R", "control", "rep", "tag", "correct"])
        for seed, cell in itertools.product((42, 123, 456), CELLS):
            net = fit(train[0], cell, seed, args.work)
            out.writerows(measure(net, train, val, seed, cell))
            f.flush()
            del net
            print("Done", seed, cell, flush=True)
    tmp.replace(args.work / "scores.csv")


if __name__ == "__main__":
    main()
