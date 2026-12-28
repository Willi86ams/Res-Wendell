"""Probe each encoder block of the frozen checkpoints saved by experiment.py."""

import argparse
import csv
from itertools import product
from pathlib import Path

import torch
import torch.nn.functional as F
from experiment import CELLS, predict
from model import MAE, get_data, inputs


@torch.inference_mode()
def features(net, images):
    batches = []
    with torch.autocast("cuda", dtype=torch.bfloat16):
        for x in images.split(256):
            h = net.embed(inputs(x)) + net.pos[:, 1:]
            h = torch.cat([net.cls.expand(len(x), -1, -1), h], dim=1)
            states = []
            for index, layer in enumerate(net.layers, 1):
                h = layer(h)
                if index % 2 == 0:
                    states.append(h[:, 1:].mean(1).float())
            batches.append(torch.stack(states))
    return torch.cat(batches, dim=1).cpu()


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=Path, default=Path("runs"))
    parser.add_argument("--data", type=Path, default=Path("runs/cifar"))
    args = parser.parse_args()
    torch.set_num_threads(4)
    (tr, y), (val, t) = get_data(args.data, torch.device("cuda"))
    labels = F.one_hot(y.cpu(), 10).double()
    rows = []
    for seed, cell in product((42, 123, 456), CELLS):
        net = MAE(cell)
        net.load_state_dict(
            torch.load(args.work / f"{seed}_{cell}.pt", weights_only=True, map_location="cpu")
        )
        net.cuda().eval()
        a, b = features(net, tr), features(net, val)
        for block, (u, v) in enumerate(zip(a, b), 1):
            correct = predict(torch.cat([u, v]).double(), labels, t.cpu())
            rows.append([seed, cell, block, correct])
        del a, b, net
        print("Probed", seed, cell, flush=True)
    with (args.work / "depth.csv").open("w", encoding="utf-8", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(["seed", "cell", "block", "correct"])
        w.writerows(rows)


if __name__ == "__main__":
    main()
