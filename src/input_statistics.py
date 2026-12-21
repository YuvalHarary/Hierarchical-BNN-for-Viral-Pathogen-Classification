#!/usr/bin/env python3
"""
Statistics of the binary input vector over every held-out read of a split.

Two quantities, both quoted in the paper's description of the encoding:

  occupancy          the number of vocabulary positions a read sets. A 150 bp
                     read holds at most 146 overlapping 5-mers, so the vector is
                     sparse; this measures how sparse.

  read-dependent     for a first-layer row j and a read occupying the position
  first-layer term   set S, the accumulation over +/-1 inputs separates as
                         sum_i W_ji X_i  =  2 * sum_{i in S} W_ji  -  sum_i W_ji
                     and only the first term depends on the read. Its range and
                     spread, over every row of the router's first layer and
                     every read, is the signal the row has to resolve.

Every read of every sample in the split is used, as in src/abstain_router.py.

Output:
  results/input_statistics.csv   metric,value

Run from the repository root (CPU is enough, about a minute on 64 workers):

    apptainer exec --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
        python3 src/input_statistics.py
"""

import argparse
import csv
import math
import os
from multiprocessing import Pool

import numpy as np
import torch

from abstain_router import _init, _encode_sample
from BNN_model import binarize
from evaluate_moe import load_checkpoint
from moe_dataset import remap_variant_idx


class Running:
    """Count, min, max, mean and population sd without holding the values."""

    def __init__(self):
        self.n, self.s, self.q = 0, 0.0, 0.0
        self.lo, self.hi = math.inf, -math.inf

    def add(self, t):
        t = t.double()
        self.n += t.numel()
        self.s += float(t.sum())
        self.q += float((t * t).sum())
        self.lo = min(self.lo, float(t.min()))
        self.hi = max(self.hi, float(t.max()))

    @property
    def mean(self):
        return self.s / self.n

    @property
    def sd(self):
        return math.sqrt(max(self.q / self.n - self.mean ** 2, 0.0))


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/cv_hierarchical_binary/fold1.pth")
    p.add_argument("--sample_manifest",
                   default="data/manifests_hierarchical_binary/cv_fold1_sample_manifest.csv")
    p.add_argument("--split", default="test")
    p.add_argument("--out_csv", default="results/input_statistics.csv")
    p.add_argument("--workers", type=int, default=64)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt, router, _ = load_checkpoint(args.checkpoint, device)
    vocab_size = ckpt["vocab_size"]
    # First hidden layer of the router: rows are neurons, columns are k-mers.
    w1 = binarize(router.hidden[0].weight.data).float()

    with open(args.sample_manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["family_idx"] = int(r["family_idx"])
        r["variant_idx"] = int(r["variant_idx"])
    remap_variant_idx(rows)
    rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"no rows for split={args.split!r} in {args.sample_manifest}")
    print(f"{args.checkpoint}   {len(rows)} samples   first layer {tuple(w1.shape)}")

    occupancy, term = Running(), Running()
    init = (ckpt["k"], ckpt["kmer_vocab"], vocab_size, ckpt.get("canonical", False))
    with Pool(args.workers, initializer=_init, initargs=init) as pool:
        for n, (_, packed) in enumerate(pool.imap_unordered(_encode_sample, rows, chunksize=1), 1):
            if packed is None:
                continue
            bits = torch.from_numpy(np.unpackbits(packed, axis=1)[:, :vocab_size])
            for i in range(0, len(bits), 8192):
                x = bits[i:i + 8192].to(device).float()      # 1 where a k-mer occurs, else 0
                occupancy.add(x.sum(1))
                term.add(2 * (x @ w1.t()))
            if n % 100 == 0:
                print(f"  {n}/{len(rows)} samples", flush=True)

    k = ckpt["k"]
    out = [
        ("n_samples", len(rows)),
        ("n_reads", occupancy.n),
        ("vocab_size", vocab_size),
        ("max_kmers_per_150bp_read", 150 - k + 1),
        ("occupancy_mean", f"{occupancy.mean:.4f}"),
        ("occupancy_sd", f"{occupancy.sd:.4f}"),
        ("occupancy_min", int(occupancy.lo)),
        ("occupancy_max", int(occupancy.hi)),
        ("occupancy_mean_pct_of_vector", f"{100 * occupancy.mean / vocab_size:.4f}"),
        ("first_layer_rows", w1.shape[0]),
        ("first_layer_term_min", int(term.lo)),
        ("first_layer_term_max", int(term.hi)),
        ("first_layer_term_mean", f"{term.mean:.4f}"),
        ("first_layer_term_sd", f"{term.sd:.4f}"),
    ]
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(out)
    print()
    for name, value in out:
        print(f"  {name:<32}{value}")
    print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
