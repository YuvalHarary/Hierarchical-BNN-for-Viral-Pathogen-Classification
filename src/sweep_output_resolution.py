#!/usr/bin/env python3
"""
What a coarser output resolution would cost, against the simulator's exact maximum.

The simulator takes the output row with the highest POPCOUNT. The chip finds
that row by a binary search over the Hamming-distance tolerance at the output
layer, so the two agree. This script is a sensitivity check and does not
describe the chip: it asks what would change if the output were resolved only
in coarse steps of the tolerance (--hd_step, four by default), rows whose
distances fall in the same step being indistinguishable and the lowest row
index winning. It also records how far the winning row lies from the query,
against a reference level (--last_level).

The voltage tuples of Table 1 of the paper are representative profiles of one
array, in steps of four up to 36; the list continues beyond them, so neither
default here is a limit of the hardware.

Reported, on the first --max_reads_per_sample reads of every sample of a split:

  * accuracy with the exact maximum and with the stepped output, per read
    (family, and family plus variant with each read routed by the router's own
    prediction) and per sample; and the number of sample decisions that differ,
    and of those the number whose correctness differs;
  * the Hamming distance of the winning output row, for the router and for the
    expert each read is routed to: its range, and the share of reads whose
    winner lies beyond the last listed level.

With the exact maximum this reproduces the 0% row of
results/patbinn_fold1_error_sweep.csv.

Outputs:
  results/output_resolution.csv        one row per output resolution
  results/output_winner_distance.csv   one row per stage (router, expert)

Run from the repository root (CPU is enough):

    apptainer exec --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
        python3 src/sweep_output_resolution.py
"""

import argparse
import csv
import os
from multiprocessing import Pool

import numpy as np
import torch

from evaluate_moe import load_checkpoint, majority_vote
from kmer_encoding import parse_fastq, encode_sequence_kmers
from moe_dataset import remap_variant_idx

_ENC = {}


def _init(k, kmer_to_idx, vocab_size, canonical, max_reads):
    _ENC.update(k=k, kmer_to_idx=kmer_to_idx, vocab_size=vocab_size,
                canonical=canonical, max_reads=max_reads)
    torch.set_num_threads(1)


def _encode_sample(row):
    seqs = (parse_fastq(row["r1_path"]) + parse_fastq(row["r2_path"]))[: _ENC["max_reads"]]
    if not seqs:
        return row["sample_id"], None
    vecs = torch.stack([encode_sequence_kmers(s, _ENC["k"], _ENC["kmer_to_idx"],
                                              _ENC["vocab_size"], canonical=_ENC["canonical"])
                        for s in seqs])
    return row["sample_id"], np.packbits(vecs.numpy().astype(bool), axis=1)


@torch.no_grad()
def decide(model, x, step):
    """(predicted row, Hamming distance of the best row) per read.

    Each output score is a sum of +/-1 products over the last hidden layer of
    width D, so a row's distance from the query is (D - score) / 2. step=1 is
    the exact maximum; a larger step groups distances into sweep levels and
    takes the lowest index of the first level reached.
    """
    scores = model(x)
    width = model.fc_out.weight.shape[1]
    hd = ((width - scores) / 2).round().long()
    level = hd if step == 1 else (hd + step - 1) // step
    # A stable sort keeps the lowest row index first among equal levels.
    pred = torch.sort(level, dim=1, stable=True).indices[:, 0]
    return pred, hd.min(dim=1).values


def evaluate(rows, encoded, router, experts, step, device):
    reads = fam_ok = leaf_ok = 0
    decisions, winner = {}, {"router": [], "expert": []}
    for row in rows:
        fam, var = row["family_idx"], row["variant_idx"]
        x = encoded[row["sample_id"]].to(device)
        fam_pred, fam_hd = decide(router, x, step)
        winner["router"].append(fam_hd.cpu())
        fam_maj = majority_vote(fam_pred.tolist())
        var_maj = majority_vote(decide(experts[fam_maj], x, step)[0].tolist())
        decisions[row["sample_id"]] = (fam_maj, var_maj)
        for f in fam_pred.unique().tolist():
            sel = fam_pred == f
            var_pred, var_hd = decide(experts[f], x[sel], step)
            winner["expert"].append(var_hd.cpu())
            if f == fam:
                leaf_ok += int((var_pred == var).sum())
        fam_ok += int((fam_pred == fam).sum())
        reads += len(x)
    n = len(rows)
    truth = {r["sample_id"]: (r["family_idx"], r["variant_idx"]) for r in rows}
    result = {
        "n_samples": n, "n_reads": reads,
        "per_read_family_acc": 100 * fam_ok / reads,
        "per_read_leaf_acc": 100 * leaf_ok / reads,
        "sample_family_acc": 100 * sum(decisions[s][0] == truth[s][0] for s in truth) / n,
        "sample_leaf_acc_pipeline": 100 * sum(decisions[s] == truth[s] for s in truth) / n,
    }
    correct = {s: decisions[s] == truth[s] for s in truth}
    return result, decisions, correct, {k: torch.cat(v) for k, v in winner.items()}


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/cv_hierarchical_binary/fold1.pth")
    p.add_argument("--sample_manifest",
                   default="data/manifests_hierarchical_binary/cv_fold1_sample_manifest.csv")
    p.add_argument("--split", default="test")
    p.add_argument("--max_reads_per_sample", type=int, default=200,
                   help="leading reads per sample, as in the error-rate and Kraken2 sweeps")
    p.add_argument("--hd_step", type=int, default=4,
                   help="spacing of the Hamming-distance levels of the output sweep")
    p.add_argument("--last_level", type=int, default=36,
                   help="largest Hamming-distance level the sweep table lists")
    p.add_argument("--out_csv", default="results/output_resolution.csv")
    p.add_argument("--distance_csv", default="results/output_winner_distance.csv")
    p.add_argument("--workers", type=int, default=32)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()

    device = torch.device(args.device)
    ckpt, router, experts = load_checkpoint(args.checkpoint, device)
    vocab_size = ckpt["vocab_size"]

    with open(args.sample_manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["family_idx"] = int(r["family_idx"])
        r["variant_idx"] = int(r["variant_idx"])
    remap_variant_idx(rows)
    rows = [r for r in rows if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"no rows for split={args.split!r} in {args.sample_manifest}")

    init = (ckpt["k"], ckpt["kmer_vocab"], vocab_size, ckpt.get("canonical", False),
            args.max_reads_per_sample)
    encoded = {}
    with Pool(args.workers, initializer=_init, initargs=init) as pool:
        for sid, packed in pool.imap_unordered(_encode_sample, rows, chunksize=4):
            if packed is not None:
                encoded[sid] = torch.from_numpy(
                    np.unpackbits(packed, axis=1)[:, :vocab_size]).float()
    rows = [r for r in rows if r["sample_id"] in encoded]
    print(f"{args.checkpoint}   {len(rows)} samples, "
          f"up to {args.max_reads_per_sample} reads each")

    exact, exact_dec, exact_ok, winner = evaluate(rows, encoded, router, experts, 1, device)
    stepped, stepped_dec, stepped_ok, _ = evaluate(rows, encoded, router, experts,
                                                   args.hd_step, device)
    # A decision can change without its correctness changing (one wrong class
    # for another), so the two counts are reported separately.
    exact.update(resolution="exact", sample_decisions_changed=0, sample_outcomes_changed=0)
    stepped.update(resolution=f"hd_step_{args.hd_step}",
                   sample_decisions_changed=sum(exact_dec[s] != stepped_dec[s] for s in exact_dec),
                   sample_outcomes_changed=sum(exact_ok[s] != stepped_ok[s] for s in exact_ok))

    fields = ["resolution", "n_samples", "n_reads", "per_read_family_acc", "per_read_leaf_acc",
              "sample_family_acc", "sample_leaf_acc_pipeline", "sample_decisions_changed",
              "sample_outcomes_changed"]
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for res in (exact, stepped):
            w.writerow({k: (f"{res[k]:.4f}" if isinstance(res[k], float) else res[k])
                        for k in fields})
            print("  " + "  ".join(f"{k}={res[k]:.2f}" if isinstance(res[k], float)
                                   else f"{k}={res[k]}" for k in fields))

    width = router.fc_out.weight.shape[1]
    with open(args.distance_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["stage", "n_reads", "output_width", "min", "median", "p95", "max",
                    "last_level", "pct_beyond_last_level"])
        for stage, hd in winner.items():
            hd = hd.sort().values
            beyond = 100 * float((hd > args.last_level).float().mean())
            w.writerow([stage, len(hd), width, int(hd[0]), int(hd[len(hd) // 2]),
                        int(hd[int(0.95 * len(hd))]), int(hd[-1]), args.last_level,
                        f"{beyond:.4f}"])
            print(f"  winner distance, {stage}: min {int(hd[0])}, median {int(hd[len(hd) // 2])}, "
                  f"max {int(hd[-1])} of {width}, beyond {args.last_level}: {beyond:.1f}%")
    print(f"\nwrote {args.out_csv}\nwrote {args.distance_csv}")


if __name__ == "__main__":
    main()
