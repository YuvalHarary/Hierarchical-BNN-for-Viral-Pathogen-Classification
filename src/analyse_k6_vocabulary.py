#!/usr/bin/env python3
"""
What the document-frequency ranking keeps when the vocabulary is selective.

At k=6 there are 4096 possible k-mers and 1024 vector positions, so the ranking
of src/kmer_encoding.build_kmer_vocabulary_by_document_frequency decides which
quarter is kept. It keeps the k-mers present in the most training samples. This
script measures what that choice costs, on the training split the k=6 network
was built from:

  * the document frequency at the cutoff, i.e. of the least widespread k-mer the
    network's vocabulary retains;
  * how much each k-mer says about the family of a sample, for the retained and
    for the discarded k-mers. A k-mer is "present" in a sample under the same
    rule the ranking uses (it occurs among the sample's first reads), and its
    information is the mutual information between that presence and the family
    label, as a share of the entropy of the family label over the training
    samples.

The retained set is read from the trained checkpoint, so it is the vocabulary the
network actually used; ties at the cutoff are therefore resolved as they were in
training.

Output:
  results/k6_vocabulary.csv   metric,value

Run from the repository root:

    apptainer exec --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
        python3 src/analyse_k6_vocabulary.py
"""

import argparse
import csv
import itertools
import math
import os
from collections import Counter
from multiprocessing import Pool

import torch

from kmer_encoding import parse_fastq, extract_kmers

_CFG = {}


def _init(k, canonical, max_reads):
    _CFG.update(k=k, canonical=canonical, max_reads=max_reads)


def _kmers_of_sample(row):
    seqs = (parse_fastq(row["r1_path"]) + parse_fastq(row["r2_path"]))[: _CFG["max_reads"]]
    present = set()
    for s in seqs:
        present.update(extract_kmers(s, _CFG["k"], canonical=_CFG["canonical"]))
    return row["family"], present


def main():
    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", default="checkpoints/encoding/k6_1024.pth")
    p.add_argument("--sample_manifest", default="data/manifests_k6/cv_fold1_sample_manifest.csv")
    p.add_argument("--split", default="train")
    p.add_argument("--max_reads_per_sample", type=int, default=500,
                   help="reads per sample the ranking looks at; the training default")
    p.add_argument("--out_csv", default="results/k6_vocabulary.csv")
    p.add_argument("--workers", type=int, default=64)
    args = p.parse_args()

    ckpt = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    k, canonical = ckpt["k"], ckpt.get("canonical", False)
    retained = set(ckpt["kmer_vocab"])

    with open(args.sample_manifest, newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["split"] == args.split]
    if not rows:
        raise SystemExit(f"no rows for split={args.split!r} in {args.sample_manifest}")
    with Pool(args.workers, initializer=_init,
              initargs=(k, canonical, args.max_reads_per_sample)) as pool:
        samples = pool.map(_kmers_of_sample, rows, chunksize=4)

    n = len(samples)
    n_family = Counter(fam for fam, _ in samples)
    entropy = -sum(c / n * math.log2(c / n) for c in n_family.values())

    all_kmers = ["".join(t) for t in itertools.product("ACGT", repeat=k)]
    if canonical:
        comp = str.maketrans("ACGT", "TGCA")
        all_kmers = sorted({min(km, km.translate(comp)[::-1]) for km in all_kmers})
    present_in = {km: Counter() for km in all_kmers}        # k-mer -> family -> samples
    for fam, present in samples:
        for km in present:
            present_in[km][fam] += 1
    doc_freq = {km: sum(c.values()) for km, c in present_in.items()}

    def information(km):
        """Mutual information, in bits, between presence of `km` and the family."""
        p1 = doc_freq[km] / n
        mi = 0.0
        for fam, c in n_family.items():
            py = c / n
            joint1 = present_in[km][fam] / n
            joint0 = py - joint1
            if joint1 > 0:
                mi += joint1 * math.log2(joint1 / (p1 * py))
            if joint0 > 0:
                mi += joint0 * math.log2(joint0 / ((1 - p1) * py))
        return max(mi, 0.0)

    kept = [km for km in all_kmers if km in retained]
    dropped = [km for km in all_kmers if km not in retained]
    share = lambda kms: 100 * sum(information(km) for km in kms) / len(kms) / entropy
    kept_share, dropped_share = share(kept), share(dropped)

    out = [
        ("k", k),
        ("possible_kmers", len(all_kmers)),
        ("retained_kmers", len(kept)),
        ("discarded_kmers", len(dropped)),
        ("training_samples", n),
        ("reads_ranked_per_sample", args.max_reads_per_sample),
        ("document_frequency_at_cutoff", min(doc_freq[km] for km in kept)),
        ("max_document_frequency_discarded", max(doc_freq[km] for km in dropped)),
        ("family_entropy_bits", f"{entropy:.6f}"),
        ("retained_mean_information_pct_of_entropy", f"{kept_share:.4f}"),
        ("discarded_mean_information_pct_of_entropy", f"{dropped_share:.4f}"),
        ("discarded_over_retained", f"{dropped_share / kept_share:.4f}"),
    ]
    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "value"])
        w.writerows(out)
    for name, value in out:
        print(f"  {name:<44}{value}")
    print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
