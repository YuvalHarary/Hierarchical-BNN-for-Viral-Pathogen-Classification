#!/usr/bin/env python3
"""
Paired significance tests for the two comparisons the results rest on.

1. Hierarchical against flat, across the five folds (--cv). Both classifiers
   are tested on the same held-out genomes in every fold, so the per-fold
   accuracies are matched pairs and a paired t-test applies (4 degrees of
   freedom).

2. PatBiNN against Kraken2 on fold 1 (--kraken). Both score byte-identical
   reads at every injected error rate, so every read and every sample is a
   matched pair and McNemar's test applies. Only the discordant pairs carry
   information: the pairs one classifier gets right and the other wrong. The
   p-value is the exact two-sided binomial one.

   Three pairings are tested at each rate:
     read                    exact variant, per read
     sample_abst_excluded    per sample, Kraken2 voting over the reads it classified
     sample_abst_as_errors   per sample, every unclassified read a losing vote

Kraken2's per-read calls are read from the k2_<rate>.txt files that
`compare_kraken2.py --classify` leaves in its --workdir. PatBiNN is run here on
the same reads, regenerated with the same seed as both sweeps.

No dependency beyond torch: the two p-values are computed directly.
"""

import argparse
import csv
import math
import os
import random
from collections import Counter

DEFAULT_ERROR_RATES = [0.0, 0.01, 0.02, 0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09, 0.10]


# --------------------------------------------------------------------------- statistics
def mcnemar_exact(b, c):
    """Two-sided exact McNemar p-value from the two discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    k = min(b, c)
    log_half_n = n * math.log(0.5)
    terms = [math.lgamma(n + 1) - math.lgamma(i + 1) - math.lgamma(n - i + 1) + log_half_n
             for i in range(k + 1)]
    m = max(terms)
    log_tail = m + math.log(sum(math.exp(t - m) for t in terms))
    return min(1.0, 2.0 * math.exp(log_tail))


def _betacf(a, b, x, max_iter=500, eps=3e-14):
    """Continued fraction for the regularized incomplete beta function."""
    tiny = 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) > tiny else tiny)
    h = d
    for m in range(1, max_iter + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d
        d = 1.0 / (d if abs(d) > tiny else tiny)
        c = 1.0 + aa / c
        c = c if abs(c) > tiny else tiny
        delta = d * c
        h *= delta
        if abs(delta - 1.0) < eps:
            break
    return h


def _betainc(a, b, x):
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    front = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b)
                     + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return front * _betacf(a, b, x) / a
    return 1.0 - front * _betacf(b, a, 1.0 - x) / b


def paired_t(a, b):
    """Paired t-test. Returns (mean difference, t, degrees of freedom, two-sided p)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    if sd == 0:
        return mean, float("inf"), n - 1, 0.0
    t = mean / (sd / math.sqrt(n))
    df = n - 1
    return mean, t, df, _betainc(df / 2.0, 0.5, df / (df + t * t))


def paired_t_corrected(a, b, test_train_ratio=1.0 / 3.0):
    """Paired t-test with the variance correction of Nadeau and Bengio (2003) for the overlap
    between the training sets of cross-validation folds. Each fold here trains on three folds
    and tests on one, so the ratio of test to training samples is 1/3. Returns (t, p)."""
    d = [x - y for x, y in zip(a, b)]
    n = len(d)
    mean = sum(d) / n
    sd = math.sqrt(sum((x - mean) ** 2 for x in d) / (n - 1))
    if sd == 0:
        return float("inf"), 0.0
    t = mean / (sd * math.sqrt(1.0 / n + test_train_ratio))
    df = n - 1
    return t, _betainc(df / 2.0, 0.5, df / (df + t * t))


# --------------------------------------------------------------------------- cross validation
def _fold_column(path, column):
    with open(path, newline="") as f:
        rows = sorted(csv.DictReader(f), key=lambda r: int(r["fold"]))
    return [float(r[column]) for r in rows]


def cv_tests(args):
    pairs = [
        ("per_sample", _fold_column(args.cv_binary, "sample_leaf_acc_pipeline"),
                       _fold_column(args.cv_flat, "sample_leaf_acc")),
        ("per_read", _fold_column(args.cv_perread, "per_read_leaf_acc"),
                     _fold_column(args.cv_flat, "per_read_leaf_acc")),
    ]
    out = []
    for name, hier, flat in pairs:
        mean, t, df, p = paired_t(hier, flat)
        t_c, p_c = paired_t_corrected(hier, flat)
        out.append({
            "comparison": "hierarchical_vs_flat", "metric": name, "n_folds": len(hier),
            "hierarchical_mean": sum(hier) / len(hier), "flat_mean": sum(flat) / len(flat),
            "mean_difference": mean, "t": t, "df": df, "p_value": p,
            "t_corrected": t_c, "p_value_corrected": p_c,
        })
        print(f"hierarchical vs flat, {name}: mean difference {mean:.2f} points, "
              f"t({df}) = {t:.2f}, p = {p:.2g}; overlap-corrected t = {t_c:.2f}, p = {p_c:.2g}")
    _write(args.cv_out_csv, out)


# --------------------------------------------------------------------------- Kraken2
def kraken_tests(args):
    import torch
    from kmer_encoding import parse_fastq, encode_sequence_kmers, inject_read_errors
    from moe_dataset import remap_variant_idx
    from evaluate_moe import load_checkpoint, run_model_batched, majority_vote
    from compare_kraken2 import load_manifest, taxonomy_ids, parse_kraken_output

    device = torch.device("cuda" if args.device == "auto" and torch.cuda.is_available()
                           else args.device if args.device != "auto" else "cpu")
    ckpt, router, experts = load_checkpoint(args.checkpoint, device)
    kmer_to_idx, vocab_size, k = ckpt["kmer_vocab"], ckpt["vocab_size"], ckpt["k"]
    canonical = ckpt.get("canonical", False)

    _, var_taxid = taxonomy_ids(load_manifest(args.genome_manifest))

    all_rows = load_manifest(args.sample_manifest)
    for r in all_rows:
        r["family_idx"] = int(r["family_idx"])
        r["variant_idx"] = int(r["variant_idx"])
    remap_variant_idx(all_rows)
    rows = [r for r in all_rows if r["split"] == args.split]
    print(f"Samples (split={args.split}): {len(rows)}")

    out = []
    for rate in args.error_rates:
        assigned = parse_kraken_output(os.path.join(args.kraken_workdir, f"k2_{rate:.2f}.txt"))
        rng = random.Random(args.seed)

        read_pairs = Counter()       # (patbinn correct, kraken2 correct) -> reads
        excl_pairs = Counter()       # the same per sample, abstentions excluded
        err_pairs = Counter()        # the same per sample, abstentions as errors

        for row in rows:
            fam, var = row["family_idx"], row["variant_idx"]
            truth = var_taxid[(row["family"], row["variant"])]
            seqs = parse_fastq(row["r1_path"]) + parse_fastq(row["r2_path"])
            if args.max_reads_per_sample:
                seqs = seqs[:args.max_reads_per_sample]
            if not seqs:
                continue
            noisy = [inject_read_errors(s, rate, rng) for s in seqs]
            vectors = torch.stack([encode_sequence_kmers(s, k, kmer_to_idx, vocab_size,
                                                          canonical=canonical) for s in noisy])

            # PatBiNN, per sample: majority family, then that expert's majority variant
            family_preds = run_model_batched(router, vectors, device)
            fam_maj = majority_vote(family_preds)
            var_maj = majority_vote(run_model_batched(experts[fam_maj], vectors, device))
            p_sample = fam_maj == fam and var_maj == var

            # PatBiNN, per read: each read routed by its own router prediction
            p_read = [False] * len(seqs)
            by_pred = {}
            for i, f in enumerate(family_preds):
                by_pred.setdefault(f, []).append(i)
            for f, idxs in by_pred.items():
                sub = run_model_batched(experts[f], vectors[idxs], device)
                for j, i in enumerate(idxs):
                    p_read[i] = (f == fam and sub[j] == var)

            # Kraken2 on the same reads
            votes = [assigned.get(f"{row['sample_id']}#{i}", 0) for i in range(len(seqs))]
            for i, v in enumerate(votes):
                read_pairs[(p_read[i], v == truth)] += 1
            classified = [v for v in votes if v != 0]
            k_excl = bool(classified) and Counter(classified).most_common(1)[0][0] == truth
            k_err = Counter(votes).most_common(1)[0][0] == truth
            excl_pairs[(p_sample, k_excl)] += 1
            err_pairs[(p_sample, k_err)] += 1

        for level, pairs in (("read", read_pairs), ("sample_abst_excluded", excl_pairs),
                             ("sample_abst_as_errors", err_pairs)):
            n = sum(pairs.values())
            b, c = pairs[(True, False)], pairs[(False, True)]
            p = mcnemar_exact(b, c)
            out.append({
                "error_rate": rate, "pairing": level, "n_pairs": n,
                "patbinn_acc": 100.0 * (pairs[(True, True)] + b) / n,
                "kraken2_acc": 100.0 * (pairs[(True, True)] + c) / n,
                "patbinn_only_correct": b, "kraken2_only_correct": c, "p_value": p,
            })
            print(f"error_rate={rate:.2f}  {level:22s} PatBiNN {out[-1]['patbinn_acc']:.2f}%  "
                  f"Kraken2 {out[-1]['kraken2_acc']:.2f}%  discordant {b}/{c}  p = {p:.2g}")
    _write(args.kraken_out_csv, out)


def _write(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {path}")


def main():
    p = argparse.ArgumentParser(description="Paired significance tests")
    p.add_argument("--cv", action="store_true", help="Hierarchical against flat, across folds")
    p.add_argument("--kraken", action="store_true", help="PatBiNN against Kraken2, fold 1")
    p.add_argument("--cv_binary", default="results/cv_results.csv")
    p.add_argument("--cv_perread", default="results/cv_perread_leaf.csv")
    p.add_argument("--cv_flat", default="results/cv_results_flat.csv")
    p.add_argument("--cv_out_csv", default="results/significance_cv.csv")
    p.add_argument("--checkpoint", default="checkpoints/cv_hierarchical_binary/fold1.pth")
    p.add_argument("--genome_manifest", default="data/manifests/genome_manifest_multi.csv")
    p.add_argument("--sample_manifest", default="data/manifests/cv_fold1_sample_manifest.csv")
    p.add_argument("--split", default="test")
    p.add_argument("--kraken_workdir", default="/tmp/kraken2_work",
                   help="The --workdir of compare_kraken2.py --classify, holding k2_<rate>.txt")
    p.add_argument("--error_rates", type=float, nargs="+", default=DEFAULT_ERROR_RATES)
    p.add_argument("--max_reads_per_sample", type=int, default=200,
                   help="Must match both error sweeps")
    p.add_argument("--seed", type=int, default=0, help="Must match both error sweeps")
    p.add_argument("--device", default="auto")
    p.add_argument("--kraken_out_csv", default="results/significance_kraken2.csv")
    args = p.parse_args()

    if not (args.cv or args.kraken):
        p.error("pass --cv and/or --kraken")
    if args.cv:
        cv_tests(args)
    if args.kraken:
        kraken_tests(args)


if __name__ == "__main__":
    main()
