#!/usr/bin/env python3
"""
Does any property of a family's genomes predict how often its reads are misrouted?

Three candidates are tested against the family-level read confusion pooled over
the five cross-validation folds (results/cv_family_confusion.csv):

  gc_proximity       Pearson r between |GC_i - GC_j| and the rate at which reads
                     of family i are routed to family j, over the 56 ordered
                     pairs of distinct families. Negative would mean that
                     families of similar base composition are the ones confused.
  gc_dispersion      Pearson r between the spread of GC content among a family's
                     own genomes (population standard deviation) and its routing
                     error rate, over the 8 families.
  mean_genome_length Pearson r between a family's mean genome length and its
                     routing error rate, over the 8 families.

GC content is (G+C)/(A+C+G+T), ambiguous bases excluded (src/genome_stats.py).
Forward passes are not needed: the confusion matrix is already on disk.

Output:
  results/routing_difficulty.csv   one row per property: n, r, two-sided p

Run from the repository root:

    apptainer exec --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
        python3 src/routing_difficulty.py
"""

import argparse
import csv
import os
import statistics as st

from genome_stats import genome_composition, family_gc, by_family


def pearson(xs, ys):
    """(r, two-sided p). p is nan when scipy is unavailable."""
    mx, my = st.mean(xs), st.mean(ys)
    num = sum((x - mx) * (y - my) for x, y in zip(xs, ys))
    den = (sum((x - mx) ** 2 for x in xs) * sum((y - my) ** 2 for y in ys)) ** 0.5
    r = num / den if den else float("nan")
    try:
        from scipy import stats
        p = float(stats.pearsonr(xs, ys)[1])
    except ImportError:
        p = float("nan")
    return r, p


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--confusion_csv", default="results/cv_family_confusion.csv")
    ap.add_argument("--genome_manifest", default="data/manifests/genome_manifest_multi.csv")
    ap.add_argument("--out_csv", default="results/routing_difficulty.csv")
    args = ap.parse_args()

    with open(args.confusion_csv, newline="") as f:
        table = list(csv.reader(f))
    fams = table[0][1:]
    conf = {r[0]: dict(zip(fams, (int(x) for x in r[1:]))) for r in table[1:]}
    n_reads = {f: sum(conf[f].values()) for f in fams}
    error = {f: 1 - conf[f][f] / n_reads[f] for f in fams}

    genomes = genome_composition(args.genome_manifest)
    gc = family_gc(genomes)
    gc_sd = {f: st.pstdev(v) for f, v in by_family(genomes, "gc").items()}
    length = {f: st.mean(v) for f, v in by_family(genomes, "length").items()}

    print(f"  {'family':<18}{'routing acc %':>14}{'GC':>8}{'GC sd':>9}{'mean length':>13}")
    for f in fams:
        print(f"  {f:<18}{100 * (1 - error[f]):14.2f}{gc[f]:8.3f}{gc_sd[f]:9.4f}{length[f]:13.0f}")

    pairs = [(a, b) for a in fams for b in fams if a != b]
    tests = [
        ("gc_proximity", "ordered family pairs",
         [abs(gc[a] - gc[b]) for a, b in pairs], [conf[a][b] / n_reads[a] for a, b in pairs]),
        ("gc_dispersion", "families",
         [gc_sd[f] for f in fams], [error[f] for f in fams]),
        ("mean_genome_length", "families",
         [length[f] for f in fams], [error[f] for f in fams]),
    ]

    os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
    print()
    with open(args.out_csv, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["property", "unit", "n", "pearson_r", "p_value"])
        for name, unit, xs, ys in tests:
            r, p = pearson(xs, ys)
            w.writerow([name, unit, len(xs), f"{r:.6f}", f"{p:.6f}"])
            print(f"  {name:<20} r = {r:+.3f}   p = {p:.3f}   ({len(xs)} {unit})")
    print(f"\nwrote {args.out_csv}")


if __name__ == "__main__":
    main()
