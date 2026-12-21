#!/usr/bin/env python3
"""
Base composition and length of the reference genomes, read from the genome manifest.

One definition of GC content is used wherever the paper quotes one: guanine plus
cytosine over the resolved bases, (G+C)/(A+C+G+T). Ambiguous bases (N and the
other IUPAC codes) are excluded from the denominator. A number of the retrieved
records carry long runs of N, and counting those as "not G or C" understates the
GC content of exactly the genomes that are least complete.

The genomes are taken from the manifest, not from a glob over data/refs, so the
set is the one every experiment was run on.
"""

import csv
from collections import defaultdict


def genome_composition(manifest_path):
    """One dict per genome of the manifest: family, variant, length, resolved, gc."""
    out = []
    with open(manifest_path, newline="") as f:
        for row in csv.DictReader(f):
            g = resolved = length = 0
            with open(row["fasta_path"]) as fa:
                for line in fa:
                    if line.startswith(">"):
                        continue
                    s = line.strip().upper()
                    gc = s.count("G") + s.count("C")
                    g += gc
                    resolved += gc + s.count("A") + s.count("T")
                    length += len(s)
            out.append({"family": row["family"], "variant": row["variant"],
                        "length": length, "resolved": resolved, "gc_bases": g,
                        "gc": g / resolved if resolved else float("nan")})
    return out


def family_gc(genomes):
    """GC content per family, pooled over the resolved bases of all its genomes."""
    g, n = defaultdict(int), defaultdict(int)
    for row in genomes:
        g[row["family"]] += row["gc_bases"]
        n[row["family"]] += row["resolved"]
    return {fam: g[fam] / n[fam] for fam in g if n[fam]}


def by_family(genomes, key):
    """The per-genome values of `key`, grouped by family."""
    out = defaultdict(list)
    for row in genomes:
        out[row["family"]].append(row[key])
    return dict(out)
