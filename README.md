# PatBiNN, 58-class evaluation

Code, data manifests and results behind the 58-class hierarchical classifier
of PatBiNN. The classifier
is a hardware-oriented **binarized neural network** that assigns a single
150 bp Illumina read to one of 58 virus variants through a two-stage
**mixture of experts**: a family router, then one of eight per-family variant
experts.

The headline accuracy figures come from **genome-level five-fold
cross-validation** on 542 real NCBI isolates. The size and encoding sweeps, the
Kraken2 comparison and the error-rate study use fold 1 only; the
reads-per-sample sweep uses all five folds. Whole genomes are withheld from
training, never merely some of their reads, so a model is only tested on
viruses whose genome it has never seen.

This repository contains the software side only: data construction, training,
evaluation and the experiments. All accuracy figures come from a functional
simulation of binary inference (`XNOR` and `POPCOUNT` with a majority
threshold). Hardware is out of scope; see [Citation](#citation) for the work
this builds on.

---

## Results

Five-fold mean ± standard deviation. *Per-sample* is the majority vote over
a specimen's reads, the number that matters operationally. *Pipeline*
per-read accuracy routes each read by the router's own prediction and needs
family and variant both right: the 58-way task the flat baselines also
solve. *Oracle* hands the expert the true family and so isolates the variant
stage.

| Configuration | Per read, family | Per read, pipeline | Per read, oracle | **Per sample** |
|---|---|---|---|---|
| **Hierarchical, binary** | 97.76 ± 0.69 | 90.09 ± 1.74 | 91.91 ± 1.60 | **99.72 ± 0.62** |
| Hierarchical, float32 | 99.57 ± 0.22 | 98.60 ± 0.48 | 98.87 ± 0.35 | 99.91 ± 0.14 |
| Flat 58-way, 1024×128 (1.19 M parameters) | n/a | 43.55 ± 3.19 | n/a | 88.94 ± 4.17 |
| Flat 58-way, 1088×1088 (2.36 M weights, equal compute per read) | n/a | 80.76 ± 5.85 | n/a | 98.80 ± 1.30 |
| Flat 58-way, 2768×2768 (10.66 M parameters, equal size) | n/a | 92.87 ± 5.28 | n/a | 98.96 ± 1.85 |

Four things this run establishes:

1. **It generalizes to unseen genomes.** 99.72% per sample on wholly held-out
   isolates, every one of the 58 classes represented by at least three
   independent genomes.
2. **The hierarchy buys compute, not accuracy at equal size.** A flat network
   of the same 10.7 M parameters reaches 92.87% per read and 98.96% per sample,
   not significantly different from the hierarchy (p = 0.39 and 0.24), but
   evaluates 4.5 times as many weights per read. A flat network evaluating the
   same 2.36 M weights per read reaches 80.76% per read: the hierarchy leads by
   9.33 points (p = 0.018; 0.08 corrected for the overlap of the training sets)
   and by 0.92 points per sample (p = 0.14, not significant). The earlier gap to
   the 1.19 M flat network (43.55%) is a capacity effect.
3. **Binarization is affordable.** The binary network gives up 0.18 points
   per sample against its float32 twin (99.72% against 99.91%), inside its
   own fold-to-fold spread, with every weight and activation held to ±1.
4. **Router capacity matters, and depth helps.** Per read, single-layer routers
   reach 64.3 to 84.8% and two-layer routers 75.6 to 97.1%; the widest
   single-layer router (512, 84.8%) beats the narrowest two-layer one (128×64,
   75.6%), and a three-layer router reaches 98.0% (`results/router_sweep.csv`,
   fold 1).

Macro-averaged over the 58 classes, the classifier reaches 89.20% precision,
90.86% sensitivity and an F1 of 89.96%. Per-class, per-family and confusion
figures are in `results/`, and every table of the paper is reproduced with
its source file named in **[docs/RESULTS.md](docs/RESULTS.md)**.

### Against Kraken2

Benchmarked against [Kraken2](https://github.com/DerrickWood/kraken2) on
identical reads, with Kraken2's database built from exactly the genomes
PatBiNN was allowed to train on.

Per read, Kraken2 leads at every error rate, uncorrupted reads included
(91.47% against 90.57% clean, 80.69% against 61.22% at 5% error), because it
needs only a few surviving exact matches whereas a bag-of-k-mers vector
degrades as a whole. Kraken2's failure mode is abstention: it leaves 5% of
reads unclassified on clean data and 54% at 10% error.

Per sample, Kraken2's unclassified reads are counted as incorrect votes, as
every wrong read of PatBiNN is, so that both are held to a never-abstain
standard. PatBiNN then leads at every error rate, reaching 94.04% against
37.46% at 10% error (McNemar's test, p < 0.001 at every rate; descriptive,
since the 654 samples are six replicates of 109 isolates). If Kraken2 instead
votes only over the reads it classifies, discarding its abstentions, the two
stay within 1.4 points of each other and the difference is not significant at
any error rate. PatBiNN has no abstention mechanism, so the first rule is the
like-for-like one.

### Interpretability

Shapley attribution over the router's 1024 input bits, at 2,048 permutations
per read, shows that no single k-mer is decisive (the most informative carries
2.1% of the family label's information) and that the attribution recovers the
genomes' GC content (Pearson 0.961). Two independently seeded runs agree to a
Spearman correlation of 0.907. The router's decision margin separates its
errors: withholding the 5% least confident reads removes about two thirds of
routing errors. `src/explain_router.py`, `src/compare_shap_runs.py` and
`src/abstain_router.py` produce these.

---

## Repository layout

```
src/                       Model, training, evaluation and experiment drivers

  Library
    BNN_model.py           BinaryMLP (binarized, straight-through estimator)
                           + StandardMLP (float32 twin, identical interface)
    moe_model.py           build_moe(): router + 8 per-family experts
    moe_dataset.py         Manifest loading, k-mer vectorization, index remapping
    kmer_encoding.py       Bag-of-k-mers: extract, build vocabulary, vectorize
    training_utils.py      Shared training loop

  Training and evaluation
    train_moe.py           Stage-wise hierarchical training (router, then experts)
    evaluate_moe.py        Per-read and per-sample majority-vote evaluation
    eval_perread_leaf.py   Pipeline-mode per-read accuracy, per-class metrics, confusion
    train_flat.py          Flat 58-way baseline
    evaluate_flat.py         (no hierarchy; the control the hierarchy must beat)
    train_final_model.py   The deployable model: all isolates, no holdout

  Experiments
    run_cv.py              Genome-level K-fold CV orchestrator
    aggregate_cv_results.py  Combines per-fold JSON into mean ± std
    sweep_router.py        Router size/depth sweep (experts restored)
    sweep_experts.py       Expert size/depth sweep (router restored)
    sweep_architecture.py  Joint router/expert grid; shared sweep helpers
    sweep_cross_combos.py  Confirms router and expert sizing do not interact
    sweep_read_counts.py   Reads per sample a confident call needs
    sweep_error_rates.py   Robustness to injected substitution error
    run_encoding_experiment.py   One input-encoding variant (k, canonical, width)
    compare_kraken2.py     Kraken2 baseline: build database, run matched sweep
    explain_router.py      Shapley attribution of routing decisions
    compare_shap_runs.py   Agreement between independently seeded attribution runs
    abstain_router.py      Margin-based abstention over every read of a split
    analyse_router_errors.py  Family confusion and read properties of misrouted reads
    plot_router_explain.py Interpretability figures
    plot_paper_figures.py  The paper's results figures, from the result CSVs
    plot_results.py        Diagnostic figures

data/                      Dataset construction and the manifests
  download_genomes.py      NCBI multi-isolate downloader (+ fold assignment)
  simulate_reads.py        ART Illumina read simulator
  manifests/               The curated manifests, see data/README.md

results/                   Every experiment's output, see results/README.md

scripts/                   Utilities, see scripts/README.md
  make_genome_inventory.py Regenerates the genome provenance record
  make_taxonomy.py         Regenerates the class and accession listing

docs/
  ARCHITECTURE.md          Network design: router, experts, binarization
  PIPELINE.md              Data flow: download -> simulate -> folds -> train
  TRAINING.md              Optimizer, schedule, stopping rule, seeds, versions
  TAXONOMY.md              The 58 classes, their accessions, what a variant is
  EXPERIMENTS.md           Why each experiment is designed the way it is
  RESULTS.md               Full results, per-fold tables, limitations
  GENOME_INVENTORY.txt     Every accession used, by class and fold

tests/test_smoke.py        Repository integrity checks
```

Run anything in `src/` by path from the repository root, for example
`python3 src/run_cv.py`. Python puts the script's directory on `sys.path`, so
the modules find each other, while relative paths such as
`data/manifests/...` resolve from the root as documented.

## What is not in the repository

- **Genomes and reads** (21 MB and 6.4 GB). Regenerated from NCBI by the two
  scripts in `data/`; the manifests record exactly what was built, and
  `docs/TAXONOMY.md` lists every accession.
- **Trained checkpoints** (1.1 GB). Retraining follows the Quickstart.
  Training is not seeded (see `docs/TRAINING.md`), so a retrained model
  reproduces the reported figures to within fold-to-fold variation rather
  than to the decimal. The result files in `results/` are the record of the
  runs the paper reports.
- **The container image** (3.5 GB). Built in one command from `patbinn.def`.

## Tests

`tests/test_smoke.py` trains nothing. It checks what rots silently when code
moves or results are regenerated by hand: every module imports, every result
CSV parses with no blank metric cells, the manifests satisfy the genome-level
no-leakage invariant, the dataset is the size the docs claim, and no document
points at a file that is gone.

```bash
# Full suite (the import check needs torch, so use the container)
apptainer exec patbinn.sif python3 -m pytest tests/ -q

# Or without pytest, without torch
python3 tests/test_smoke.py
```

The same checks run in CI on every push (`.github/workflows/smoke.yml`).

---

## Quickstart

Requires [Apptainer](https://apptainer.org/) and an NVIDIA GPU. The container
carries PyTorch, CUDA and the ART read simulator.

```bash
# 0. Build the container (~15 min)
apptainer build --fakeroot patbinn.sif patbinn.def

# 1. Download the reference genomes (58 classes, up to 10 isolates each)
python3 data/download_genomes.py \
  --manifest data/manifests/generalization_manifest.csv \
  --out_dir data/refs \
  --genome_manifest_out data/manifests/genome_manifest_multi.csv \
  --num_isolates 10 --k_folds 5

# 2. Simulate Illumina reads from those genomes
apptainer exec --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
  python3 data/simulate_reads.py \
  --genome_manifest data/manifests/genome_manifest_multi.csv \
  --reads_dir data/reads_multi \
  --sample_manifest_out data/manifests/cv_sample_manifest.csv \
  --num_replicates 6 --read_length 150 --coverage 30

# 3. Genome-level five-fold cross-validation (the main result)
apptainer exec --nv --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
  python3 src/run_cv.py \
  --cv_sample_manifest data/manifests/cv_sample_manifest.csv --k_folds 5

# 4. Pipeline-mode per-read accuracy, per-class metrics and confusion
apptainer exec --nv --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
  python3 src/eval_perread_leaf.py

# 5. Aggregate and plot
python3 src/aggregate_cv_results.py \
  --results_dir results/cv_hierarchical_binary --out_csv results/cv_results.csv
apptainer exec --bind $(pwd):/workspace --pwd /workspace patbinn.sif \
  python3 src/plot_paper_figures.py

# 6. Kraken2 comparison. The defaults reproduce the paper: the database holds
#    the 324 isolates of folds 0, 3 and 4 (test fold 1 and validation fold 2
#    are left out), listed in results/kraken2_reference_genomes.csv.
python3 src/compare_kraken2.py --build --classify
```

For the baselines, pass `--classifier flat` (with `--expert_hidden_sizes W W`
for the width of its two hidden layers) or `--precision float32` to step 3,
each with its own `--results_dir`, `--checkpoints_dir`, `--vocab_dir` and
`--manifests_dir`. Each sweep's exact invocation is in
[docs/EXPERIMENTS.md](docs/EXPERIMENTS.md). `--only_fold i` trains one fold, so
the five folds can run as separate jobs on any scheduler.

---

## Citation

If you use this code, the manifests or the results, please cite the work this
repository builds on, and the accompanying article on the 58-class evaluation
once it is published (its reference will be added here):

```bibtex
@inproceedings{harary2026patbinn,
  title        = {PatBiNN: A 65 nm Processing-in-CAM Based BNN Implementation
                  for Pathogen Genome Classification},
  author       = {Harary, Yuval and Sharoni, Almog and Garz{\'o}n, Esteban and Yavits, Leonid},
  booktitle    = {2026 Design, Automation \& Test in Europe Conference (DATE)},
  pages        = {1--7},
  year         = {2026},
  organization = {IEEE}
}
```

[CITATION.cff](CITATION.cff) carries the same information. If you use the
Kraken2 comparison, please also cite Kraken2 (Wood, Lu and Langmead, *Genome
Biology*, 2019).

## License

Released under the MIT License, see [LICENSE](LICENSE).
