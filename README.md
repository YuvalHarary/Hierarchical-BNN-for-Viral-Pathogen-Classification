# PatBiNN, 58-class evaluation

Code, data manifests and results behind the 58-class hierarchical classifier
of the PatBiNN journal paper (*Computers in Biology and Medicine*, under review). The classifier
is a hardware-oriented **binarized neural network** that assigns a single
150 bp Illumina read to one of 58 virus variants through a two-stage
**mixture of experts**: a family router, then one of eight per-family variant
experts.

Every accuracy figure here comes from **genome-level five-fold
cross-validation** on 542 real NCBI isolates. Whole genomes are withheld from
training, never merely some of their reads, so a model is only tested on
viruses whose genome it has never seen.

The 10-class classifier measured on the fabricated 65 nm chip is described in
the DATE 2026 paper cited below. This repository covers the 58-class
extension, which is evaluated by bit-accurate simulation of the in-CAM
computation rather than on silicon.

---

## Results

Five-fold mean ± standard deviation. *Per-sample* is the majority vote over
a specimen's reads, the number that matters operationally. *Pipeline*
per-read accuracy routes each read by the router's own prediction and needs
family and variant both right: the 58-way task the flat baseline also
solves. *Oracle* hands the expert the true family and so isolates the variant
stage.

| Configuration | Per read, family | Per read, pipeline | Per read, oracle | **Per sample** |
|---|---|---|---|---|
| **Hierarchical, binary** | 97.76 ± 0.69 | 90.09 ± 1.74 | 91.91 ± 1.60 | **99.72 ± 0.62** |
| Hierarchical, float32 | 99.57 ± 0.22 | 98.60 ± 0.48 | 98.87 ± 0.35 | 99.91 ± 0.14 |
| Flat 58-way, binary | n/a | 43.55 ± 3.19 | n/a | 88.94 ± 4.17 |

Four things this run establishes:

1. **It generalizes to unseen genomes.** 99.72% per sample on wholly held-out
   isolates, every one of the 58 classes represented by at least three
   independent genomes.
2. **The hierarchy does the work.** 90.09% against 43.55% per read on the
   identical task, and 99.72% against 88.94% per sample.
3. **Binarization is affordable.** The binary network gives up 0.18 points
   per sample against its float32 twin (99.72% against 99.91%), inside its
   own fold-to-fold spread, with every weight and activation held to ±1.
4. **Two hidden layers are necessary.** No single-layer router reaches any
   two-layer router per read (64.3 to 84.8% against 75.6 to 98.0%).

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

Per sample, the result depends on how Kraken2's abstentions are scored, and
both rules are reported. Under Kraken2's own convention, a majority vote over
only the reads it classifies, the two stay within 1.4 points of each other and
McNemar's test finds no significant difference at any error rate. Under the
standard PatBiNN is held to, in which every unclassified read counts as an
incorrect vote, PatBiNN leads at every error rate, reaching 94.04% against
37.46% at 10% error. PatBiNN has no abstention mechanism, so the second rule
is the like-for-like one; the first is not claimed as a win in either
direction.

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

scripts/                   Cluster jobs and utilities, see scripts/README.md
  slurm/                   The job scripts that produced these results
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

For the baselines, set `CLASSIFIER=flat` or `PRECISION=float32` on step 3.
Each sweep's exact invocation is in [docs/EXPERIMENTS.md](docs/EXPERIMENTS.md);
on a Slurm cluster, submit the job chain from [scripts/slurm/](scripts/slurm/)
instead, see [scripts/README.md](scripts/README.md).

---

## Citation

If you use this work, please cite the journal paper once it is published
(placeholder below) and the DATE paper that describes the fabricated chip.
[CITATION.cff](CITATION.cff) carries the same information.

```bibtex
@article{harary2026hierarchical,
  title   = {Hierarchical Binary Neural Network for Viral Pathogen
             Classification in Content-Addressable Memory},
  author  = {Harary, Yuval and Rechef, Eyal and Sharoni, Almog and
             Garz{\'o}n, Esteban and Yavits, Leonid},
  journal = {Computers in Biology and Medicine},
  year    = {2026},
  note    = {Under review. TODO: volume, pages and DOI on publication}
}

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

## License

Released under the MIT License, see [LICENSE](LICENSE).
