# Scripts

## `make_genome_inventory.py`

Regenerates [docs/GENOME_INVENTORY.txt](../docs/GENOME_INVENTORY.txt) from
`data/manifests/genome_manifest_multi.csv`. The inventory is the human-readable
provenance record of every NCBI accession used, grouped by family and variant,
with each isolate's CV fold.

```bash
python3 scripts/make_genome_inventory.py
```

The inventory is derived entirely from the manifest, so it never needs editing
by hand. Regenerate it whenever the genome manifest changes.

## `make_taxonomy.py`

Regenerates [docs/TAXONOMY.md](../docs/TAXONOMY.md), the listing of the 58
classes and their accessions, from the same manifest.

```bash
python3 scripts/make_taxonomy.py
```
