# Motif-driven GI subtype discovery code

This package contains four scripts for converting motif hits into genomic island subtypes.

## Scripts

1. `build_gi_motif_matrix.py`

Builds a GI × motif-family matrix from:
- `gi_catalog.tsv` or `refined_gi_intervals.tsv`
- FIMO `fimo.tsv`
- `motif_family_map.tsv`
- optional genome FASTA

Outputs:
- `gi_motif_feature_matrix.tsv`
- `motif_hits_mapped_to_gi.tsv`
- `motif_family_stats.tsv`

2. `cluster_gi_subtypes.py`

Runs NMF clustering on motif-family density features.

Outputs:
- `gi_subtype_assignment.tsv`
- `subtype_marker_motifs.tsv`
- `subtype_nmf_components.tsv`
- `subtype_k_scan.tsv`
- `gi_motif_heatmap.pdf`

3. `annotate_gi_subtypes.py`

Adds biological interpretation:
- GenBank feature enrichment
- boundary evidence enrichment
- model behavior summary from window scores

Outputs:
- `gi_subtype_annotated.tsv`
- `subtype_annotation_enrichment.tsv`
- `subtype_boundary_enrichment.tsv`
- `subtype_model_behavior.tsv`
- `subtype_summary.tsv`

4. `make_gi_subtype_report.py`

Generates:
- `subtype_report.md`

## Minimal required files

```text
gi_catalog.tsv
fimo.tsv
motif_family_map.tsv
```

Recommended additional files:

```text
genome.fasta
all_window_scores.tsv
genome.gbff
```

## Suggested motif_family_map.tsv format

```tsv
motif_id	seed	family_id
1-MCTSWSAGK	ACTCTGAGG	Family_1_ACTCTG_like
Benbow_attention_TCAGAG	TCAGAG	Family_1_ACTCTG_like
2-CAGACAGAAA	CAGACAGAAA	Family_2_CAGACA_like
IslandPick_CCGGGA	CCGGGA	Family_3_CCGG_like
```

## Typical command order

See `run_motif_gi_subtyping.sh`.
