#!/usr/bin/env bash
set -euo pipefail

# Example runner for motif-driven GI subtype discovery.
# Modify these paths before running.

PROJECT_ROOT="/home/wangxing/wwl/island-test2"
cd "$PROJECT_ROOT"

OUT="results/motif_gi_subtypes_20260425"
mkdir -p "$OUT"

# Required inputs
GI_CATALOG="results/your_gi_catalog.tsv"
FIMO_TSV="results/your_fimo/fimo.tsv"
MOTIF_FAMILY_MAP="resources/motif_family_map.tsv"
GENOME_FASTA="data/your_genomes.fasta"

# Optional inputs
WINDOW_SCORES="results/all_window_scores.tsv"
GENBANK_FILES=(data/your_genome.gbff)

# 1) Build GI x motif-family matrix
python scripts/build_gi_motif_matrix.py \
  --gi_catalog "$GI_CATALOG" \
  --fimo_tsv "$FIMO_TSV" \
  --motif_family_map "$MOTIF_FAMILY_MAP" \
  --fasta "$GENOME_FASTA" \
  --out_matrix "$OUT/gi_motif_feature_matrix.tsv" \
  --out_mapped_hits "$OUT/motif_hits_mapped_to_gi.tsv" \
  --out_family_stats "$OUT/motif_family_stats.tsv" \
  --boundary_bp 2000 \
  --pvalue_threshold 1e-4 \
  --seqid_mode exact

# 2) Cluster GIs into motif-defined subtypes
python scripts/cluster_gi_subtypes.py \
  --matrix "$OUT/gi_motif_feature_matrix.tsv" \
  --out_dir "$OUT/cluster" \
  --k 4 \
  --k_scan 2,3,4,5,6,7,8 \
  --min_prevalence 0.03 \
  --feature_suffix _density_per_kb \
  --transform log1p \
  --scale maxabs

# 3) Annotate subtypes by gene content, boundary evidence, and model behavior
python scripts/annotate_gi_subtypes.py \
  --matrix "$OUT/gi_motif_feature_matrix.tsv" \
  --assignments "$OUT/cluster/gi_subtype_assignment.tsv" \
  --out_dir "$OUT/annotation" \
  --window_scores "$WINDOW_SCORES" \
  --genbank "${GENBANK_FILES[@]}" \
  --high_prob_threshold 0.90 \
  --low_prob_threshold 0.50

# 4) Generate Markdown report
python scripts/make_gi_subtype_report.py \
  --subtype_summary "$OUT/annotation/subtype_summary.tsv" \
  --marker_motifs "$OUT/cluster/subtype_marker_motifs.tsv" \
  --annotation_enrichment "$OUT/annotation/subtype_annotation_enrichment.tsv" \
  --boundary_enrichment "$OUT/annotation/subtype_boundary_enrichment.tsv" \
  --k_scan "$OUT/cluster/subtype_k_scan.tsv" \
  --family_stats "$OUT/motif_family_stats.tsv" \
  --out_md "$OUT/subtype_report.md" \
  --title "Motif-defined GI subtype report"

echo "Done. Main report:"
echo "$OUT/subtype_report.md"
