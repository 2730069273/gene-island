#!/usr/bin/env bash
set -euo pipefail

PROJECT_ROOT="/home/wangxing/wwl"
RESULT_ROOT="${PROJECT_ROOT}/results/motif_training_merged_seq_bio_mge_film_no_comp_training_merged_20260429"
FOLLOWUP_DIR="${RESULT_ROOT}/followup"
LOG_DIR="${RESULT_ROOT}/followup_logs"

CONDA_PY="/var/conda/envs/nlp/bin/python"
FIMO_BIN="/var/conda/envs/nlp/bin/fimo"
TOMTOM_BIN="/var/conda/envs/nlp/bin/tomtom"

CONFIG="${PROJECT_ROOT}/configs/motif_training_merged_seq_bio_mge_film_no_comp.yaml"
WEIGHTS="${PROJECT_ROOT}/zzzzzzzzisland/checkpoints/seq_bio_mge_film_no_comp/best_gi_model.pth"
POS_FASTA="${PROJECT_ROOT}/zzzzzzzzisland/token/Benbow/training_dataset/merged_benbow_islandpick_allregions_pos.fasta"
MOTIF_MEME="${RESULT_ROOT}/streme_fullwindow_g1_vs_controls/streme_out/streme.txt"
MOTIF_XML="${RESULT_ROOT}/streme_fullwindow_g1_vs_controls/streme_out/streme.xml"
MOTIF_SUMMARY="${RESULT_ROOT}/streme_fullwindow_g1_vs_controls/streme_motif_summary.csv"
SITE_HITS="${RESULT_ROOT}/streme_fullwindow_g1_vs_controls/streme_site_hits.csv"
SCORES_TSV="${RESULT_ROOT}/whitebox_groups/all_window_scores_with_groups.tsv"
MGE_FEATURE_TSV="${PROJECT_ROOT}/gene-island/data/ann/window_mge_features.tsv"
MOTIF_DB="${PROJECT_ROOT}/zzzzzzzzisland/data/motif_db/compiled/Combined_Prokaryotes.meme"
MOTIF_CURATION="${PROJECT_ROOT}/zzzzzzzzisland/data/motif_db/curation/tf_mechanism_curation.tsv"

CONTROL_COUNT="${1:-20}"
ABLATION_BATCH_SIZE="${2:-128}"

mkdir -p "${FOLLOWUP_DIR}" "${LOG_DIR}"
cd "${PROJECT_ROOT}"
export PYTHONPATH="${PROJECT_ROOT}:${PYTHONPATH:-}"

pick_gpu() {
  nvidia-smi --query-gpu=index,memory.total,memory.used,utilization.gpu --format=csv,noheader,nounits \
    | awk -F', ' '
      BEGIN {best=-1; best_free=-1}
      {
        idx=$1; total=$2; used=$3; util=$4; free=total-used;
        if (util <= 60 && free > best_free) {
          best=idx; best_free=free;
        }
      }
      END {
        if (best >= 0) print best;
      }'
}

GPU_ID="${CUDA_VISIBLE_DEVICES:-}"
if [[ -z "${GPU_ID}" ]]; then
  GPU_ID="$(pick_gpu || true)"
fi
if [[ -z "${GPU_ID}" ]]; then
  GPU_ID="0"
fi
export CUDA_VISIBLE_DEVICES="${GPU_ID}"

echo "[INFO] result_root=${RESULT_ROOT}"
echo "[INFO] followup_dir=${FOLLOWUP_DIR}"
echo "[INFO] gpu=${CUDA_VISIBLE_DEVICES}"
echo "[INFO] control_count=${CONTROL_COUNT}"

"${CONDA_PY}" - <<'PY' > "${LOG_DIR}/01_prepare_aux_files.log" 2>&1
import csv, os, re
from Bio import SeqIO

root='/home/wangxing/wwl/results/motif_training_merged_seq_bio_mge_film_no_comp_training_merged_20260429'
out=os.path.join(root,'followup')
os.makedirs(out, exist_ok=True)
pos_fa='/home/wangxing/wwl/zzzzzzzzisland/token/Benbow/training_dataset/merged_benbow_islandpick_allregions_pos.fasta'
summary_csv=os.path.join(root,'streme_fullwindow_g1_vs_controls','streme_motif_summary.csv')
site_hits_csv=os.path.join(root,'streme_fullwindow_g1_vs_controls','streme_site_hits.csv')
scores_tsv=os.path.join(root,'whitebox_groups','all_window_scores_with_groups.tsv')
g1_fa=os.path.join(root,'whitebox_groups','G1_high_conf_positive.windows.fa')

with open(os.path.join(out,'training_merged_positive_pseudo_gi.tsv'),'w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f, fieldnames=['seq_id','island_index','refined_gi_start','refined_gi_end','refine_method','selection_source','left_anchor_method','right_anchor_method'], delimiter='\t')
    w.writeheader()
    for i,rec in enumerate(SeqIO.parse(pos_fa,'fasta'), start=1):
        w.writerow({'seq_id':rec.id,'island_index':i,'refined_gi_start':0,'refined_gi_end':len(rec.seq),'refine_method':'training_positive_sequence','selection_source':'training_merged_positive','left_anchor_method':'sequence_start','right_anchor_method':'sequence_end'})

with open(summary_csv) as f:
    rows=list(csv.DictReader(f))
family='WCTGWCAGW_family'
with open(os.path.join(out,'motif_family_map.tsv'),'w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f, fieldnames=['motif_id','seed','family_id'], delimiter='\t')
    w.writeheader()
    for r in rows:
        w.writerow({'motif_id':r['motif_id'],'seed':r['seed'],'family_id':family})

score_by_idx={}
with open(scores_tsv) as f:
    reader=csv.DictReader(f, delimiter='\t')
    for row in reader:
        score_by_idx[int(row['base_idx'])]=row

seq_map={}
for rec in SeqIO.parse(g1_fa,'fasta'):
    m=re.search(r'base_idx=(\d+)', rec.id)
    if m:
        seq_map[int(m.group(1))]=str(rec.seq).upper()

seen=set()
with open(site_hits_csv) as sf:
    reader=csv.DictReader(sf)
    for row in reader:
        m=re.search(r'base_idx=(\d+)', row['seq_ID'])
        if m:
            seen.add(int(m.group(1)))

fields=['fasta_header','seq_id','base_idx','window_start','window_end','label','context_start_in_window','context_seq']
with open(os.path.join(out,'site_ablation_export_csv.tsv'),'w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f, fieldnames=fields, delimiter='\t')
    w.writeheader()
    for base_idx in sorted(seen):
        score=score_by_idx[base_idx]
        start=int(score['window_start']); end=int(score['window_end'])
        seq_id = (
            f"base_idx={base_idx}|label={score['label']}|prob={float(score['pred_prob']):.8f}|"
            f"logit={float(score['logit']):.8f}|{score['seq_id']}|window:{start}-{end}"
        )
        fasta_header = (
            f"tok|tok|tok|tok|tok|base_idx={base_idx}|label={score['label']}|"
            f"prob={float(score['pred_prob']):.8f}|logit={float(score['logit']):.8f}|{score['seq_id']}"
        )
        w.writerow({
            'fasta_header': fasta_header,
            'seq_id': seq_id,
            'base_idx': base_idx,
            'window_start': start,
            'window_end': end,
            'label': score['label'],
            'context_start_in_window': 0,
            'context_seq': seq_map.get(base_idx, ''),
        })

print(os.path.join(out,'training_merged_positive_pseudo_gi.tsv'))
print(os.path.join(out,'motif_family_map.tsv'))
print(os.path.join(out,'site_ablation_export_csv.tsv'))
PY

rm -rf "${RESULT_ROOT}/tomtom_combined_prokaryotes"
"${TOMTOM_BIN}" -dist pearson -thresh 0.5 -oc "${RESULT_ROOT}/tomtom_combined_prokaryotes" \
  "${MOTIF_XML}" "${MOTIF_DB}" \
  > "${LOG_DIR}/02_tomtom.log" 2>&1

"${CONDA_PY}" "${PROJECT_ROOT}/scripts/annotate_tomtom_hits.py" \
  --tomtom_csv "${RESULT_ROOT}/tomtom_combined_prokaryotes/tomtom.tsv" \
  --curation_tsv "${MOTIF_CURATION}" \
  --output_csv "${RESULT_ROOT}/tomtom_combined_prokaryotes/tomtom_top_matches_annotated.csv" \
  --summary_csv "${RESULT_ROOT}/tomtom_combined_prokaryotes/tomtom_mechanism_summary.csv" \
  --query_summary_csv "${RESULT_ROOT}/tomtom_combined_prokaryotes/tomtom_query_summary.csv" \
  --top_k_per_query 15 \
  > "${LOG_DIR}/03_annotate_tomtom.log" 2>&1

"${CONDA_PY}" "${PROJECT_ROOT}/scripts/analyze_motif_distribution.py" \
  --motif_meme "${MOTIF_MEME}" \
  --genome_fasta "${POS_FASTA}" \
  --gi_tsv "${FOLLOWUP_DIR}/training_merged_positive_pseudo_gi.tsv" \
  --out_dir "${RESULT_ROOT}/fimo_distribution_positive" \
  --fimo_bin "${FIMO_BIN}" \
  --fimo_thresh 1e-4 \
  --boundary_bp 2000 \
  --outer_flank_bp 2000 \
  > "${LOG_DIR}/04_fimo_distribution.log" 2>&1

"${CONDA_PY}" - <<'PY' > "${LOG_DIR}/05_annotation_overlap_window_level.log" 2>&1
import csv, os, re, json

root='/home/wangxing/wwl/results/motif_training_merged_seq_bio_mge_film_no_comp_training_merged_20260429'
out=os.path.join(root,'annotation_overlap_window_level')
os.makedirs(out, exist_ok=True)
site_hits=os.path.join(root,'streme_fullwindow_g1_vs_controls','streme_site_hits.csv')
scores=os.path.join(root,'whitebox_groups','all_window_scores_with_groups.tsv')
mge='/home/wangxing/wwl/gene-island/data/ann/window_mge_features.tsv'

motif_baseidx=set()
with open(site_hits) as f:
    r=csv.DictReader(f)
    for row in r:
        m=re.search(r'base_idx=(\d+)', row['seq_ID'])
        if m:
            motif_baseidx.add(int(m.group(1)))

score_rows=[]
with open(scores) as f:
    r=csv.DictReader(f, delimiter='\t')
    for row in r:
        if 'G1_high_conf_positive' in row['whitebox_group']:
            score_rows.append(row)

mge_map={}
with open(mge) as f:
    r=csv.DictReader(f, delimiter='\t')
    for row in r:
        key=(row['seq_id'], int(float(row['start'])), int(float(row['end'])))
        mge_map[key]=row

features=['has_integrase','has_transposase','has_phage_related','has_recombinase','has_conjugation','has_relaxase','has_defective_phage','has_ICE']
ratio_features=['ratio_integrase','ratio_transposase','ratio_phage_related','ratio_recombinase','ratio_conjugation','ratio_relaxase','ratio_defective_phage','ratio_ICE']

def mean(vals):
    return sum(vals)/len(vals) if vals else float('nan')

presence_rows=[]
ratio_rows=[]
hit_windows=[]
bg_windows=[]
for row in score_rows:
    key=(row['seq_id'], int(row['window_start']), int(row['window_end']))
    feat=mge_map.get(key)
    if not feat:
        continue
    record={'base_idx':int(row['base_idx'])}
    for c in features+ratio_features:
        record[c]=float(feat.get(c,0) or 0)
    if int(row['base_idx']) in motif_baseidx:
        hit_windows.append(record)
    else:
        bg_windows.append(record)

for feat in features:
    hit_pos=sum(1 for r in hit_windows if r[feat] > 0.5)
    bg_pos=sum(1 for r in bg_windows if r[feat] > 0.5)
    presence_rows.append({'feature':feat,'group':'motif_hit_G1_windows','n_positive':hit_pos,'n_total':len(hit_windows),'fraction_positive':hit_pos/max(1,len(hit_windows))})
    presence_rows.append({'feature':feat,'group':'other_G1_windows','n_positive':bg_pos,'n_total':len(bg_windows),'fraction_positive':bg_pos/max(1,len(bg_windows))})

for feat in ratio_features:
    ratio_rows.append({'feature':feat,'group':'motif_hit_G1_windows','mean_value':mean([r[feat] for r in hit_windows]),'n_total':len(hit_windows)})
    ratio_rows.append({'feature':feat,'group':'other_G1_windows','mean_value':mean([r[feat] for r in bg_windows]),'n_total':len(bg_windows)})

with open(os.path.join(out,'window_feature_presence_summary.tsv'),'w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f, fieldnames=['feature','group','n_positive','n_total','fraction_positive'], delimiter='\t')
    w.writeheader(); w.writerows(presence_rows)

with open(os.path.join(out,'window_feature_ratio_summary.tsv'),'w',encoding='utf-8',newline='') as f:
    w=csv.DictWriter(f, fieldnames=['feature','group','mean_value','n_total'], delimiter='\t')
    w.writeheader(); w.writerows(ratio_rows)

with open(os.path.join(out,'annotation_overlap_metadata.json'),'w',encoding='utf-8') as f:
    json.dump({
        'n_g1_windows': len(hit_windows) + len(bg_windows),
        'n_motif_hit_g1_windows': len(hit_windows),
        'n_other_g1_windows': len(bg_windows),
        'note': 'tRNA is unavailable in window_mge_features.tsv; overlap is approximated with window-level MGE annotations'
    }, f, indent=2)
print(out)
PY

"${CONDA_PY}" "${PROJECT_ROOT}/scripts/motif_ablation_test.py" \
  --site_hits_csv "${SITE_HITS}" \
  --export_csv "${FOLLOWUP_DIR}/site_ablation_export_csv.tsv" \
  --weights "${WEIGHTS}" \
  --config "${CONFIG}" \
  --motif_summary "${MOTIF_SUMMARY}" \
  --top_motifs 1 \
  --out_prefix "${RESULT_ROOT}/motif_ablation/wctgwcagw" \
  --device cuda \
  --perturb_mode random_gc_matched \
  --control_count "${CONTROL_COUNT}" \
  --control_strategy degeneracy_gc_matched \
  --min_control_hits 5 \
  --max_control_hits_per_window 3 \
  --ablation_batch_size "${ABLATION_BATCH_SIZE}" \
  > "${LOG_DIR}/06_motif_ablation.log" 2>&1

"${CONDA_PY}" "${PROJECT_ROOT}/scripts/build_gi_motif_matrix.py" \
  --gi_catalog "${FOLLOWUP_DIR}/training_merged_positive_pseudo_gi.tsv" \
  --fimo_tsv "${RESULT_ROOT}/fimo_distribution_positive/fimo.tsv" \
  --motif_family_map "${FOLLOWUP_DIR}/motif_family_map.tsv" \
  --fasta "${POS_FASTA}" \
  --out_matrix "${RESULT_ROOT}/gi_level_density/gi_motif_feature_matrix.tsv" \
  --out_mapped_hits "${RESULT_ROOT}/gi_level_density/gi_motif_hits_mapped.tsv" \
  --out_family_stats "${RESULT_ROOT}/gi_level_density/motif_family_stats.tsv" \
  --boundary_bp 2000 \
  --pvalue_threshold 1e-4 \
  > "${LOG_DIR}/07_gi_level_density.log" 2>&1

echo "[OK] followup finished"
