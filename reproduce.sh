#!/usr/bin/env bash
# Reproduce the paper end to end. Steps resume from saved outputs, so the script can be re-run after an interruption.
# Time on one 16 GB GPU (RTX 2000 Ada class): about 3 GPU-days in total. See configs/experiments.yaml.
#
#   bash reproduce.sh analysis   # only re-run the analyses and figures from the released results (needs no GPU;
#                                # extract per_pair_scores.tar.gz first for Tables 3 and 4)
#   bash reproduce.sh all        # full pipeline
set -uo pipefail
cd "$(dirname "$0")"
PY=${PY:-python}
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
run() { echo "[$(date +%T)] $*"; "$@" || echo "[$(date +%T)] FAILED: $*"; }
S=code/scripts

analysis() {
  run $PY $S/analyze_c1.py
  run $PY $S/paper_numbers.py
  run $PY $S/analyze_e1e4.py
  run $PY $S/analyze_robustness.py
  run $PY $S/table_values.py
  run $PY $S/analyze_probe.py
  run $PY $S/make_figures.py
  run $PY $S/make_figures_f4p.py
  run $PY $S/make_schematics.py
}

all() {
  # 1. Data and training pools
  run $PY $S/download_data.py
  for ds in fiqa nfcorpus scifact; do run $PY $S/dose.py gen --dataset "$ds"; run $PY $S/dose.py score --dataset "$ds"; done
  #    (or rebuild the exact released pools without the LLM: run $PY $S/rebuild_pools.py)
  for ds in nfcorpus scifact; do
    run $PY $S/mf.py gen --dataset "$ds" --family smol --n_docs 0
    run $PY $S/c1.py gen --dataset "$ds" --contam smol
  done
  run $PY $S/mf.py gen --dataset fiqa --family smol --n_docs 20000

  # 2. Main grid and human-query control (Table 2, Table 5)
  for base in contriever e5unsup; do
    for ds in fiqa nfcorpus scifact; do
      run $PY $S/c1.py train --dataset "$ds" --base "$base" --seeds 0 1 2
      run $PY $S/c1.py xion --dataset "$ds" --base "$base" --seeds 0 1 2
    done
    for ds in nfcorpus scifact; do run $PY $S/c1.py train --dataset "$ds" --contam smol --base "$base" --seeds 0 1 2; done
  done

  # 3. Third-retriever check (Table 2 rows Contriever-cos and SimCSE)
  for ds in fiqa nfcorpus; do
    for base in contriever_cos simcse; do
      run $PY $S/c1.py zs --dataset "$ds" --base "$base"
      run $PY $S/c1.py train --dataset "$ds" --base "$base" --shares 0 1 --seeds 0 1 2
    done
  done

  # 4. Round-trip filters (Table 4)
  for ds in nfcorpus fiqa; do
    for base in contriever e5unsup; do
      run $PY $S/c1.py train --dataset "$ds" --base "$base" --shares 0.5 --seeds 0 1 2 --methods none rt_e5unsup rt_contriever rt_bm25
    done
  done

  # 4b. Extra samples of the training data (Table 3) and filters at p = 0 and 1 (filter paragraph)
  for ds in nfcorpus fiqa; do
    for k in 1 2; do
      run $PY $S/c1.py gen --dataset "$ds" --data_seed $k --shares 0 0.5 1
      for base in contriever e5unsup; do
        run $PY $S/c1.py train --dataset "$ds" --data_seed $k --base "$base" --shares 0 0.5 1 --seeds 0 1 2
      done
    done
    for base in contriever e5unsup; do
      run $PY $S/c1.py train --dataset "$ds" --base "$base" --shares 0 1 --seeds 0 1 2 --methods rt_contriever rt_bm25
    done
  done

  # 4c. monoT5-filtered training at p = .5, and supervised starting points on FiQA (RQ1, RQ4)
  for ds in nfcorpus fiqa; do
    for base in contriever e5unsup; do
      run $PY $S/c1.py train --dataset "$ds" --base "$base" --shares 0.5 --seeds 0 1 2 --methods rerank
    done
  done
  for base in contriever e5unsup; do
    run $PY $S/c1.py cross --dataset fiqa --base "$base" --seeds 0 1 2   # query/document crossing (RQ3)
  done
  for base in contriever_msmarco e5v2; do
    run $PY $S/c1.py zs --dataset fiqa --base "$base"
    run $PY $S/c1.py train --dataset fiqa --base "$base" --shares 0 1 --seeds 0 1 2
  done

  # 4d. Generality and crossing extensions (Table 4, RQ3)
  run $PY $S/c1.py gen --dataset nq --shares 0 1
  for base in contriever e5unsup; do
    run $PY $S/c1.py train --dataset nq --base "$base" --shares 0 1 --seeds 0 1 2
    run $PY $S/c1.py cross --dataset nfcorpus --base "$base" --seeds 0 1 2
    run $PY $S/c1.py cross --dataset fiqa --data_seed 1 --base "$base" --seeds 0 1 2
    for ep in 1 6; do run $PY $S/c1.py train --dataset fiqa --epochs $ep --base "$base" --shares 0 1 --seeds 0 1 2; done
  done
  run $PY $S/c1.py gen --dataset fiqa --generator phi --shares 0 1
  for base in contriever e5unsup; do
    run $PY $S/c1.py train --dataset fiqa --generator phi --base "$base" --shares 0 1 --seeds 0 1 2
    run $PY $S/c1.py cross --dataset fiqa --generator phi --base "$base" --seeds 0 1 2
  done

  # 5. Twin probe (Figure 3) and shared style across model families
  for ds in nfcorpus scifact fiqa; do run $PY $S/probe.py --dataset "$ds" --zero_shot --trained; done
  for fam in phi qwen granite smol olmo; do run $PY $S/mf.py gen --dataset nfcorpus --family "$fam"; done
  run $PY $S/mf.py diag --dataset nfcorpus
  run $PY $S/meaning_check.py

  analysis
}

"${1:-analysis}"
