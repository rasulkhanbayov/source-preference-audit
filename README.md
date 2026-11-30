# Auditing Source Preference in Retrievers Trained on Synthetic Data

Code, configurations and result summaries for the SynWeb 2027 submission of the same title (anonymous for review).

We train dense retrievers on synthetic queries generated from corpora with a controlled share of LLM-written documents.
We measure whether each retriever prefers the human or the LLM version of a relevant document, on documents it never
saw in training. No human annotation is used.

## Contents

| Path | What it holds |
|---|---|
| `code/synweb/` | Library: data loading, query generation, filters, BM25, training, evaluation, the paired preference metric |
| `code/scripts/` | Experiment drivers, analyses and figure scripts (see the table below) |
| `configs/experiments.yaml` | Every experimental setting and the script call that produced it, mapped to the paper |
| `reproduce.sh` | Runs the analyses (`analysis`, default) or the full pipeline (`all`) |
| `runs/` | Per-run summaries (`results*.jsonl`), analysis outputs, round-trip rank caches, cached shifts |
| `data/generated_queries/` | The 37 synthetic training pools as document ID, version, query and filter scores (no document text). `llama_<ds>_d<k>_*` are the extra data samples |
| `paper/figures/` | The figures used in the paper |
| `per_pair_scores.tar.gz` (separate download) | Per test-pair scores for every run (60 MB, 432 files). Needed for Tables 2 to 5 and the robustness analyses |

## Setup

```bash
conda env create -f environment.yml && conda activate synweb-audit
python code/scripts/download_data.py      # Cocktail corpora (FiQA, NFCorpus, SciFact) from the Hugging Face Hub
python code/scripts/rebuild_pools.py      # restores the exact training pools from data/generated_queries/
```

`rebuild_pools.py` reproduces our Llama-2 pools exactly. The SmolLM2 pools need the SmolLM2 rewrites, which are
generated with `code/scripts/mf.py` (see `configs/experiments.yaml`). LLM sampling is not bit-for-bit reproducible
across hardware, so regenerated rewrites differ slightly from ours.

## Reproducing the paper

```bash
tar xzf per_pair_scores.tar.gz            # restores runs/c1/*/pairs and runs/c3/*/pairs_*.jsonl
bash reproduce.sh analysis                # all tables and figures from the released results, no GPU needed
bash reproduce.sh all                     # full pipeline, about 2 GPU-days on one 16 GB GPU
```

| Paper element | Script | Main inputs |
|---|---|---|
| Figures 1 and 2 (schematics) | `make_schematics.py` | none |
| Tables 1 to 5, all values in the paper's format | `table_values.py` | `runs/c1/*` |
| Table 1 (corpora and exposure split) | `paper_numbers.py` | `runs/c1/*/results.jsonl` |
| Table 2 (shift by retriever and corpus) | `analyze_c1.py` | `runs/c1/*/pairs`, `runs/c1/shift_cache.json` |
| Figure 3 (dose curves) | `make_figures_f4p.py` | `runs/c1/*/results.jsonl` |
| Table 3 (three samples of the training data) | `analyze_e1e4.py` | `runs/c1/<ds>_llama*/pairs` |
| Table 4 (placebo-corrected exposure, human-query control) | `paper_numbers.py` | `runs/c1/*` |
| Table 5 and filter paragraph (round-trip filters at p = 0, .5, 1; monoT5) | `paper_numbers.py`, `analyze_e1e4.py` | `runs/c1/*`, rebuilt pools |
| Robustness checks and the query/document crossing in RQ1 to RQ4 (metric agreement, training sanity, length, crossing, monoT5 filter, supervised starting points) | `analyze_robustness.py` | `runs/c1/<ds>_llama*/`, `runs/probe/*` |
| Figure 4 (twin probe validity) | `analyze_probe.py`, `make_figures_f4p.py` | `runs/probe/*/results.jsonl` |
| Shared style across model families | `mf.py diag` | `runs/mf/nfcorpus/diag.json` |

`runs/c1/table_values.txt` holds every table value as reported. `analysis_c1.txt`, `analysis_e1e4.txt` and
`analysis_robustness.txt` hold the outputs behind the prose. `analysis_hsim.txt` is an exploratory analysis that is not in the paper.

## Main settings
- Query generator: Qwen2.5-3B-Instruct, one query per document, temperature 0.7.
- Contamination: Cocktail Llama-2 rewrites (the released files name temperature 0.2), and SmolLM2-1.7B-Instruct rewrites
  for NFCorpus and SciFact.
- LLM share of the generation pool: 0, .25, .5, .75 and 1, with nested pools and the same training documents at every share.
- Retrievers: Contriever (dot product and cosine), E5-base-unsupervised and unsupervised SimCSE, plus the supervised
  contriever-msmarco and e5-base-v2 on FiQA.
- Training: InfoNCE with in-batch negatives, three seeds per setting. For Contriever and E5 on FiQA and NFCorpus, two
  more samples of the training data (`c1.py --data_seed`).
- Filters: round-trip (BM25, Contriever, E5) and monoT5, at equal training size.
- Metric: human-preference rate per test pair, split into unseen, seen-as-human and seen-as-LLM documents. Exposure is
  the placebo-corrected contrast C* (`synweb.pairwise.corrected_exposure`). Conclusions use the spread over seeds and
  data samples, with query-clustered bootstrap intervals per run.

## Notes
- `dose.py` and `train.py` also contain rewrite-invariance training variants from early exploration. They are not part
  of the paper.
- The shared-style diagnostic picks its 1,000 documents with `mf.doc_ids`, which now lists test-relevant documents
  first. Our reported run used a plain shuffle, so a re-run uses a slightly different document set.
- See `NOTICE` for third-party data, models and the figure-style attribution.

## License
Code under the MIT License (`LICENSE`). Data and models keep their original licenses (`NOTICE`).
