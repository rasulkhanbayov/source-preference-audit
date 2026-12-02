"""Rebuild the training pools (generation files) used in the paper from the released compact query files.

The release ships data/generated_queries/<contam>_<dataset>_pXXX.jsonl with only doc_id, pos_is_human, query and the
filter scores (rerank, rt_rank). This script adds the document text back from the corpora, so no document text is
redistributed:
  llama_<ds>_pXXX.jsonl -> runs/dose/<ds>/gen_pXXX.jsonl      (text from the Cocktail human / Llama-2 versions)
  <ds>_smol_pXXX.jsonl  -> runs/c1/<ds>_smol/gen_pXXX.jsonl   (text from Cocktail human / SmolLM2 rewrites)
  llama_<ds>_d<k>_pXXX.jsonl -> runs/c1/<ds>_llama_d<k>/gen_pXXX.jsonl  (extra data samples, c1.py --data_seed k)
  llama_<ds>_g<name>_pXXX.jsonl -> runs/c1/<ds>_llama_g<name>/gen_pXXX.jsonl  (other query generator, c1.py --generator)

SmolLM2 rewrites are read from runs/mf/<ds>/rw2_smol.jsonl. If that file is missing, create it first with
    python code/scripts/mf.py gen --dataset <ds> --family smol --n_docs 0
LLM sampling is not bit-for-bit reproducible across hardware, so regenerated rewrites differ slightly from ours.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import mf  # noqa: E402
from synweb import data  # noqa: E402

ROOT = os.path.join(os.path.dirname(__file__), "..", "..")
SRC = os.path.join(ROOT, "data", "generated_queries")


def rebuild(name):
    parts = name[:-len(".jsonl")].split("_")
    sample = ""
    if parts[0] == "llama" and len(parts) == 4:  # llama_<ds>_d<k>_pXXX or llama_<ds>_g<generator>_pXXX
        contam, ds_name, sample, p = parts
    elif parts[0] == "llama":  # llama_<ds>_pXXX
        contam, ds_name, p = parts
    else:  # <ds>_smol_pXXX
        ds_name, contam, p = parts
    ds = data.load(ds_name)
    if contam == "llama" and sample:
        llm, out = ds.llm, os.path.join(ROOT, "runs", "c1", f"{ds_name}_llama_{sample}", f"gen_{p}.jsonl")
    elif contam == "llama":
        llm, out = ds.llm, os.path.join(ROOT, "runs", "dose", ds_name, f"gen_{p}.jsonl")
    else:
        llm = mf.load_rw(ds_name, "smol")
        if not llm:
            print(f"skip {name}: SmolLM2 rewrites missing, run mf.py gen --dataset {ds_name} --family smol --n_docs 0")
            return
        out = os.path.join(ROOT, "runs", "c1", f"{ds_name}_smol", f"gen_{p}.jsonl")
    rows = []
    for r in map(json.loads, open(os.path.join(SRC, name))):
        text = ds.human.get(r["doc_id"]) if r["pos_is_human"] else llm.get(r["doc_id"])
        if text:
            rows.append({**r, "pos": text})
    data.write_jsonl(out, rows)
    print(f"{name} -> {out} ({len(rows)} rows)")


if __name__ == "__main__":
    for f in sorted(os.listdir(SRC)):
        if f.endswith(".jsonl"):
            rebuild(f)
