"""Download the Cocktail benchmark corpora used in the paper (FiQA, NFCorpus, SciFact, NQ) from the Hugging Face Hub.

Creates data/raw/cocktail/<name>_x/ with corpus/human.jsonl, corpus/llama-2-7b-chat-tmp0.2.jsonl, queries.jsonl and
qrels/{train,dev,test}.tsv, which is the layout synweb/data.py expects.
Cocktail: Dai et al., Findings of ACL 2024, https://github.com/KID-22/Cocktail
"""
import os
import zipfile

from huggingface_hub import hf_hub_download

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "cocktail")

if __name__ == "__main__":
    os.makedirs(ROOT, exist_ok=True)
    for name in ("fiqa", "nfcorpus", "scifact", "nq"):
        path = hf_hub_download(f"IR-Cocktail/{name}", f"{name}.zip", repo_type="dataset", local_dir=ROOT)
        with zipfile.ZipFile(path) as z:
            z.extractall(os.path.join(ROOT, f"{name}_x"))
        print("ready:", os.path.join(ROOT, f"{name}_x"))
