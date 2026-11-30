"""Loading Cocktail datasets (human corpus + LLM-rewritten twins sharing `_id`, inherited qrels)."""
import csv
import json
import os
from dataclasses import dataclass, field

ROOT = os.path.join(os.path.dirname(__file__), "..", "..", "data", "raw", "cocktail")
LLM_FILE = "llama-2-7b-chat-tmp0.2.jsonl"

# Mixed-corpus doc ids are prefixed by source so both versions can coexist in one index.
H, L = "h::", "l::"


def read_jsonl(path):
    with open(path) as f:
        return [json.loads(line) for line in f]


def write_jsonl(path, rows):
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read_qrels(path):
    qrels = {}
    with open(path) as f:
        reader = csv.reader(f, delimiter="\t")
        next(reader)
        for qid, did, score in reader:
            if int(score) > 0:
                qrels.setdefault(qid, {})[did] = int(score)
    return qrels


def doc_text(d):
    title = (d.get("title") or "").strip()
    return (title + ". " + d["text"]).strip() if title else d["text"]


@dataclass
class Cocktail:
    name: str
    human: dict = field(default_factory=dict)   # doc_id -> text
    llm: dict = field(default_factory=dict)     # doc_id -> text
    queries: dict = field(default_factory=dict)  # qid -> text
    qrels: dict = field(default_factory=dict)   # split -> {qid: {doc_id: rel}}

    def mixed_corpus(self):
        """Human and LLM versions of every doc, ids prefixed by source."""
        c = {H + k: v for k, v in self.human.items()}
        c.update({L + k: v for k, v in self.llm.items()})
        return c


def load(name, root=ROOT):
    base = os.path.join(root, f"{name}_x")
    ds = Cocktail(name)
    ds.human = {d["_id"]: doc_text(d) for d in read_jsonl(os.path.join(base, "corpus", "human.jsonl"))}
    ds.llm = {d["_id"]: doc_text(d) for d in read_jsonl(os.path.join(base, "corpus", LLM_FILE))}
    ds.queries = {q["_id"]: q["text"] for q in read_jsonl(os.path.join(base, "queries.jsonl"))}
    for split in ("train", "dev", "test"):
        p = os.path.join(base, "qrels", f"{split}.tsv")
        if os.path.exists(p):
            ds.qrels[split] = read_qrels(p)
    return ds
