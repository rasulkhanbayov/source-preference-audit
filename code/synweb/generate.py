"""InPars-style synthetic query generation with vLLM.

Few-shot examples are generic, hand-written MS MARCO-style pairs (not drawn from any evaluation dataset),
so no test or train queries leak into generation.
"""
import random

FEW_SHOT = [
    ("The Golden Gate Bridge is a suspension bridge spanning the Golden Gate strait, the one-mile-wide "
     "channel between San Francisco Bay and the Pacific Ocean. It opened to traffic in 1937 and was the "
     "longest suspension bridge main span in the world at the time.",
     "when did the golden gate bridge open"),
    ("Vitamin D helps the body absorb calcium and phosphate from the diet. A lack of vitamin D can lead to "
     "bone deformities such as rickets in children, and bone pain caused by a condition called "
     "osteomalacia in adults.",
     "what does vitamin d deficiency cause"),
    ("A Roth IRA is an individual retirement account to which you contribute after-tax dollars. Because "
     "taxes are paid up front, qualified withdrawals in retirement, including earnings, are tax-free.",
     "are roth ira withdrawals taxed"),
]

INSTRUCTION = ("Write one short search query that a user might type into a search engine to find the "
               "document below. Return only the query.")


def truncate_words(text, n=300):
    words = text.split()
    return " ".join(words[:n])


def build_messages(doc, doc_text=None):
    """doc_text: an already-shortened document (see fit_to_context); default is the 300-word cut."""
    shots = "\n\n".join(f"Document: {d}\nQuery: {q}" for d, q in FEW_SHOT)
    text = truncate_words(doc) if doc_text is None else doc_text
    return [{"role": "user", "content": f"{INSTRUCTION}\n\n{shots}\n\nDocument: {text}\nQuery:"}]


def fit_to_context(tok, doc, max_model_len, max_tokens):
    """Messages for doc. Only a prompt longer than the context (which vLLM rejects) is changed: its document tokens are
    cut so that the prompt plus max_tokens fits. Every prompt that fits is left exactly as before, so earlier pools stay
    reproducible. Token-dense text (numbers, non-Latin scripts) can exceed the context even after the 300-word cut."""
    msgs = build_messages(doc)
    ids = tok.apply_chat_template(msgs, tokenize=True, add_generation_prompt=True)
    n = len(ids["input_ids"] if hasattr(ids, "keys") else ids)  # newer tokenizers return a BatchEncoding
    if n <= max_model_len:
        return msgs, False
    ids = tok(truncate_words(doc), add_special_tokens=False)["input_ids"]
    keep = max(1, len(ids) - (n - max_model_len) - max_tokens - 8)
    return build_messages(doc, tok.decode(ids[:keep])), True


def clean_query(text):
    q = text.strip().split("\n")[0].strip().strip('"').strip()
    if q.lower().startswith("query:"):
        q = q[6:].strip()
    return q


def sample_docs(ds, n_docs, source="human", llm_share=0.0, seed=0):
    """Sample docs to generate from. source='mixed' draws each doc's LLM version with prob llm_share."""
    rng = random.Random(seed)
    ids = sorted(set(ds.human) & set(ds.llm))
    rng.shuffle(ids)
    ids = ids[:n_docs]
    out = []
    for d in ids:
        if source == "human":
            is_h = True
        elif source == "llm":
            is_h = False
        else:
            is_h = rng.random() >= llm_share
        out.append({"doc_id": d, "pos_is_human": is_h, "pos": ds.human[d] if is_h else ds.llm[d]})
    return out


def generate_queries(docs, model="Qwen/Qwen2.5-3B-Instruct", n_per_doc=1, temperature=0.7, seed=0,
                     max_tokens=48, gpu_memory_utilization=0.85):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, seed=seed,
              gpu_memory_utilization=gpu_memory_utilization, enable_prefix_caching=True)
    params = SamplingParams(n=n_per_doc, temperature=temperature, top_p=0.95, max_tokens=max_tokens,
                            seed=seed, logprobs=0)
    tok = llm.get_tokenizer()
    fitted = [fit_to_context(tok, d["pos"], 2048, max_tokens) for d in docs]
    if any(clipped for _, clipped in fitted):
        print(f"[gen] {sum(c for _, c in fitted)} documents cut to fit the context", flush=True)
    outs = llm.chat([m for m, _ in fitted], params, use_tqdm=True)
    rows = []
    for d, o, (_, clipped) in zip(docs, outs, fitted):
        for c in o.outputs:
            q = clean_query(c.text)
            if q:
                rows.append({**d, "query": q, "cum_logprob": c.cumulative_logprob,
                             "n_tokens": len(c.token_ids), **({"clipped": True} if clipped else {})})
    del llm
    return rows
