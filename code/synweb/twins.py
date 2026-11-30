"""Twin construction for TWIN: a meaning-preserving LLM rewrite d' of any document d.

Uses a model family (Phi) different from both the contamination source (Llama-2) and the query generator (Qwen),
and needs no knowledge of whether d is human- or LLM-written.
"""
from .generate import truncate_words

TWIN_PROMPT = ("Rewrite the following text so that it keeps exactly the same meaning, facts and level of detail. "
               "Do not add or remove information. Return only the rewritten text.\n\nText: {doc}")


# Natural rewrite request, close to the Cocktail benchmark's "Please rewrite the following text"; used for the
# multi-family twins so every family gets identical instructions.
REWRITE_PROMPT = "Please rewrite the following text in your own words, keeping its meaning.\n\n{doc}"


def make_twins(texts, model="microsoft/Phi-3.5-mini-instruct", seed=0, max_words=300, max_tokens=512,
               gpu_memory_utilization=0.85, prompt=TWIN_PROMPT, temperature=0.2, max_doc_tokens=1024):
    from vllm import LLM, SamplingParams
    llm = LLM(model=model, dtype="bfloat16", max_model_len=2048, seed=seed,
              gpu_memory_utilization=gpu_memory_utilization)
    params = SamplingParams(temperature=temperature, top_p=0.95, max_tokens=max_tokens, seed=seed)
    # Word truncation alone is not enough for token-dense text (non-Latin scripts, numbers), so also cap tokens.
    tok = llm.get_tokenizer()

    def clip(t):
        ids = tok(truncate_words(t, max_words), add_special_tokens=False)["input_ids"]
        return tok.decode(ids[:max_doc_tokens]) if len(ids) > max_doc_tokens else truncate_words(t, max_words)

    msgs = [[{"role": "user", "content": prompt.format(doc=clip(t))}] for t in texts]
    outs = llm.chat(msgs, params, use_tqdm=True)
    twins = [o.outputs[0].text.strip() for o in outs]
    del llm
    return twins
