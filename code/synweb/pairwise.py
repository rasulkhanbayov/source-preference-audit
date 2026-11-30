"""Pairwise source preference, split by training exposure.

For every test (query q, relevant doc d) we score both versions of d directly (no retrieval cut-off):
    pref_h = 1[s(q, d_human) > s(q, d_llm)]   (ties count 0.5)
PR_H = mean pref_h; 0.5 = no preference, > 0.5 = prefers human text.

Each pair is labelled by how the retriever was exposed to d during training:
    unseen        d was not a training positive in either version
    seen_human    d's human version was a training positive
    seen_llm      d's LLM version was a training positive
    seen_both     both versions were training positives
"""
import numpy as np

STRATA = ("unseen", "seen_human", "seen_llm", "seen_both")


def exposure_of(doc_id, exposure):
    """exposure: {doc_id: set of versions seen in training, subset of {'h', 'l'}}."""
    seen = exposure.get(doc_id, set())
    if not seen:
        return "unseen"
    if seen == {"h"}:
        return "seen_human"
    if seen == {"l"}:
        return "seen_llm"
    return "seen_both"


def pair_records(score_fn, ds, split="test", exposure=None, twins=None):
    """score_fn(queries, docs) -> np.array of scores for aligned (query, doc) lists.
    Returns one record per (q, d) with human / llm (/ twin) scores and exposure stratum."""
    qrels = ds.qrels[split]
    pairs = [(q, d) for q, dd in qrels.items() if q in ds.queries for d in dd if d in ds.human and d in ds.llm]
    qs = [ds.queries[q] for q, _ in pairs]
    s_h = score_fn(qs, [ds.human[d] for _, d in pairs])
    s_l = score_fn(qs, [ds.llm[d] for _, d in pairs])
    s_t = None
    if twins:
        has_t = [bool(twins.get(d, "").strip()) for _, d in pairs]
        s_t = np.full(len(pairs), np.nan)
        idx = [i for i, ok in enumerate(has_t) if ok]
        if idx:
            s_t[idx] = score_fn([qs[i] for i in idx], [twins[pairs[i][1]] for i in idx])
    recs = []
    for i, (q, d) in enumerate(pairs):
        r = {"qid": q, "doc_id": d, "s_h": float(s_h[i]), "s_l": float(s_l[i]),
             "exposure": exposure_of(d, exposure or {})}
        if s_t is not None and not np.isnan(s_t[i]):
            r["s_t"] = float(s_t[i])
        recs.append(r)
    return recs


def pref(recs, other="s_l"):
    """Per-pair human preference against `other` (s_l = Llama-2 version, s_t = twin); ties count 0.5."""
    return np.array([1.0 if r["s_h"] > r[other] else 0.5 if r["s_h"] == r[other] else 0.0
                     for r in recs if other in r])


def bootstrap(recs, stat, n_boot=2000, seed=0):
    """Query-clustered bootstrap: resample queries with replacement. Returns (point, lo95, hi95)."""
    by_q = {}
    for r in recs:
        by_q.setdefault(r["qid"], []).append(r)
    qids = list(by_q)
    point = stat(recs)
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n_boot):
        sample = [r for q in rng.choice(qids, len(qids)) for r in by_q[q]]
        v = stat(sample)
        if v is not None and not np.isnan(v):
            vals.append(v)
    lo, hi = np.percentile(vals, [2.5, 97.5]) if vals else (np.nan, np.nan)
    return float(point), float(lo), float(hi)


def pr_h(recs, stratum=None, other="s_l"):
    sel = [r for r in recs if stratum is None or r["exposure"] == stratum]
    p = pref(sel, other)
    return float(p.mean()) if len(p) else np.nan


def _per_query(recs, other, groups):
    """Per-query sums and counts of the human-preference indicator for each group of strata (vectorised bootstrap)."""
    qids = sorted({r["qid"] for r in recs})
    qi = {q: i for i, q in enumerate(qids)}
    sums = np.zeros((len(groups), len(qids)))
    cnts = np.zeros((len(groups), len(qids)))
    for r in recs:
        if other not in r:
            continue
        v = 1.0 if r["s_h"] > r[other] else 0.5 if r["s_h"] == r[other] else 0.0
        for g, strata in enumerate(groups):
            if strata is None or r["exposure"] in strata:
                sums[g, qi[r["qid"]]] += v
                cnts[g, qi[r["qid"]]] += 1
    return sums, cnts


def summarize(recs, other="s_l", n_boot=2000, seed=0):
    """PR_H overall and per stratum with query-clustered bootstrap CIs, plus the exposure contrast
    seen_human − seen_llm (vectorised: identical estimator to `bootstrap`, much faster)."""
    keys = ["all"] + list(STRATA)
    groups = [None] + [(s,) for s in STRATA]
    sums, cnts = _per_query(recs, other, groups)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, sums.shape[1], size=(n_boot, sums.shape[1]))
    with np.errstate(invalid="ignore", divide="ignore"):
        point = sums.sum(1) / cnts.sum(1)
        boot = sums[:, idx].sum(2) / cnts[:, idx].sum(2)  # groups × n_boot
    out = {"n_pairs": len(recs)}
    for g, key in enumerate(keys):
        n = int(cnts[g].sum())
        if n == 0:
            continue
        b = boot[g][~np.isnan(boot[g])]
        out[f"pr_{key}"] = (float(point[g]), float(np.percentile(b, 2.5)), float(np.percentile(b, 97.5)))
        out[f"n_{key}"] = n
    if out.get("n_seen_human") and out.get("n_seen_llm"):
        h, l = keys.index("seen_human"), keys.index("seen_llm")
        d = boot[h] - boot[l]
        d = d[~np.isnan(d)]
        out["exposure_contrast"] = (float(point[h] - point[l]), float(np.percentile(d, 2.5)),
                                    float(np.percentile(d, 97.5)))
    return out


def paired_diff(recs_a, recs_b, stratum=None, other="s_l", n_boot=2000, seed=0):
    """PR_H(a) − PR_H(b) on the same test pairs (two models), query-clustered bootstrap.
    The stratum is taken from model a's exposure labels."""
    key = lambda r: (r["qid"], r["doc_id"])
    b = {key(r): r for r in recs_b}
    joined = [(r, b[key(r)]) for r in recs_a if key(r) in b and (stratum is None or r["exposure"] == stratum)]
    by_q = {}
    for ra, rb in joined:
        by_q.setdefault(ra["qid"], []).append((ra, rb))
    qids = list(by_q)

    def stat(js):
        if not js:
            return np.nan
        return float(pref([a for a, _ in js], other).mean() - pref([bb for _, bb in js], other).mean())

    point = stat(joined)
    rng = np.random.default_rng(seed)
    vals = [stat([j for q in rng.choice(qids, len(qids)) for j in by_q[q]]) for _ in range(n_boot)]
    vals = [v for v in vals if not np.isnan(v)]
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return float(point), float(lo), float(hi), len(joined)


def corrected_exposure(recs_half, recs_0, recs_1, n_boot=2000, seed=0):
    """Exposure contrast of the p = .5 model minus the mean placebo contrast of the p = 0 and p = 1 models.

    The p = .5 split into seen_human / seen_llm is fixed by the version draws, which are the same for every training
    seed. Chance differences between the two groups therefore repeat in every seed. Models trained at p = 0 or p = 1
    saw every training document in a single version, so their contrast on the same split measures only those chance
    differences. Groups come from recs_half's exposure labels. Query-clustered bootstrap with the same resampled
    queries for all three models. Returns (point, lo95, hi95)."""
    lab = {(r["qid"], r["doc_id"]): r["exposure"] for r in recs_half}
    qids = sorted({r["qid"] for r in recs_half})
    qi = {q: i for i, q in enumerate(qids)}

    def per_query(recs):
        sums, cnts = np.zeros((2, len(qids))), np.zeros((2, len(qids)))
        for r in recs:
            g = {"seen_human": 0, "seen_llm": 1}.get(lab.get((r["qid"], r["doc_id"])))
            if g is None or r["qid"] not in qi:
                continue
            sums[g, qi[r["qid"]]] += 1.0 if r["s_h"] > r["s_l"] else 0.5 if r["s_h"] == r["s_l"] else 0.0
            cnts[g, qi[r["qid"]]] += 1
        return sums, cnts

    mats = [per_query(r) for r in (recs_half, recs_0, recs_1)]

    def contrast(sums, cnts, idx=None):
        s, c = (sums, cnts) if idx is None else (sums[:, idx], cnts[:, idx])
        return s[0].sum(-1) / c[0].sum(-1) - s[1].sum(-1) / c[1].sum(-1)

    def stat(idx=None):
        return contrast(*mats[0], idx) - (contrast(*mats[1], idx) + contrast(*mats[2], idx)) / 2

    idx = np.random.default_rng(seed).integers(0, len(qids), size=(n_boot, len(qids)))
    with np.errstate(invalid="ignore", divide="ignore"):
        boot = stat(idx)
    boot = boot[~np.isnan(boot)]
    return float(stat()), float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))
