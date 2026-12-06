"""Choosing demonstrations for few-shot prompts.

`k` is the number of demonstrations per label, so a prompt always shows the three labels equally
often (an unbalanced set shifts predictions towards the majority label, Zhao et al. 2021).

random: one draw of k per label from the source pool (seed `choice_seed`), the same set for every
        test item; its order is a separate permutation (seed `order_seed`), so the effect of which
        demonstrations are shown and the effect of their order can be measured apart.
knn:    for every test item, the k most similar source pairs of each label (TF-IDF cosine on
        premise + hypothesis, Liu et al. 2022), most similar last.
"""
import itertools

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer


def random_set(labels: np.ndarray, source: np.ndarray, k: int, choice_seed: int, order_seed: int,
               perm: int | None = None) -> np.ndarray:
    """perm (k=1 only): the index of one of the 6 orders of (entailment, neutral, contradiction)."""
    rng = np.random.default_rng([choice_seed, 7])
    picked = np.concatenate([rng.choice(source[labels[source] == y], k, replace=False) for y in range(3)])
    if perm is not None:
        return picked[np.array(list(itertools.permutations(range(3)))[perm])]
    return np.random.default_rng([order_seed, 11]).permutation(picked)


def knn_sets(texts: list[str], labels: np.ndarray, source: np.ndarray, queries: list[str], k: int,
             chunk: int = 500) -> np.ndarray:
    """(n_queries, 3k) indices into the source rows' original positions, ordered least to most similar."""
    vec = TfidfVectorizer(min_df=2, sublinear_tf=True, dtype=np.float32)
    s = vec.fit_transform([texts[i] for i in source])
    q = vec.transform(queries)
    out = np.empty((len(queries), 3 * k), dtype=np.int64)
    by_label = [np.flatnonzero(labels[source] == y) for y in range(3)]
    for start in range(0, len(queries), chunk):
        sim = (q[start:start + chunk] @ s.T).astype(np.float32).toarray()
        cols = []
        for rows in by_label:
            top = rows[np.argpartition(-sim[:, rows], k, axis=1)[:, :k]]
            cols.append(top)
        top = np.concatenate(cols, 1)                       # (chunk, 3k)
        order = np.argsort(np.take_along_axis(sim, top, 1), axis=1)   # ascending similarity
        out[start:start + chunk] = source[np.take_along_axis(top, order, 1)]
    return out
