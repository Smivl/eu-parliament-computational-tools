import numpy as np
import pandas as pd
from config import K, MIN_SHARED, SEEDS
from analysis.communities import best_of_seeds, compare
from analysis.dimensionality import _centre

LABELS = ["group", "national party", "country"]
COLS = {"group": "group", "national party": "party", "country": "country"}


# votes minus the fit of the first k SVD dimensions (only votes the MEP cast)
def residuals(X, k=2):
    Xd = X.toarray()
    Xc, O, _ = _centre(Xd)

    # fit = projection on the first k dimensions
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
    att = np.maximum(O.mean(1, keepdims=True), 1e-9)
    fit = (Xc @ Vt[:k].T) @ Vt[:k] / att            # same scaling as the map coordinates

    # residuals only where the MEP voted
    return np.where(O, Xc - fit, 0.0), O


# cosine of the residuals over votes both MEPs cast (NaN if < min_shared)
def residual_similarity(R, O, min_shared=MIN_SHARED):
    Of = O.astype(float)

    # missing votes are 0 in R, so R @ R.T only sums over shared votes
    num = R @ R.T
    sq = (R ** 2) @ Of.T                 # sq[i, j] = sum of i's squared residuals on votes j cast

    # norms of both MEPs over the same shared votes
    den = np.sqrt(sq * sq.T)
    with np.errstate(invalid="ignore", divide="ignore"):
        sim = num / den

    # too few shared votes
    sim[(Of @ Of.T) < min_shared] = np.nan
    np.fill_diagonal(sim, np.nan)
    return sim


# k most similar (positive) and k most dissimilar (negative) per MEP, symmetric
def signed_knn(sim, k=K):
    n = len(sim)
    Wp, Wn = np.zeros((n, n)), np.zeros((n, n))
    for i in range(n):
        s = sim[i]

        # colleagues with a similarity, most similar first
        ok = np.flatnonzero(~np.isnan(s))
        order = ok[np.argsort(-s[ok], kind="stable")]

        # top k positive and bottom k negative similarities
        pos = [j for j in order[:k] if s[j] > 0]
        neg = [j for j in order[::-1][:k] if s[j] < 0]
        Wp[i, pos] = s[pos]
        Wn[i, neg] = -s[neg]

    # keep an edge if either MEP picked the other
    return np.maximum(Wp, Wp.T) - np.maximum(Wn, Wn.T)


# Louvain on the positive edges of the signed kNN graph
def residual_communities(X, k_dims=2, k_nn=K, seeds=SEEDS):
    R, O = residuals(X, k=k_dims)
    sim = residual_similarity(R, O)
    W = signed_knn(sim, k=k_nn)

    # Louvain on the positive edges only
    comm, _, _ = best_of_seeds(np.clip(W, 0, None), seeds=seeds)
    return comm, W, sim


# residual communities of one term and their AMI with each label
def run_term(g, k_dims=2, k_nn=K, seeds=SEEDS, n_perm=200):
    comm, W, sim = residual_communities(g["X"], k_dims, k_nn, seeds)
    rows = []
    for name in LABELS:
        r = compare(g["labels"][COLS[name]], comm, n_perm=n_perm)
        rows.append(dict(label=name, AMI=r["AMI"], NMI=r["NMI"], NMI_chance=r["NMI_chance"],
                         ARI=r["ARI"], n_communities=int(comm.max() + 1), k_dims=k_dims,
                         share_negative_edges=(W < 0).sum() / (W != 0).sum()))
    return pd.DataFrame(rows), comm


# share of pairs in the same community, by what the two MEPs share
def pairs_together(lab, comm, exclude=("NI",)):
    # NI left out
    keep = ~lab.group.isin(exclude).to_numpy()
    lab, comm = lab[keep], np.asarray(comm)[keep]
    i, j = np.triu_indices(len(lab), 1)
    g, c, p = lab.group.to_numpy(), lab.country.to_numpy(), lab.party.to_numpy()

    # pairs in the same community
    same = comm[i] == comm[j]
    kinds = {"same group, same national party": (g[i] == g[j]) & (p[i] == p[j]),
             "same group, different country": (g[i] == g[j]) & (c[i] != c[j]),
             "different group, same country": (g[i] != g[j]) & (c[i] == c[j]),
             "different group, different country (baseline)": (g[i] != g[j]) & (c[i] != c[j])}
    return {k: same[m].mean() for k, m in kinds.items()}


# mean similarity within communities minus between
def _contrast(sim, comm):
    i, j = np.triu_indices(len(comm), 1)
    s = sim[i, j]

    # pairs without a similarity are ignored
    ok = ~np.isnan(s)
    same = (comm[i] == comm[j])[ok]
    s = s[ok]
    return s[same].mean() - s[~same].mean()
