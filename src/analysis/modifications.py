# Tests of our two modifications: signed Louvain and multistage PCY
import numpy as np
import pandas as pd
from config import K, SEEDS
from algorithms.signed_louvain import louvain_signed, signed_modularity, modularity
from algorithms import frequent_itemsets as fi
from analysis.communities import best_of_seeds
from analysis import residual_graph as rg


def _best_signed(W, seeds, gamma=1.0):
    runs = [louvain_signed(W, seed=s, gamma=gamma) for s in seeds]

    # run with the highest signed modularity
    return max(runs, key=lambda r: signed_modularity(W, r, gamma))


# cluster on half A of the votes, score on half B
def signed_vs_positive(X, k_dims=2, k_nn=K, n_splits=3, seeds=SEEDS,
                       gammas=(1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.5), seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for split in range(n_splits):
        # split the votes at random into halves A and B
        cols = rng.permutation(X.shape[1])
        A, B = np.sort(cols[: len(cols) // 2]), np.sort(cols[len(cols) // 2:])

        # graph from half A, similarities and graph from half B
        RA, OA = rg.residuals(X[:, A], k=k_dims)
        WA = rg.signed_knn(rg.residual_similarity(RA, OA), k=k_nn)
        RB, OB = rg.residuals(X[:, B], k=k_dims)
        simB = rg.residual_similarity(RB, OB)
        WB = rg.signed_knn(simB, k=k_nn)

        # both methods only see half A
        pos, _, _ = best_of_seeds(np.clip(WA, 0, None), seeds=seeds)
        sig = _best_signed(WA, seeds)
        # signed run with about as many communities as `pos`
        cands = [(abs(c.max() - pos.max()), g, c) for g in gammas
                 for c in [_best_signed(WA, seeds[:5], g)]]

        # closest number of communities, lowest gamma on a tie
        _, g_m, sig_m = min(cands, key=lambda x: (x[0], x[1]))

        # score each partition on half B, and a shuffled copy as a baseline
        for method, comm, g in [("positive edges only", pos, 1.0), ("signed", sig, 1.0),
                                ("signed, matched size", sig_m, g_m)]:
            shuffled = rng.permutation(comm)
            rows.append(dict(split=split, method=method, gamma=g, n_communities=int(comm.max() + 1),
                             heldout_signed_modularity=signed_modularity(WB, comm),
                             heldout_positive_modularity=modularity(np.clip(WB, 0, None), comm),
                             heldout_contrast=rg._contrast(simB, comm),
                             shuffled_contrast=rg._contrast(simB, shuffled)))
    return pd.DataFrame(rows)


# do the edges of half A keep their sign in half B?
def edge_replication(X, k_dims=2, k_nn=K, seed=0):
    rng = np.random.default_rng(seed)

    # same random halves as above
    cols = rng.permutation(X.shape[1])
    A, B = np.sort(cols[: len(cols) // 2]), np.sort(cols[len(cols) // 2:])
    RA, OA = rg.residuals(X[:, A], k=k_dims)
    RB, OB = rg.residuals(X[:, B], k=k_dims)
    WA = rg.signed_knn(rg.residual_similarity(RA, OA), k=k_nn)
    sB = rg.residual_similarity(RB, OB)

    # look up A's positive and negative edges in B's similarities
    pos, neg = WA > 0, WA < 0
    return dict(mean_positive_weight=WA[pos].mean(), mean_negative_weight=-WA[neg].mean(),
                positive_kept_sign=np.nanmean(sB[pos] > 0), negative_kept_sign=np.nanmean(sB[neg] < 0))


# support 0.5 for FOR baskets and 0.01 for rebel baskets
def pcy_variants(baskets_by_name, n_buckets=10_007, repeats=3):
    algos = [("A-priori", fi.apriori), ("PCY", fi.pcy), ("multistage PCY", fi.pcy_multistage)]
    rows = []
    for name, b in baskets_by_name.items():
        s = 0.5 if name.startswith("FOR") else 0.01

        # A-priori runs first and is the reference
        ref = None
        for algo, f in algos:
            kw = {} if algo == "A-priori" else dict(n_buckets=n_buckets)

            # median time over `repeats` runs
            times = []
            for _ in range(repeats):
                fr, st = f(b, s, max_size=2, **kw)
                times.append(st["time_s"])
            ref = fr if ref is None else ref
            rows.append(dict(baskets=name, support=s, algorithm=algo, identical_to_apriori=fr == ref,
                             passes=st["passes"], frequent_pairs=st["frequent"].get(2, 0),
                             pair_candidates=st["candidates"][2],
                             false_candidates=st["candidates"][2] - st["frequent"].get(2, 0),
                             pass2_bytes=st["memory_bytes"][2], time_s=float(np.median(times))))
    return pd.DataFrame(rows)
