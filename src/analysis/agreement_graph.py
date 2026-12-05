# MEP x vote matrices, pairwise agreement and the kNN agreement graph (sparse, so fast)
import numpy as np
import pandas as pd
import scipy.sparse as sp
from config import TERMS, POSITIONS, MIN_VOTES, MIN_SHARED, K


# FOR/AGAINST on contested votes of one term, for MEPs with >= min_votes
def term_records(d, term, vote_ids=None, min_votes=MIN_VOTES):
    votes = d["votes"]
    v = votes[(votes.term == term) & votes.contested]
    if vote_ids is not None:
        v = v[v.vote_id.isin(vote_ids)]
    mv = d["member_votes"]
    mv = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]

    # drop MEPs with fewer than min_votes records
    n = mv.groupby("member_id", observed=True).size()
    mv = mv[mv.member_id.isin(n[n >= min_votes].index)]
    return mv


# most common group, country and party of each MEP
def member_labels(mv):
    def mode(s):
        return s.astype("string").fillna("none").mode().iloc[0]

    # MEPs can switch, so take each MEP's most common value
    lab = mv.groupby("member_id", observed=True).agg(
        group=("group_code", mode), country=("country_code", mode), party=("party", mode),
        n_votes=("vote_id", "size"))
    return lab


# +1 FOR, -1 AGAINST, 0 missing
def vote_matrix(mv, members, vote_ids=None):
    if vote_ids is None:
        vote_ids = np.sort(mv.vote_id.unique())

    # row number of each member and column number of each vote
    mi = pd.Series(np.arange(len(members)), index=members)
    vi = pd.Series(np.arange(len(vote_ids)), index=vote_ids)
    r = mi.reindex(mv.member_id).to_numpy()
    c = vi.reindex(mv.vote_id).to_numpy()

    # skip records whose member or vote is not in the matrix
    ok = ~(np.isnan(r) | np.isnan(c))
    val = np.where(mv.position.to_numpy() == "FOR", 1.0, -1.0)
    X = sp.csr_matrix((val[ok], (r[ok].astype(int), c[ok].astype(int))),
                      shape=(len(members), len(vote_ids)))
    return X, np.asarray(vote_ids)


# share of shared votes where two MEPs agree = (shared + X X^T) / (2 * shared)
def agreement(X, min_shared=MIN_SHARED):
    O = abs(X)                                   # 1 where the MEP voted

    # shared[i, j] = votes both cast, prod[i, j] = same votes - different votes
    shared = (O @ O.T).toarray()
    prod = (X @ X.T).toarray()
    agree = np.full(shared.shape, np.nan)
    ok = shared >= min_shared
    agree[ok] = (shared[ok] + prod[ok]) / (2 * shared[ok])
    np.fill_diagonal(agree, np.nan)
    return agree, shared


# edges to each MEP's k most-agreeing colleagues, made symmetric
def knn_graph(agree, k=K):
    n = len(agree)

    # NaN pairs get -1 so they are never picked
    a = np.nan_to_num(agree, nan=-1.0)
    W = np.zeros((n, n))
    for i in range(n):
        order = np.argsort(-a[i], kind="stable")   # stable so ties break the same way everywhere

        # skip the MEP itself and pairs without an agreement
        best = [j for j in order[:k + 1] if j != i and a[i, j] >= 0][:k]
        W[i, best] = agree[i, best]

    # keep an edge if either MEP picked the other
    return np.maximum(W, W.T)


def build_term_graph(d, term, k=K, vote_ids=None, min_votes=MIN_VOTES):
    mv = term_records(d, term, vote_ids=vote_ids, min_votes=min_votes)
    lab = member_labels(mv)
    X, vids = vote_matrix(mv, lab.index.to_numpy())
    agree, shared = agreement(X)
    W = knn_graph(agree, k=k)
    return dict(term=term, mv=mv, labels=lab, X=X, vote_ids=vids, agree=agree,
                shared=shared, W=W)


# mean agreement by same group / same country, vs the 'different both' baseline
def pair_agreement(agree, lab):
    # every pair of MEPs once
    i, j = np.triu_indices(len(agree), 1)
    a = agree[i, j]
    ok = ~np.isnan(a)
    g, c, p = lab.group.to_numpy(), lab.country.to_numpy(), lab.party.to_numpy()
    sg, sc, sp_ = g[i] == g[j], c[i] == c[j], p[i] == p[j]
    cats = {
        "same group, same national party": sg & sp_,
        "same group, same country, different party": sg & sc & ~sp_,
        "same group, different country": sg & ~sc,
        "different group, same country": ~sg & sc,
        "different group, different country (baseline)": ~sg & ~sc,
    }
    rows = [dict(pair_type=k, mean_agreement=a[ok & m].mean(), sd=a[ok & m].std(),
                 pairs=int((ok & m).sum())) for k, m in cats.items()]
    df = pd.DataFrame(rows)

    # the last category is the baseline
    base = df.mean_agreement.iloc[-1]
    df["minus_baseline"] = df.mean_agreement - base
    return df
