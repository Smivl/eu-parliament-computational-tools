# How many SVD dimensions carry signal: parallel analysis and held-out prediction
import numpy as np
import pandas as pd


# same centring as algorithms.svd.ideal_points
def _centre(Xd):
    O = Xd != 0

    # mean of each vote over the MEPs who voted
    col_mean = Xd.sum(0) / np.maximum(O.sum(0), 1)
    return np.where(O, Xd - col_mean, 0.0), O, col_mean


# shuffle each vote's values among the MEPs who voted on it
def _shuffle_within_votes(Xd, O, rng):
    n, m = Xd.shape
    counts = O.sum(0)
    rows = np.arange(n)[:, None]
    # observed rows of each column, in random order (source) and in row order (target)
    source = np.argsort(np.where(O, rng.random((n, m)), np.inf), axis=0)
    target = np.argsort(np.where(O, rows, n), axis=0)

    # the first counts[j] rows of column j are the observed ones
    take = rows < counts[None, :]
    cols = np.broadcast_to(np.arange(m), (n, m))
    out = np.zeros_like(Xd)

    # put the shuffled values back into the observed cells
    out[target[take], cols[take]] = np.take_along_axis(Xd, source, axis=0)[take]
    return out


# real singular values vs shuffled copies; signal = beats the 95th percentile
def parallel_analysis(X, n_perm=20, max_dims=30, seed=0):
    Xd = X.toarray()
    Xc, O, _ = _centre(Xd)

    # singular values of the real data
    s_real = np.linalg.svd(Xc, compute_uv=False)
    share = s_real ** 2 / (s_real ** 2).sum()
    rng = np.random.default_rng(seed)
    perm = []
    for _ in range(n_perm):
        # same for each shuffled copy (first max_dims values)
        Xp, _, _ = _centre(_shuffle_within_votes(Xd, O, rng))
        perm.append(np.linalg.svd(Xp, compute_uv=False)[:max_dims])
    perm = np.array(perm)
    d = np.arange(1, max_dims + 1)
    df = pd.DataFrame(dict(dim=d, singular_value=s_real[:max_dims],
                           variance_share=share[:max_dims],
                           cumulative_share=np.cumsum(share)[:max_dims],
                           shuffled_mean=perm.mean(0), shuffled_p95=np.percentile(perm, 95, axis=0)))
    df["ratio_to_shuffled"] = df.singular_value / df.shuffled_mean
    beats = df.singular_value > df.shuffled_p95
    df["signal"] = beats & beats.cumprod().astype(bool)        # leading run of dimensions only

    # dimensions an 80% variance rule would keep
    df.attrs["dims_for_80pct"] = int(np.searchsorted(np.cumsum(share), 0.80) + 1)
    df.attrs["n_dims_total"] = len(s_real)
    return df


# hide 10% of the votes and predict them with a rank-k SVD, k = 0..max_k
def heldout_accuracy(X, groups, max_k=20, frac=0.10, seed=0):
    Xd = X.toarray()
    rng = np.random.default_rng(seed)
    obs_i, obs_j = np.nonzero(Xd)

    # hide a random share frac of the observed votes
    hide = rng.random(len(obs_i)) < frac
    hi, hj = obs_i[hide], obs_j[hide]
    truth = Xd[hi, hj]
    train = Xd.copy()

    # hidden votes count as missing when fitting
    train[hi, hj] = 0
    Xc, O, col_mean = _centre(train)

    # attendance, used like in the map coordinates
    att = np.maximum(O.mean(1), 1e-9)
    U, S, Vt = np.linalg.svd(Xc, full_matrices=False)

    # prediction for every k at once: column mean + cumulative rank-1 terms
    contrib = (U[hi, :max_k] * S[:max_k]) * Vt[:max_k, hj].T / att[hi, None]
    pred = col_mean[hj][:, None] + np.concatenate([np.zeros((len(hi), 1)),
                                                   np.cumsum(contrib, axis=1)], axis=1)

    # predicted vote = sign of the reconstruction
    acc = (np.sign(pred) == truth[:, None]).mean(0)

    # group-majority baseline (ties fall back to the vote's majority)
    g = pd.factorize(np.asarray(groups))[0]
    G = np.zeros((len(g), g.max() + 1))
    G[np.arange(len(g)), g] = 1
    gsum = G.T @ train                                       # groups x votes, net FOR
    gp = np.sign(gsum[g[hi], hj])
    gp = np.where(gp == 0, np.sign(col_mean[hj]), gp)
    group_acc = (gp == truth).mean()

    df = pd.DataFrame(dict(k=np.arange(max_k + 1), accuracy=acc))

    # gain over k = 0, as a share of the gain at max_k
    gain = df.accuracy - acc[0]
    df["share_of_gain_at_max_k"] = gain / gain.iloc[-1]
    df.attrs.update(group_majority_accuracy=group_acc, n_hidden=int(len(hi)))
    return df


# silhouette by group and country with k dimensions instead of 2
def separation_by_dims(X, labels, dims=(2, 5, 10, 30), n_perm=20, seed=0, exclude_ni=True):
    from sklearn.metrics import silhouette_score
    Xd = X.toarray()
    Xc, O, _ = _centre(Xd)
    _, _, Vt = np.linalg.svd(Xc, full_matrices=False)

    # coordinates on the first max(dims) dimensions, scaled like the map
    coords_all = (Xc @ Vt[:max(dims)].T) / np.maximum(O.mean(1, keepdims=True), 1e-9)
    mask = (labels.group != "NI").to_numpy() if exclude_ni else np.ones(len(labels), bool)
    rng = np.random.default_rng(seed)
    rows = []
    for k in dims:
        x = coords_all[mask, :k]
        for col in ["group", "country"]:
            y = labels[col].to_numpy()[mask]

            # chance level from shuffled labels
            null = [silhouette_score(x, rng.permutation(y)) for _ in range(n_perm)]
            rows.append(dict(dims=k, label=col, silhouette=silhouette_score(x, y),
                             chance_mean=np.mean(null), chance_p95=np.percentile(null, 95)))
    return pd.DataFrame(rows)


# one row per term from parallel_analysis and heldout_accuracy
def summary(pa, ho, n_dims_80):
    gm = ho.attrs["group_majority_accuracy"]
    acc = ho.set_index("k").accuracy
    return dict(signal_dims=int(pa.signal.sum()), dims_for_80pct_variance=n_dims_80,
                variance_dim1=pa.variance_share.iloc[0], variance_dim2=pa.variance_share.iloc[1],
                variance_dim3=pa.variance_share.iloc[2],
                over_shuffled_dim1=pa.ratio_to_shuffled.iloc[0],
                over_shuffled_dim2=pa.ratio_to_shuffled.iloc[1],
                over_shuffled_dim3=pa.ratio_to_shuffled.iloc[2],
                accuracy_k0=acc[0], accuracy_k1=acc[1], accuracy_k2=acc[2], accuracy_k3=acc[3],
                accuracy_k10=acc[10], accuracy_k20=acc[20], accuracy_group_label=gm,
                k_to_beat_group_label=int(acc[acc > gm].index.min()),
                share_of_k20_gain_at_k2=ho.share_of_gain_at_max_k.iloc[2])
