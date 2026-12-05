# Signed Louvain (Gomez, Jensen & Arenas 2009), built on Jazmin's Louvain in archive/
import numpy as np
from collections import defaultdict


# Q = sum over communities of in_c / 2m - gamma * (tot_c / 2m)^2
def modularity(A, labels, gamma=1.0):
    labels = np.asarray(labels)
    degrees = A.sum(axis=1)
    two_m = degrees.sum()
    if two_m == 0:
        return 0.0
    Q = 0.0
    for community in np.unique(labels):
        nodes = np.where(labels == community)[0]

        # weight inside the community (every edge counted twice)
        internal = A[np.ix_(nodes, nodes)].sum()
        total_degree = degrees[nodes].sum()
        Q += internal / two_m
        Q -= gamma * (total_degree / two_m) ** 2
    return Q


# Q = (Q+ * 2m+ - Q- * 2m-) / (2m+ + 2m-)
def signed_modularity(W, labels, gamma=1.0):
    W = np.asarray(W, dtype=float)

    # split W into a positive and a negative part, both >= 0
    Wp, Wn = np.clip(W, 0, None), np.clip(-W, 0, None)
    mp, mn = Wp.sum(), Wn.sum()                       # these are 2m+ and 2m-
    if mp + mn == 0:
        return 0.0
    Qp = modularity(Wp, labels, gamma) if mp > 0 else 0.0
    Qn = modularity(Wn, labels, gamma) if mn > 0 else 0.0
    return (Qp * mp - Qn * mn) / (mp + mn)


# phase 1 (local moving); Ap and An are the positive and negative parts
def local_moving_signed(Ap, An, rng, gamma=1.0, max_passes=30, tol=1e-10):
    n = Ap.shape[0]
    labels = np.arange(n, dtype=int)
    dp, dn = Ap.sum(axis=1), An.sum(axis=1)
    two_mp, two_mn = dp.sum(), dn.sum()
    if two_mp + two_mn == 0:
        return labels

    # every node starts alone; tot_p / tot_n = summed degrees of each community
    tot_p = {i: float(dp[i]) for i in range(n)}
    tot_n = {i: float(dn[i]) for i in range(n)}
    counts = {i: 1 for i in range(n)}
    next_label = n

    for _ in range(max_passes):
        moves = 0
        for node in rng.permutation(n):
            kp, kn = dp[node], dn[node]
            if kp == 0 and kn == 0:
                continue

            # take the node out of its community before comparing communities
            old = int(labels[node])
            tot_p[old] -= kp
            tot_n[old] -= kn
            counts[old] -= 1

            # signed edge weight from the node to each neighbouring community
            links = defaultdict(float)
            for neighbor in np.flatnonzero(Ap[node] + An[node]):
                if neighbor != node:
                    links[int(labels[neighbor])] += float(Ap[node, neighbor] - An[node, neighbor])

            # gain of moving node into c: k_i,in(c) - gamma * (k+_i tot+_c / 2m+ - k-_i tot-_c / 2m-)
            def score(c):
                s = links[c] - gamma * kp * tot_p[c] / two_mp if two_mp > 0 else links[c]
                if two_mn > 0:
                    s += gamma * kn * tot_n[c] / two_mn
                return s

            # pick the neighbouring community with the highest gain
            best, best_score = old, score(old)
            for c in links:
                s = score(c)
                if s > best_score + tol:
                    best, best_score = c, s

            # if every community is worse than being alone, the node starts a new one
            if counts[old] > 0 and best_score < -tol:
                best = next_label
                next_label += 1
                tot_p[best] = tot_n[best] = 0.0
                counts[best] = 0

            labels[node] = best
            tot_p[best] += kp
            tot_n[best] += kn
            counts[best] += 1
            if best != old:
                moves += 1

        # stop when a full pass moves no node
        if moves == 0:
            break
    return labels


# W is symmetric and may have negative weights; returns a community per node
def louvain_signed(W, seed=42, gamma=1.0, max_levels=20, verbose=False):
    W = np.asarray(W, dtype=float).copy()
    assert W.ndim == 2 and W.shape[0] == W.shape[1]
    assert np.allclose(W, W.T)

    # no self-loops
    np.fill_diagonal(W, 0)
    Ap, An = np.clip(W, 0, None), np.clip(-W, 0, None)

    original_W = W.copy()
    original_labels = np.arange(len(W))
    rng = np.random.default_rng(seed)

    for level in range(max_levels):
        labels = local_moving_signed(Ap, An, rng, gamma=gamma)
        _, labels = np.unique(labels, return_inverse=True)

        # map the community of each super-node back to the original nodes
        original_labels = labels[original_labels]
        n_communities = labels.max() + 1
        if verbose:
            Q = signed_modularity(original_W, original_labels, gamma)
            print(f"Level {level + 1}: {n_communities} communities, signed modularity = {Q:.4f}")

        # nothing was merged at this level, so we are done
        if n_communities == len(Ap):
            break

        # H[i, c] = 1 if node i is in community c, so H.T @ A @ H sums weights per pair of communities
        H = np.eye(n_communities)[labels]
        Ap, An = H.T @ Ap @ H, H.T @ An @ H              # aggregate separately so they don't cancel
    return original_labels
