# Tests for signed Louvain; networkx is the reference when there are no negative edges
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import networkx as nx
from sklearn.metrics import adjusted_rand_score as ari, normalized_mutual_info_score as nmi
from algorithms.signed_louvain import louvain_signed, signed_modularity, modularity


def nx_labels(W, seed=0):
    G = nx.from_numpy_array(W)
    lab = np.empty(len(W), dtype=int)
    for c, members in enumerate(nx.community.louvain_communities(G, weight="weight", seed=seed)):
        lab[list(members)] = c
    return lab


def nx_modularity(W, labels):
    G = nx.from_numpy_array(W)
    return nx.community.modularity(G, [set(np.flatnonzero(labels == c)) for c in np.unique(labels)],
                                   weight="weight")


def planted(n_groups=4, size=25, p_in=0.4, p_out=0.02, seed=1):
    G = nx.planted_partition_graph(n_groups, size, p_in, p_out, seed=seed)
    return nx.to_numpy_array(G), np.repeat(np.arange(n_groups), size)


# positive edges mostly inside groups, negative mostly between, plus some noise
def signed_planted(n_groups=4, size=25, p_pos_in=0.3, p_neg_out=0.1, noise=0.02, seed=1):
    rng = np.random.default_rng(seed)
    n = n_groups * size
    truth = np.repeat(np.arange(n_groups), size)
    same = truth[:, None] == truth[None, :]
    r = rng.random((n, n))
    W = np.where(same & (r < p_pos_in), 1.0, 0.0)
    W -= np.where(~same & (r < p_neg_out), 1.0, 0.0)
    flip = rng.random((n, n)) < noise
    W = np.where(flip & (W == 0), np.where(same, -1.0, 1.0), W)
    W = np.triu(W, 1)
    return W + W.T, truth


def test_modularity_matches_networkx():
    G = nx.karate_club_graph()
    W = nx.to_numpy_array(G, weight="weight")
    labels = np.array([0 if G.nodes[i]["club"] == "Mr. Hi" else 1 for i in G])
    assert abs(modularity(W, labels) - nx_modularity(W, labels)) < 1e-9


def test_without_negative_edges_matches_networkx_louvain():
    for seed in range(3):
        W, truth = planted(seed=seed + 20)
        ours, ref = louvain_signed(W, seed=seed), nx_labels(W, seed=seed)
        assert abs(signed_modularity(W, ours) - nx_modularity(W, ours)) < 1e-9
        assert signed_modularity(W, ours) >= nx_modularity(W, ref) - 0.01
        assert nmi(ours, ref) > 0.9


def test_signed_modularity_matches_definition():
    W, truth = signed_planted(seed=5)
    Wp, Wn = np.clip(W, 0, None), np.clip(-W, 0, None)
    kp, kn = Wp.sum(1), Wn.sum(1)
    expected = (W - (np.outer(kp, kp) / kp.sum() - np.outer(kn, kn) / kn.sum()))
    expected = (expected * (truth[:, None] == truth[None, :])).sum() / (kp.sum() + kn.sum())
    assert abs(signed_modularity(W, truth) - expected) < 1e-9


def test_finds_planted_signed_communities():
    for seed in range(3):
        W, truth = signed_planted(seed=seed)
        assert ari(truth, louvain_signed(W, seed=seed)) > 0.95


# weak positive structure, so only the negative edges show the groups
def test_negative_edges_carry_information():
    signed, positive_only = [], []
    for seed in range(5):
        W, truth = signed_planted(p_pos_in=0.06, p_neg_out=0.25, noise=0.0, seed=seed)
        signed.append(ari(truth, louvain_signed(W, seed=seed)))
        positive_only.append(ari(truth, nx_labels(np.clip(W, 0, None), seed=seed)))
    assert np.mean(signed) > np.mean(positive_only) + 0.2, (np.mean(signed), np.mean(positive_only))


if __name__ == "__main__":
    tests = [(n, f) for n, f in globals().items() if n.startswith("test_")]
    failed = 0
    for name, f in tests:
        try:
            f()
            print(f"PASS  {name}")
        except AssertionError as e:
            failed += 1
            print(f"FAIL  {name}: {e}")
    print(f"\n{len(tests) - failed}/{len(tests)} passed")
    sys.exit(1 if failed else 0)
