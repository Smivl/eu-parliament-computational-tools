import numpy as np
import pandas as pd
import networkx as nx
from sklearn.metrics import (normalized_mutual_info_score as nmi,
                             adjusted_mutual_info_score as ami,
                             adjusted_rand_score as ari)
from config import SEEDS, GAMMA, N_PERMUTATIONS
from analysis.agreement_graph import knn_graph

LABELS = ["group", "country", "party"]


def _labels(G, comms):
    lab = np.empty(G.number_of_nodes(), dtype=int)

    # number communities by their smallest node, so the order networkx returns them in doesn't matter
    for c, members in enumerate(sorted(comms, key=min)):
        lab[list(members)] = c
    return lab


def modularity(W, labels, gamma=1.0):
    # works with a graph or a weight matrix
    G = W if isinstance(W, nx.Graph) else nx.from_numpy_array(W)
    labels = np.asarray(labels)
    return nx.community.modularity(G, [set(np.flatnonzero(labels == c)) for c in np.unique(labels)],
                                   weight="weight", resolution=gamma)


# Louvain with every seed, keeps the partition with the highest modularity
def best_of_seeds(W, seeds=SEEDS, gamma=GAMMA):
    G = nx.from_numpy_array(W)
    runs = [_labels(G, nx.community.louvain_communities(G, weight="weight", resolution=gamma, seed=s))
            for s in seeds]

    # keep the run with the highest modularity
    Q = [modularity(G, r, gamma) for r in runs]
    return runs[int(np.argmax(Q))], runs, Q


# NMI/AMI/ARI, plus NMI and ARI with the prediction shuffled (chance level)
def compare(truth, pred, n_perm=N_PERMUTATIONS, seed=0):
    truth, pred = np.asarray(truth), np.asarray(pred)
    rng = np.random.default_rng(seed)
    null_nmi, null_ari = [], []

    # chance level: same community sizes, labels shuffled
    for _ in range(n_perm):
        p = rng.permutation(pred)
        null_nmi.append(nmi(truth, p))
        null_ari.append(ari(truth, p))
    return dict(NMI=nmi(truth, pred), AMI=ami(truth, pred), ARI=ari(truth, pred),
                NMI_chance=np.mean(null_nmi), NMI_chance_p95=np.percentile(null_nmi, 95),
                ARI_chance=np.mean(null_ari))


# one row per label, with chance baselines and the AMI spread over seeds
def main_table(g, comm, runs=None, n_perm=N_PERMUTATIONS):
    W, lab = g["W"], g["labels"]
    G = nx.from_numpy_array(W)
    rows = []
    for col in LABELS:
        r = compare(lab[col], comm, n_perm=n_perm)
        r.update(label=col, n_labels=lab[col].nunique(),
                 Q_of_label_partition=modularity(G, pd.factorize(lab[col])[0]))
        if runs is not None:
            # AMI of every seed's partition
            vals = [ami(lab[col], x) for x in runs]
            r.update(AMI_min_over_seeds=min(vals), AMI_max_over_seeds=max(vals))
        rows.append(r)
    out = pd.DataFrame(rows)
    out["Q_louvain"] = modularity(G, comm)
    out["n_communities"] = int(comm.max() + 1)
    return out


# inside each group: are same-party pairs more often in the same community?
def splits_follow_nationality(lab, comm, min_group=20, exclude=("NI",)):
    df = lab.assign(c=comm)

    # together same party, same-party pairs, together different party, different-party pairs
    tot = np.zeros(4)
    for grp, d in df.groupby("group"):
        if grp in exclude or len(d) < min_group:
            continue

        # all pairs of MEPs inside the group
        i, j = np.triu_indices(len(d), 1)
        same_c = d.c.to_numpy()[i] == d.c.to_numpy()[j]
        same_p = d.party.to_numpy()[i] == d.party.to_numpy()[j]
        tot += [same_c[same_p].sum(), same_p.sum(), same_c[~same_p].sum(), (~same_p).sum()]
    return dict(together_same_party=tot[0] / tot[1], together_different_party=tot[2] / tot[3])


def resolution_sweep(g, gammas, seeds=SEEDS[:5]):
    lab, rows = g["labels"], []
    for gamma in gammas:
        comm, _, _ = best_of_seeds(g["W"], seeds=seeds, gamma=gamma)
        rows.append(dict(gamma=gamma, n_communities=int(comm.max() + 1),
                         **{f"AMI_{c}": ami(lab[c], comm) for c in LABELS}))
    return pd.DataFrame(rows)


# same analysis with other k and with NI removed before building the graph
def robustness(g, ks=(10, 15, 25), seeds=SEEDS[:5]):
    rows = []
    lab = g["labels"].reset_index(drop=True)
    for name, mask in [("all MEPs", np.ones(len(lab), bool)),
                       ("NI removed before clustering", (lab.group != "NI").to_numpy())]:
        # rebuild the kNN graph from the agreement of the kept MEPs
        agree, l = g["agree"][mask][:, mask], lab[mask].reset_index(drop=True)
        for k in ks:
            comm, _, _ = best_of_seeds(knn_graph(agree, k=k), seeds=seeds)
            rows.append(dict(k=k, subset=name, n_meps=int(mask.sum()),
                             n_communities=int(comm.max() + 1),
                             **{f"AMI_{c}": ami(l[c], comm) for c in LABELS}))
    return pd.DataFrame(rows)
