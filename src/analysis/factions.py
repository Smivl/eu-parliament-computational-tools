import warnings
import numpy as np
import pandas as pd
import scipy.sparse as sp
from config import POSITIONS, MIN_PRE_SWITCH_VOTES, N_BOOTSTRAP, SEEDS, K
from algorithms import frequent_itemsets as fi
from analysis import residual_graph as rg
from analysis.communities import best_of_seeds
from analysis import switcher_auc as sw

MIN_FACTION = 3          # a faction needs this many voters on a vote to count
MIN_RULE_COUNT = 20      # a rule needs this many votes behind it


# FOR/AGAINST on contested votes of one term, with the group on the vote day
def term_records(d, term):
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]

    # pos = +1 FOR, -1 AGAINST
    return pd.DataFrame({"vote_id": x.vote_id.to_numpy(), "member_id": x.member_id.to_numpy(),
                         "group": x.group_code.astype(str).to_numpy(),
                         "country": x.country_code.astype(str).to_numpy(),
                         "pos": np.where(x.position.to_numpy() == "FOR", 1, -1)})


# names like 'EPP:POL(12)': group, main country, number of MEPs
def faction_labels(rec, comm_of):
    x = rec[["member_id", "group", "country"]].drop_duplicates(["member_id", "group"])
    x = x.assign(comm=x.member_id.map(comm_of)).dropna(subset=["comm"])
    names = {}
    for (c, g), y in x.groupby(["comm", "group"]):
        top = y.country.value_counts()

        # one country if it has at least 60% of the faction, otherwise the top two
        ctry = top.index[0] if top.iloc[0] / len(y) >= 0.6 else "/".join(top.index[:2])
        names[(int(c), g)] = f"{g}:{ctry}({len(y)})"
    return names


# a faction breaks away if it's a minority of its group and votes against the rest
def breakaways(rec, comm_of, min_faction=MIN_FACTION):
    r = rec[rec.group != "NI"].copy()
    r["comm"] = r.member_id.map(comm_of)

    # net vote (FOR - AGAINST) and size of each group and of each faction on every vote
    gnet = r.groupby(["vote_id", "group"]).pos.agg(gnet="sum", gn="size")
    f = r.dropna(subset=["comm"]).groupby(["vote_id", "group", "comm"]).pos.agg(fnet="sum", fn="size")
    f = f.join(gnet).reset_index()

    # majority of the rest of the group, without the faction
    f["rest"] = np.sign(f.gnet - f.fnet)

    # big enough, at most half of the group's voters, and the rest of the group not tied
    f = f[(f.fn >= min_faction) & (f.fn <= 0.5 * f.gn) & (f.rest != 0)]
    # dissenters = faction members voting against the rest of the group
    f["dissent"] = np.where(f.rest > 0, (f.fn - f.fnet) / 2, (f.fn + f.fnet) / 2)

    # breaks away = more than half of the faction voted against the rest
    out = f[f.dissent > f.fn / 2].copy()
    out["comm"] = out.comm.astype(int)
    return out[["vote_id", "group", "comm", "fn", "dissent", "rest"]]


# A-priori on {factions that broke away + policy areas}, rules with confidence and lift
def rules(br, names, topics, vote_ids, min_count=MIN_RULE_COUNT):
    tp = topics[topics.vote_id.isin(vote_ids)].dropna(subset=["label"])

    # one basket per vote: factions (F|...) and policy areas (T|...)
    items = {v: set() for v in vote_ids}
    for row in br.itertuples():
        items[row.vote_id].add("F|" + names[(row.comm, row.group)])
    for row in tp.itertuples():
        items[row.vote_id].add("T|" + row.label)
    baskets = [frozenset(items[v]) for v in vote_ids]

    # frequent itemsets of up to 3 items
    freq, _ = fi.apriori(baskets, min_count, max_size=3)
    n = len(baskets)
    out = []
    for s, c in freq.items():
        fs = sorted(x for x in s if x.startswith("F|"))
        ts = [x for x in s if x.startswith("T|")]

        # keep itemsets with exactly one policy area and at least one faction
        if len(ts) != 1 or not fs:
            continue
        lhs = frozenset(fs)
        if lhs not in freq:
            continue

        # confidence = P(area | factions), lift = confidence / P(area)
        conf = c / freq[lhs]
        p_topic = freq[frozenset(ts)] / n
        groups = [x[2:].split(":")[0] for x in fs]
        countries = [x[2:].split(":")[1].split("(")[0] for x in fs]
        out.append(dict(factions=" + ".join(x[2:] for x in fs), n_factions=len(fs),
                        cross_group_same_country=len(fs) == 2 and groups[0] != groups[1]
                        and bool(set(countries[0].split("/")) & set(countries[1].split("/"))),
                        policy_area=ts[0][2:], votes=c, faction_breakaways=freq[lhs],
                        confidence=conf, topic_share_all_votes=p_topic, lift=conf / p_topic))
    return pd.DataFrame(out), baskets


# would the result flip if the dissenters had voted with their group?
def decisive(rec, br):
    # FOR and AGAINST totals of every vote
    tot = rec.groupby("vote_id").pos.agg(F=lambda s: (s > 0).sum(), A=lambda s: (s < 0).sum())
    b = br.join(tot, on="vote_id")
    passed = b.F > b.A
    # dissenters voted against `rest`; moving them to `rest` shifts F-A by 2*dissent*rest
    F2 = b.F + np.where(b.rest > 0, b.dissent, -b.dissent)
    A2 = b.A - np.where(b.rest > 0, b.dissent, -b.dissent)

    # decisive if the result changes
    b["decisive"] = (F2 > A2) != passed
    return b


# placebo: the same defection put on a random contested vote
def decisive_placebo(rec, br, n_draws=20, seed=0):
    tot = rec.groupby("vote_id").pos.agg(F=lambda s: (s > 0).sum(), A=lambda s: (s < 0).sum())

    # majority of every group on every vote
    gline = np.sign(rec[rec.group != "NI"].groupby(["vote_id", "group"]).pos.sum())
    votes = tot.index.to_numpy()
    rng = np.random.default_rng(seed)
    flips = []
    for _ in range(n_draws):
        # one random vote for every real breakaway
        v = rng.choice(votes, len(br))
        line = gline.reindex(list(zip(v, br.group))).to_numpy()
        F, A = tot.F.reindex(v).to_numpy(), tot.A.reindex(v).to_numpy()
        d = br.dissent.to_numpy()
        ok = ~np.isnan(line) & (line != 0)
        F2, A2 = F - line * d, A + line * d          # d members leave the group line
        flips.append(((F2 > A2) != (F > A))[ok].mean())
    return float(np.mean(flips))


# drops every switcher's votes after their first switch
def _masked_matrix(r, events, min_votes):
    first = events.groupby("member_id").date.min()

    # keep all votes of non-switchers and switchers' votes before their first switch
    cut = r.member_id.map(first)
    keep = cut.isna() | (r.timestamp < cut)
    r = r[keep]
    n = r.groupby("member_id").size()

    # MEPs need min_votes votes left
    r = r[r.member_id.isin(n[n >= min_votes].index)]
    members = np.sort(r.member_id.unique())
    votes = np.sort(r.vote_id.unique())
    mi = pd.Series(np.arange(len(members)), index=members)
    vi = pd.Series(np.arange(len(votes)), index=votes)
    X = sp.csr_matrix((r.pos.astype(float).to_numpy(),
                       (mi[r.member_id].to_numpy(), vi[r.vote_id].to_numpy())),
                      shape=(len(members), len(votes)))
    return X, members, r


# four pre-switch scores per leaver, each as an AUC against peers who stayed
def switcher_scores(d, events, skip_clusters=(), k_dims=2, min_votes=MIN_PRE_SWITCH_VOTES,
                    seeds=SEEDS, n_boot=N_BOOTSTRAP, seed=0):
    counted = events[~events.cluster.isin(skip_clusters)]

    # (MEP, group) pairs that left: they can't be peers for that group
    left = set(zip(counted.member_id, counted.origin))
    rows = []
    for term in sorted(events.term.unique()):
        r, net = sw._term_records(d, term)
        ev_t = events[events.term == term]

        # SVD and residual communities on the votes before any switch
        X, members, rm = _masked_matrix(r, ev_t, min_votes)
        idx = pd.Series(np.arange(len(members)), index=members)
        Xd = X.toarray()
        Xc, O, _ = rg._centre(Xd)
        _, _, Vt = np.linalg.svd(Xc, full_matrices=False)
        theta = (Xc @ Vt[0]) / np.maximum(O.mean(1), 1e-9)                 # dimension 1
        R, _ = rg.residuals(X, k=k_dims)
        sim = rg.residual_similarity(R, O)
        comm, _, _ = best_of_seeds(np.clip(rg.signed_knn(sim, k=K), 0, None), seeds=seeds)
        comm_of = pd.Series(comm, index=members)

        # breakaways on the same masked votes (country isn't needed here)
        br = breakaways(rm.assign(country=""), comm_of)[["vote_id", "group", "comm"]].assign(hit=True)
        for e in ev_t.itertuples():
            if e.cluster in skip_clusters or e.origin in sw.NOT_A_GROUP or e.member_id not in idx:
                continue

            # votes cast in the origin group before the switch
            w = r[(r.timestamp < e.date) & (r.group == e.origin)]
            ids = [m for m in w.member_id.unique()
                   if m in idx and (m == e.member_id or (m, e.origin) not in left)]
            w = w[w.member_id.isin(ids)]
            n = w.groupby("member_id").size()
            ok = [m for m in n[n >= min_votes].index]

            # need the leaver and at least two peers with enough votes
            if e.member_id not in ok or len(ok) < 3:
                continue
            w = w[w.member_id.isin(ok)]
            peers = [m for m in ok if m != e.member_id]
            # 1. voting against the group (RQ3's leave score)
            x = w.merge(net[net.group == e.origin][["vote_id", "net"]], on="vote_id")

            # group majority without the MEP's own vote
            x = x.assign(maj=np.sign(x.net - x.pos))
            x = x[x.maj != 0]
            s1 = (x.pos != x.maj).groupby(x.member_id).mean()
            # 2. ideology: distance from the group's median on dimension 1
            th = pd.Series(theta[idx[ok].to_numpy()], index=ok)
            s2 = (th - th[peers].median()).abs()
            # 3. 1 - mean residual similarity to the rest of the group
            ii = idx[ok].to_numpy()
            S = sim[np.ix_(ii, ii)]
            with np.errstate(all="ignore"), warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                s3 = pd.Series(1 - np.nanmean(S, axis=1), index=ok)
            # 4. share of pre-switch votes where their faction broke away
            h = w.assign(comm=w.member_id.map(comm_of).astype(int)).merge(
                br, on=["vote_id", "group", "comm"], how="left")
            s4 = h.hit.fillna(False).astype(float).groupby(h.member_id).mean()
            row = dict(term=term, member_id=e.member_id, cluster=e.cluster, origin=e.origin,
                       destination=e.destination, n_peers=len(peers))

            # AUC = where the leaver ranks among the peers on each score
            for name, s in [("against_group", s1), ("ideology_distance", s2),
                            ("residual_distance", s3), ("faction_breakaway", s4)]:
                if e.member_id in s.index and s.drop(e.member_id).notna().any():
                    row[f"{name}_auc"] = sw._auc(s[e.member_id], s.drop(e.member_id).dropna())
            rows.append(row)
    per_event = pd.DataFrame(rows)
    summary = pd.DataFrame([sw._summarise(per_event, f"{c}_auc", n_boot, seed)
                            for c in ["against_group", "ideology_distance", "residual_distance",
                                      "faction_breakaway"]])
    return per_event, summary
