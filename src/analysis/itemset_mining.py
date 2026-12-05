# Vote baskets for the frequent itemsets (rebel baskets and FOR baskets)
import numpy as np
import pandas as pd
from config import POSITIONS, MIN_PARTY_VOTERS, ALL_TERMS
from algorithms import frequent_itemsets as fi


# items are the parties (or groups) whose majority voted FOR
def build_baskets(d, term, level="party", passed_only=False,
                  min_voters=MIN_PARTY_VOTERS, vote_ids=None):
    v = d["votes"]
    v = v[(v.term == term) & v.contested]
    if passed_only:
        v = v[v.passed]
    if vote_ids is not None:
        v = v[v.vote_id.isin(vote_ids)]
    mv = d["member_votes"]
    mv = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    col = "party" if level == "party" else "group_code"
    x = pd.DataFrame({"vote_id": mv.vote_id.to_numpy(),
                      "item": mv[col].astype("string").to_numpy(),
                      "for_": (mv.position == "FOR").to_numpy()})
    if level == "group":
        x = x[x.item != "NI"]
    else:
        x = x[~x.item.str.endswith(":none")]          # MEPs without a national party

    # in the basket if enough members voted and more than half voted FOR
    agg = x.groupby(["vote_id", "item"]).for_.agg(["sum", "size"]).reset_index()
    agg = agg[(agg["size"] >= min_voters) & (agg["sum"] > agg["size"] / 2)]
    by_vote = agg.groupby("vote_id").item.apply(frozenset)

    # votes with an empty basket are left out
    ids = v.vote_id[v.vote_id.isin(by_vote.index)].to_numpy()
    return [by_vote[i] for i in ids], ids


def basket_stats(baskets):
    sizes = np.array([len(b) for b in baskets])
    items = set().union(*baskets)
    return dict(baskets=len(baskets), distinct_items=len(items),
                mean_basket_size=sizes.mean(),
                # n choose 2 and n choose 3 summed over the baskets
                pairs_if_counted_naively=int(sum(s * (s - 1) // 2 for s in sizes)),
                triples_if_counted_naively=int(sum(s * (s - 1) * (s - 2) // 6 for s in sizes)))


def _records(d, term):
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    return v, pd.DataFrame({"vote_id": x.vote_id.to_numpy(),
                            "group": x.group_code.astype(str).to_numpy(),
                            "party": x.party.astype(str).to_numpy(),
                            "pos": np.where(x.position.to_numpy() == "FOR", 1, -1)})


# parties whose majority voted against the rest of their own group
def rebel_baskets(d, term, min_voters=MIN_PARTY_VOTERS):
    v, x = _records(d, term)
    x = x[(x.group != "NI") & ~x.party.str.endswith(":none")]

    # net vote of each group and of each party inside it
    gnet = x.groupby(["vote_id", "group"]).pos.sum().rename("gnet")
    p = x.groupby(["vote_id", "group", "party"]).pos.agg(["sum", "size"]).reset_index()
    p = p.join(gnet, on=["vote_id", "group"])

    # group majority without the party's own MEPs
    p["rest_of_group"] = np.sign(p.gnet - p["sum"])
    p = p[(p["size"] >= min_voters) & (p.rest_of_group != 0)]

    # rebel = party majority against the rest of its group
    rebels = p[np.sign(p["sum"]) == -p.rest_of_group]
    by_vote = rebels.groupby("vote_id").party.apply(frozenset)
    ids = v.vote_id.to_numpy()

    # each party's most common group
    party_group = p.groupby("party").group.agg(lambda s: s.mode().iloc[0])
    return [by_vote.get(i, frozenset()) for i in ids], ids, party_group


# support and lift (lift > 1 = together more often than chance)
def to_table(frequent, n_baskets, min_size=2):
    single = {next(iter(s)): c for s, c in frequent.items() if len(s) == 1}
    rows = []
    for s, c in frequent.items():
        if len(s) < min_size:
            continue

        # support if the items were independent
        expected = np.prod([single[i] / n_baskets for i in s])
        rows.append(dict(itemset=" + ".join(sorted(s)), size=len(s), count=c,
                         support=c / n_baskets, lift=(c / n_baskets) / expected))
    cols = ["itemset", "size", "count", "support", "lift"]
    return pd.DataFrame(rows, columns=cols).sort_values("support", ascending=False)


# frequent rebel pairs, labelled same/different group and country
def rebel_alliances(frequent, n_baskets, party_group):
    t = to_table(frequent, n_baskets, min_size=2)
    t = t[t["size"] == 2].copy()

    # split 'A + B' back into the two parties
    parts = t.itemset.str.split(" + ", regex=False)
    a, b = parts.str[0], parts.str[1]
    t["groups"] = [f"{party_group.get(x, '?')}+{party_group.get(y, '?')}" for x, y in zip(a, b)]
    t["same_group"] = [party_group.get(x) == party_group.get(y) for x, y in zip(a, b)]
    t["same_country"] = a.str.split(":").str[0].to_numpy() == b.str.split(":").str[0].to_numpy()
    return t.sort_values("lift", ascending=False).reset_index(drop=True)


# pairs that rebelled together at least min_count times, by pair type
def rebel_pair_summary(baskets, party_group, min_count=30):
    frequent, _ = fi.apriori(baskets, min_count, max_size=2)
    t = rebel_alliances(frequent, len(baskets), party_group)
    t["pair_type"] = np.select(
        [t.same_group, t.same_country],
        ["same group", "different group, same country"],
        "different group, different country")

    # one row per pair type
    summary = (t.groupby("pair_type")
               .agg(pairs=("lift", "size"), co_rebellions=("count", "sum"),
                    median_lift=("lift", "median"), share_lift_above_2=("lift", lambda x: (x > 2).mean()))
               .reset_index())
    summary["share_of_co_rebellions"] = summary.co_rebellions / summary.co_rebellions.sum()
    return summary, t


# FOR baskets and rebel baskets for every term
def baskets_all_terms(d, terms=ALL_TERMS):
    B, party_group, stats = {}, {}, []
    for t in terms:
        B[f"FOR, term {t}"] = build_baskets(d, t, level="party", passed_only=True)[0]
        B[f"rebels, term {t}"], _, party_group[t] = rebel_baskets(d, t)
    for k, v in B.items():
        stats.append(dict(basket_set=k, **basket_stats(v)))
    return B, party_group, pd.DataFrame(stats)


def rebels_by_term(B, party_group, terms=ALL_TERMS):
    out = []
    for t in terms:
        summ, _ = rebel_pair_summary(B[f"rebels, term {t}"], party_group[t])
        out.append(summ.assign(term=t))
    return pd.concat(out, ignore_index=True)
