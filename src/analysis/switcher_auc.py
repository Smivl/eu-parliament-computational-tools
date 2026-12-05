# Group switchers: did they vote differently before switching? (AUC, cluster bootstrap)
import numpy as np
import pandas as pd
from config import POSITIONS, MIN_PRE_SWITCH_VOTES, N_BOOTSTRAP, ALL_TERMS

MEMBERSHIP_TERMS = {9: ("2019-07-02", "2024-07-16"), 10: ("2024-07-16", "2030-01-01")}
NOT_A_GROUP = {"NI"}


def switch_events(gm):
    gm = gm.sort_values(["member_id", "term", "start_date"]).copy()

    # origin = the MEP's previous group in the same term
    gm["origin"] = gm.groupby(["member_id", "term"]).group_code.shift()

    # a switch is a new membership in a different group (re-entering the same group is not)
    ev = gm[gm.origin.notna() & (gm.origin != gm.group_code)]
    ev = ev.rename(columns={"group_code": "destination", "start_date": "date"})
    ev = ev[["member_id", "term", "date", "origin", "destination"]].reset_index(drop=True)

    # MEPs switching on the same day between the same groups are one cluster
    ev["cluster"] = (ev.term.astype(str) + "|" + ev.date.dt.date.astype(str) + "|" +
                     ev.origin + ">" + ev.destination)
    return ev


def _term_records(d, term):
    lo, hi = MEMBERSHIP_TERMS[term]
    v = d["votes"]

    # contested votes inside the term's membership window
    v = v[(v.timestamp >= lo) & (v.timestamp < hi) & v.contested][["vote_id", "timestamp"]]
    mv = d["member_votes"]
    mv = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    r = pd.DataFrame({"vote_id": mv.vote_id.to_numpy(), "member_id": mv.member_id.to_numpy(),
                      "group": mv.group_code.astype("string").fillna("NI").to_numpy(),
                      "pos": np.where(mv.position.to_numpy() == "FOR", 1, -1)})
    r = r.merge(v, on="vote_id")
    # net FOR-minus-AGAINST per group per vote, used for group majorities
    net = r.groupby(["vote_id", "group"]).pos.sum().rename("net").reset_index()
    return r, net


# P(x > random peer), ties count half
def _auc(x, peers):
    peers = np.asarray(peers)
    return (np.mean(x > peers) + 0.5 * np.mean(x == peers)) if len(peers) else np.nan


# skipped clusters (e.g. a group dissolving) don't make their MEPs leavers
def run(d, min_votes=MIN_PRE_SWITCH_VOTES, n_boot=N_BOOTSTRAP, seed=0, skip_clusters=()):
    ev = switch_events(d["group_memberships"])
    counted = ev[~ev.cluster.isin(skip_clusters)]

    # (MEP, group) pairs that left that group, per term
    leavers_by_term = counted.groupby("term").apply(
        lambda e: set(zip(e.member_id, e.origin)), include_groups=False).to_dict()
    rows = []
    for term in sorted(ev.term.unique()):
        r, net = _term_records(d, term)
        left = leavers_by_term.get(term, set())
        for e in ev[ev.term == term].itertuples():
            if e.cluster in skip_clusters:
                continue

            # votes cast in the origin group before the switch
            w = r[(r.timestamp < e.date) & (r.group == e.origin)]
            if w.empty:
                continue
            # peers: same origin group in the window, never left it during this term
            ids = w.member_id.unique()
            peers = [m for m in ids if m != e.member_id and (m, e.origin) not in left]
            w = w[w.member_id.isin(peers + [e.member_id])]
            n = w.groupby("member_id").size()

            # MEPs with enough pre-switch votes
            ok = n[n >= min_votes].index
            if e.member_id not in ok:
                rows.append(dict(**e._asdict(), status="too few pre-switch votes",
                                 pre_votes=int(n.get(e.member_id, 0))))
                continue
            w = w[w.member_id.isin(ok)]
            row = dict(**e._asdict(), status="ok", pre_votes=int(n[e.member_id]),
                       n_peers=len(ok) - 1)
            # leaving: disagreement with own group's majority, own vote excluded
            if e.origin not in NOT_A_GROUP:
                x = w.merge(net[net.group == e.origin][["vote_id", "net"]], on="vote_id")

                # majority without the MEP's own vote
                x = x.assign(maj=np.sign(x.net - x.pos))
                x = x[x.maj != 0]
                s = (x.pos != x.maj).groupby(x.member_id).mean()
                row.update(leave_score=s[e.member_id],
                           leave_peer_mean=s.drop(e.member_id).mean(),
                           leave_auc=_auc(s[e.member_id], s.drop(e.member_id)))
            # joining: agreement with the destination group's majority
            if e.destination not in NOT_A_GROUP:
                x = w.merge(net[net.group == e.destination][["vote_id", "net"]], on="vote_id")
                x = x.assign(maj=np.sign(x.net))
                x = x[x.maj != 0]
                s = (x.pos == x.maj).groupby(x.member_id).mean()
                if e.member_id in s.index:
                    row.update(join_score=s[e.member_id],
                               join_peer_mean=s.drop(e.member_id).mean(),
                               join_auc=_auc(s[e.member_id], s.drop(e.member_id)))
            rows.append(row)
    per_event = pd.DataFrame(rows)
    summary = pd.DataFrame([_summarise(per_event, col, n_boot, seed)
                            for col in ["leave_auc", "join_auc"]])
    return ev, per_event, summary


# mean AUC with a bootstrap CI over clusters of MEPs who switched together
def _summarise(df, col, n_boot, seed):
    x = df.dropna(subset=[col])

    # the bootstrap resamples whole clusters, not single events
    clusters = x.groupby("cluster")[col].apply(list)
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(clusters), len(clusters))
        boots.append(np.mean(np.concatenate([clusters.iloc[i] for i in pick])))
    return dict(test=col.replace("_auc", ""), events=len(x), clusters=len(clusters),
                AUC=x[col].mean(), CI_low=np.percentile(boots, 2.5),
                CI_high=np.percentile(boots, 97.5),
                share_events_above_half=(x[col] > 0.5).mean(),
                by_term=x.groupby("term")[col].mean().round(3).to_dict())


REFORM_DAYS = 30     # a dissolved group coming back within this many days is the same group


# clusters whose group had no members left the next day, plus those re-forming it
def dissolutions(gm):
    ev = switch_events(gm)
    out = []
    for cl, e in ev.groupby("cluster"):
        o, day = e.origin.iloc[0], e.date.iloc[0] + pd.Timedelta(days=1)
        if o in NOT_A_GROUP:
            continue

        # members of the origin group on the day after the switch
        left = gm[(gm.group_code == o) & (gm.start_date <= day) &
                  (gm.end_date.isna() | (gm.end_date >= day))].member_id.nunique()
        if left == 0:
            out.append(dict(cluster=cl, origin=o, date=e.date.iloc[0].date(), events=len(e),
                            kind="dissolved"))

            # switches back into the same group within REFORM_DAYS
            back = ev[(ev.destination == o) & (ev.term == e.term.iloc[0]) &
                      (ev.date > e.date.iloc[0]) &
                      (ev.date <= e.date.iloc[0] + pd.Timedelta(days=REFORM_DAYS))]
            for cl2, e2 in back.groupby("cluster"):
                out.append(dict(cluster=cl2, origin=e2.origin.iloc[0],
                                date=e2.date.iloc[0].date(), events=len(e2), kind="re-formed"))
    return pd.DataFrame(out)


def by_term(per_event, terms=ALL_TERMS, seed=0):
    rows = []
    for col in ["leave_auc", "join_auc"]:
        for t in terms:
            x = per_event[per_event.term == t]

            # only bootstrap with at least 3 events
            if x[col].notna().sum() >= 3:
                rows.append(dict(term=t, **_summarise(x, col, N_BOOTSTRAP, seed)))
            else:
                rows.append(dict(term=t, test=col.replace("_auc", ""),
                                 events=int(x[col].notna().sum())))
    return pd.DataFrame(rows).drop(columns="by_term", errors="ignore")
