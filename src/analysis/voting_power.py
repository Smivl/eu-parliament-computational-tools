# Voting power: the EPP as pivot, and how many votes each group could flip
import numpy as np
import pandas as pd
from config import POSITIONS


LEFT_BLOC = ["SD", "GREEN_EFA", "GUE_NGL"]


# every group to the EPP's right in any term (FAR = ID or PfE)
RIGHT_BLOC = ["ECR", "FAR", "ESN", "UEN", "IND_DEM", "ITS", "EFD", "EFDD", "ENF"]


def _group_majorities(d):
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term > 0) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]

    # ID and PfE are merged into FAR
    x = pd.DataFrame({"vote_id": x.vote_id.to_numpy(),
                      "group": x.group_code.astype(str).replace({"ID": "FAR", "PFE": "FAR"}).to_numpy(),
                      "pos": np.where(x.position.to_numpy() == "FOR", 1, -1)})

    # net vote and FOR / AGAINST counts per vote and group
    net = x.groupby(["vote_id", "group"]).pos.sum().unstack(fill_value=0)
    n_for = x[x.pos == 1].groupby(["vote_id", "group"]).size().unstack(fill_value=0)
    n_against = x[x.pos == -1].groupby(["vote_id", "group"]).size().unstack(fill_value=0)
    meta = v.set_index("vote_id")[["term", "timestamp", "passed", "is_main", "procedure_type"]]
    maj = np.sign(net)

    # bloc majority = sign of the bloc's summed net vote
    maj["LEFT"] = np.sign(net[[g for g in LEFT_BLOC if g in net]].sum(axis=1))
    maj["RIGHT"] = np.sign(net[[g for g in RIGHT_BLOC if g in net]].sum(axis=1))
    return maj.join(meta), n_for, n_against, meta


# votes where the left and right blocs disagree: which side the EPP takes and who wins
def epp_pivot(d):
    maj, _, _, _ = _group_majorities(d)

    # both blocs have a majority, they disagree and the EPP isn't tied
    s = maj[(maj.LEFT != 0) & (maj.RIGHT != 0) & (maj.LEFT != maj.RIGHT) & (maj.EPP != 0)].copy()
    s["epp_with_right"] = s.EPP == s.RIGHT

    # the right won if the result is on its side
    s["right_won"] = np.where(s.RIGHT == 1, s.passed, ~s.passed)

    # half-year label, e.g. 2021-H1
    s["half"] = s.timestamp.dt.year.astype(str) + np.where(s.timestamp.dt.month <= 6, "-H1", "-H2")

    def summarise(df):
        return pd.Series(dict(
            votes=len(df), epp_with_right=df.epp_with_right.mean(),
            right_wins_when_epp_joins=df[df.epp_with_right].right_won.mean(),
            right_wins_when_epp_against=df[~df.epp_with_right].right_won.mean()))
    subsets = {"all contested votes": s, "final votes (is_main)": s[s.is_main],
               "legislation (COD)": s[s.procedure_type == "COD"]}
    by_term = pd.concat({k: v.groupby("term").apply(summarise, include_groups=False)
                         for k, v in subsets.items()}, names=["subset"]).reset_index()
    by_half = s.groupby("half").apply(summarise, include_groups=False).reset_index()
    by_half["term"] = by_half.half.map(s.groupby("half").term.agg(lambda x: x.mode().iloc[0]))
    return by_term, by_half


# share of contested votes that flip if one group switches sides (simple majority)
def voting_power(d, terms=(9, 10)):
    _, n_for, n_against, meta = _group_majorities(d)
    tot_for, tot_against = n_for.sum(axis=1), n_against.sum(axis=1)
    passed = tot_for > tot_against
    rows = []
    for g in n_for.columns:
        if g == "NI":
            continue

        # group g switches sides: its FOR votes become AGAINST and the other way round
        f2 = tot_for - n_for[g] + n_against[g]
        a2 = tot_against - n_against[g] + n_for[g]
        flipped = (f2 > a2) != passed
        for term in terms:
            ids = meta.index[meta.term == term].intersection(flipped.index)

            # skip groups that didn't exist in the term
            members = n_for.loc[ids, g] + n_against.loc[ids, g]
            if members.mean() > 0:
                rows.append(dict(group=g, term=term, pivotal_share=flipped[ids].mean(),
                                 mean_voting_members=members.mean()))
    t = pd.DataFrame(rows).pivot(index="group", columns="term",
                                 values=["pivotal_share", "mean_voting_members"])
    t.columns = [f"{name}_term{term}" for name, term in t.columns]
    return t.reset_index()


# EP6 legislation left out: procedure type known for only ~21% of its votes
def epp_pivot_all_terms(d):
    by_term, by_half = epp_pivot(d)
    cod = by_term.subset == "legislation (COD)"
    by_term = by_term[~(cod & (by_term.term == 6))].reset_index(drop=True)
    return by_term, by_half
