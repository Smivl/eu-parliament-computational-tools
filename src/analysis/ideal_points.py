import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score
from config import POSITIONS, EXTREMES
from algorithms.svd import ideal_points


# silhouette by group, country and party against shuffled labels
def separation(coords, lab, n_perm=100, seed=0, exclude_ni=True):
    # NI is not a group, so it is left out by default
    mask = (lab.group != "NI").to_numpy() if exclude_ni else np.ones(len(lab), bool)
    rng = np.random.default_rng(seed)
    rows = []
    for col in ["group", "country", "party"]:
        y = lab[col].to_numpy()[mask]
        # silhouette needs at least 2 members per label
        vc = pd.Series(y).value_counts()
        keep = np.isin(y, vc[vc >= 2].index)
        x, y = coords[mask][keep], y[keep]
        obs = silhouette_score(x, y)

        # chance level from shuffled labels
        null = [silhouette_score(x, rng.permutation(y)) for _ in range(n_perm)]
        rows.append(dict(label=col, silhouette=obs, chance_mean=np.mean(null),
                         chance_p95=np.percentile(null, 95), n_meps=len(y),
                         n_labels=len(np.unique(y))))
    return pd.DataFrame(rows)


# R^2 of dim 2 from a line and a parabola in dim 1 (high quadratic = horseshoe artefact)
def arch_check(coords):
    x, y = coords[:, 0], coords[:, 1]
    out = {}
    for degree, name in [(1, "R2_linear"), (2, "R2_quadratic")]:
        # least-squares fit of y on 1, x (and x^2)
        A = np.vstack([x ** k for k in range(degree + 1)]).T
        resid = y - A @ np.linalg.lstsq(A, y, rcond=None)[0]

        # R^2
        out[name] = 1 - resid.var() / y.var()
    return out


# on votes where the centre agrees, how often do The Left and the far right both oppose it?
def extremes_by_term(d, term, extremes=EXTREMES, drop_parties=()):
    centre, far = extremes[term]
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    if len(drop_parties):
        x = x[~(x.group_code.astype(str).isin(far) & x.party.astype(str).isin(drop_parties))]
    x = pd.DataFrame({"vote_id": x.vote_id.to_numpy(), "group": x.group_code.astype(str).to_numpy(),
                      "pos": np.where(x.position.to_numpy() == "FOR", 1, -1)})

    # sign of a group's net vote = its majority
    net = x.groupby(["vote_id", "group"]).pos.sum().unstack(fill_value=0)
    m = np.sign(net)

    # majority of all far-right groups together
    farm = np.sign(net[[g for g in far if g in net]].sum(axis=1))

    # votes where all centre groups have the same majority and it isn't a tie
    unity = (m[centre].nunique(axis=1) == 1) & (m[centre[0]] != 0)
    c, f = m[unity], farm[unity]

    # how often The Left, the far right and both vote against the centre
    left_opp = (c.GUE_NGL == -c[centre[0]]).mean()
    right_opp = (f == -c[centre[0]]).mean()
    both = ((c.GUE_NGL == -c[centre[0]]) & (f == -c[centre[0]])).mean()

    # The Left and the far right on the same side, over votes where neither is tied
    agree = ((m.GUE_NGL == farm) & (m.GUE_NGL != 0)).sum() / ((m.GUE_NGL != 0) & (farm != 0)).sum()
    return dict(term=term, centre="+".join(centre), far_right="+".join(far),
                centre_united_share=unity.mean(), left_opposes=left_opp,
                far_right_opposes=right_opp, both_oppose=both,
                both_if_independent=left_opp * right_opp,
                ratio_to_independent=both / (left_opp * right_opp),
                left_far_right_majority_agreement=agree)


# majority agreement of one national party with a group (used for M5S in EFDD)
def party_group_agreement(d, term, party, group):
    V, mv = d["votes"], d["member_votes"]
    v = V[(V.term == term) & V.contested]
    x = mv[mv.vote_id.isin(v.vote_id) & mv.position.isin(POSITIONS)]
    x = x.assign(pos=np.where(x.position.to_numpy() == "FOR", 1, -1),
                 grp=x.group_code.astype(str).to_numpy(), pty=x.party.astype(str).to_numpy())

    # majority of the party and of the group on every vote
    p = np.sign(x[x.pty == party].groupby("vote_id").pos.sum())
    g = np.sign(x[x.grp == group].groupby("vote_id").pos.sum())
    both = pd.concat([p, g], axis=1, keys=["p", "g"]).dropna()
    both = both[(both.p != 0) & (both.g != 0)]

    # the group most of the party's votes were cast in
    home = x[x.pty == party].grp.value_counts().index[0]
    return dict(term=term, party=party, group=group, votes=len(both),
                majority_agreement=(both.p == both.g).mean(), party_home_group=home,
                party_share_of_home_group_votes=(x[x.grp == home].pty == party).mean())
