# Merged 2004-2026 data: VoteWatch (terms 6-8) + HowTheyVote, groups and parties on the vote date
import pandas as pd
import config
from paths import RAW, PROC
from config import (VW_TERMS, MERGED_VW_TERMS, HTV_START, EP_TERM_STARTS, LOPSIDED,
                    GROUP_ALIASES, EP_GROUP_CODES)
from data_sources.ep_api import load_history, HISTORY
from data_sources.votewatch import build_vw_term

OUT = {"votes": PROC / "merged_votes.parquet", "member_votes": PROC / "merged_member_votes.parquet"}


# HowTheyVote's own group and party per vote are kept (same EP records)
def build_htv():
    v = pd.read_parquet(PROC / "votes.parquet")
    v = v[v.timestamp >= HTV_START]
    titles = pd.read_csv(RAW / "votes.csv.gz", usecols=["id", "display_title"]) \
               .set_index("id").display_title
    votes = pd.DataFrame({
        "vote_id": v.vote_id.astype("int32"), "source": "howtheyvote",
        "source_vote_id": v.vote_id.astype("int32"), "timestamp": v.timestamp,
        "title": v.vote_id.map(titles).astype("string"), "is_main": v.is_main.astype(bool),
        "procedure_type": v.procedure_type.astype("string"),
        "policy_area": pd.Series(pd.NA, index=v.index, dtype="string"),
        "count_for": v.count_for, "count_against": v.count_against,
        "count_abstention": v.count_abstention, "counts_source": "official",
        "passed": v.passed.astype(bool),
    })
    mv = pd.read_parquet(PROC / "member_votes.parquet")
    mv = mv[mv.vote_id.isin(votes.vote_id)]
    mv = pd.DataFrame({
        "vote_id": mv.vote_id.to_numpy(), "member_id": mv.member_id.to_numpy(),
        "position": mv.position.astype(str).to_numpy(),
        "country_code": mv.country_code.astype(str).to_numpy(),
        "group_code": mv.group_code.astype(str).replace(GROUP_ALIASES).to_numpy(),
        "national_party_id": mv.national_party_id.to_numpy(),
        "party": mv.party.astype(str).to_numpy(),
        "group_source": "howtheyvote", "party_source": "howtheyvote",
    })
    return votes, mv


def finish_votes(votes):
    starts = pd.Series({t: pd.Timestamp(d) for t, d in EP_TERM_STARTS.items()}).sort_values()

    # a vote belongs to the last term that started on or before its date
    votes["term"] = pd.cut(votes.timestamp, list(starts) + [pd.Timestamp("2100-01-01")],
                           labels=list(starts.index), right=False).astype("int8")
    cast = votes.count_for + votes.count_against
    votes["top_share"] = votes[["count_for", "count_against"]].max(axis=1) / cast.where(cast > 0)
    votes["contested"] = votes.top_share <= LOPSIDED
    for c in ["count_for", "count_against", "count_abstention"]:
        votes[c] = votes[c].astype("Int32")
    votes["source"] = votes.source.astype("category")
    votes["counts_source"] = votes.counts_source.astype("category")
    return votes.sort_values(["timestamp", "vote_id"]).reset_index(drop=True)


def compact(mv):
    for c in ["position", "country_code", "group_code", "party", "group_source", "party_source",
              "vw_group_code"]:
        mv[c] = mv[c].astype("category")
    mv["national_party_id"] = mv.national_party_id.astype("Int32")
    return mv


def build():
    history = load_history()
    countries = pd.read_csv(RAW / "countries.csv.gz").set_index("label")["code"]
    vw = {t: build_vw_term(t, history, countries) for t in VW_TERMS}

    # VoteWatch EP9: verification only
    v9, mv9 = vw.pop(9)
    finish_votes(v9).to_parquet(PROC / "vw9_votes.parquet", index=False)
    compact(mv9).to_parquet(PROC / "vw9_member_votes.parquet", index=False)

    htv_votes, htv_mv = build_htv()
    votes = finish_votes(pd.concat([vw[t][0] for t in MERGED_VW_TERMS] + [htv_votes],
                                   ignore_index=True))

    # stack VoteWatch terms 6-8 and HowTheyVote
    mv = pd.concat([vw[t][1] for t in MERGED_VW_TERMS] + [htv_mv], ignore_index=True)
    mv = compact(mv)
    votes.to_parquet(OUT["votes"], index=False)
    mv.to_parquet(OUT["member_votes"], index=False)
    print(f"merged: {len(votes):,} votes {votes.timestamp.min().date()} - "
          f"{votes.timestamp.max().date()} ({votes.term.value_counts().sort_index().to_dict()}), "
          f"{len(mv):,} MEP-votes, {mv.member_id.nunique():,} MEPs")


# vw_group_code is only kept for verification
def load_merged(columns=None):
    if not all(f.exists() for f in OUT.values()):
        build()
    return {"votes": pd.read_parquet(OUT["votes"]),
            "member_votes": pd.read_parquet(OUT["member_votes"], columns=columns)}


# term = analysis periods (config.TERMS for 9-10, 0 for Jul 2019 - Jan 2020)
def load_terms(columns=("vote_id", "member_id", "position", "country_code",
                                "group_code", "party")):
    d = load_merged(columns=list(columns))
    v = d["votes"]

    # terms 6-8 stay, 9-10 are set again from config.TERMS (0 = outside)
    term = v.term.where(v.term < 9, 0).astype("int8")
    for t, (lo, hi) in config.TERMS.items():
        term[(v.timestamp >= lo) & (v.timestamp < hi)] = t
    d["votes"] = v.assign(term=term)
    return d


# same windows as MEMBERSHIP_TERMS in analysis/switcher_auc.py
HTV_MEMBERSHIP_TERMS = {9: ("2019-07-02", "2024-07-16"), 10: ("2024-07-16", "2030-01-01")}


def term_windows():
    starts = list(EP_TERM_STARTS.items())

    # each term runs until the next one starts
    w = {t: (s, starts[i + 1][1]) for i, (t, s) in enumerate(starts[:-1])}
    w.update(HTV_MEMBERSHIP_TERMS)
    return w


# EP records for terms 6-8, HowTheyVote's own table for 9-10
def group_memberships():
    h = pd.read_csv(HISTORY, parse_dates=["start_date", "end_date"])
    h = h[h.kind == "EU_POLITICAL_GROUP"]
    parts = []
    for t, (lo, hi) in term_windows().items():
        if t >= 9:
            continue

        # memberships that overlap the term
        g = h[(h.start_date < hi) & (h.end_date.isna() | (h.end_date >= lo))].copy()
        unknown = set(g.org_label) - set(EP_GROUP_CODES)
        assert not unknown, f"add to config.EP_GROUP_CODES: {unknown}"
        parts.append(g.assign(group_code=g.org_label.map(EP_GROUP_CODES), term=t))
    htv = pd.read_csv(RAW / "group_memberships.csv.gz", parse_dates=["start_date", "end_date"])
    htv["group_code"] = htv.group_code.replace(GROUP_ALIASES)
    cols = ["member_id", "group_code", "term", "start_date", "end_date"]
    return pd.concat([p[cols] for p in parts] + [htv[cols]], ignore_index=True)


# OEIL subjects and VoteWatch policy areas in one vote_topics table
def add_topics(d):
    htv = pd.read_parquet(PROC / "vote_topics.parquet")
    htv = htv.assign(topic=htv.topic.astype(str), source="OEIL subject")
    v = d["votes"]
    vw = v[v.vote_id >= config.VW_VOTE_ID_OFFSET].dropna(subset=["policy_area"])
    vw = pd.DataFrame({"vote_id": vw.vote_id, "topic": "VW:" + vw.policy_area,
                       "label": vw.policy_area, "source": "VoteWatch policy area"})
    d["vote_topics"] = pd.concat([htv[["vote_id", "topic", "label", "source"]], vw],
                                 ignore_index=True)
    return d


# only the policy categories of the term's source
def topics_for(d, term):
    src = "VoteWatch policy area" if term <= 8 else "OEIL subject"
    vt = d["vote_topics"]
    return dict(d, vote_topics=vt[vt.source == src])


def overview(d):
    v, mv = d["votes"], d["member_votes"]
    t = v[v.term > 0]
    o = t.groupby("term").agg(votes=("vote_id", "size"), contested=("contested", "sum"),
                              first=("timestamp", "min"), last=("timestamp", "max"),
                              source=("source", lambda s: "/".join(sorted(set(map(str, s))))))
    x = mv[mv.vote_id.isin(t.vote_id)]
    x = x.assign(term=x.vote_id.map(t.set_index("vote_id").term))
    o["meps"] = x.groupby("term").member_id.nunique()
    o["mep_votes"] = x.groupby("term").size()
    o["share_for_against"] = x.position.isin(config.POSITIONS).groupby(x.term).mean()
    return o.reset_index()
