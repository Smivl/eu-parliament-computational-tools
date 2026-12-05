# HowTheyVote.eu data for terms 9-10: download, build the parquet files, load
import urllib.request
import pandas as pd
from paths import RAW, PROC
from config import BASE_URL, RELEASE, TERMS, LOPSIDED, GROUP_ALIASES

FILES = ["members", "group_memberships", "groups", "votes", "member_votes",
         "national_parties", "groups_required_for_majority", "countries",
         "oeil_subjects", "oeil_subject_votes"]


def download():
    print(f"HowTheyVote release {RELEASE}")
    for name in FILES:
        file = RAW / f"{name}.csv.gz"
        if file.exists():
            print(f"{name} already downloaded")
        else:
            print(f"downloading {name}...")
            urllib.request.urlretrieve(BASE_URL + f"{name}.csv.gz", file)
    (RAW / "RELEASE.txt").write_text(RELEASE + "\n")
    print("finished")


def build():
    votes = pd.read_csv(RAW / "votes.csv.gz",
                        usecols=["id", "timestamp", "is_main", "procedure_type",
                                 "count_for", "count_against", "count_abstention", "result"])
    # mixed timestamp formats, read_csv(parse_dates=...) would leave them as text
    votes["timestamp"] = pd.to_datetime(votes["timestamp"], format="mixed")
    assert pd.api.types.is_datetime64_any_dtype(votes["timestamp"])

    votes["term"] = 0

    # term from the vote date
    for term, (lo, hi) in TERMS.items():
        votes.loc[(votes.timestamp >= lo) & (votes.timestamp < hi), "term"] = term
    votes["term"] = votes["term"].astype("int8")   # 0 = outside both study periods

    # A vote is contested if the larger side got at most LOPSIDED of FOR+AGAINST votes
    cast = votes.count_for + votes.count_against

    # share of the larger side among FOR + AGAINST
    top_share = votes[["count_for", "count_against"]].max(axis=1) / cast.where(cast > 0)
    votes["top_share"] = top_share
    votes["contested"] = top_share <= LOPSIDED

    # `result` only exists from 2024, before that FOR > AGAINST (exact for simple majority)
    approx = (votes.count_for > votes.count_against).map({True: "ADOPTED", False: "REJECTED"})
    votes["passed"] = votes["result"].fillna(approx).eq("ADOPTED")
    votes = votes.rename(columns={"id": "vote_id"})
    votes.to_parquet(PROC / "votes.parquet", index=False)

    mv = pd.read_csv(RAW / "member_votes.csv.gz",
                     usecols=["vote_id", "member_id", "position", "country_code",
                              "group_code", "national_party_id",
                              "national_party_short_label"],
                     dtype={"vote_id": "int32", "member_id": "int32",
                            "position": "category", "country_code": "category",
                            "group_code": "category", "national_party_id": "float64",
                            "national_party_short_label": "string"})
    # party ids change between terms, "COUNTRY:label" doesn't
    mv["party"] = (mv.country_code.astype("string") + ":" +
                   mv.national_party_short_label.fillna("none")).astype("category")
    mv = mv.drop(columns=["national_party_short_label"])
    mv["group_code"] = (mv.group_code.astype("string").replace(GROUP_ALIASES)
                        .astype("category"))
    mv["national_party_id"] = mv["national_party_id"].astype("Int32")
    mv.to_parquet(PROC / "member_votes.parquet", index=False)

    sv = pd.read_csv(RAW / "oeil_subject_votes.csv.gz", dtype={"oeil_subject_code": "string"})

    # top-level policy area = the code before the first dot
    sv["topic"] = sv.oeil_subject_code.str.split(".").str[0].astype(int)
    labels = pd.read_csv(RAW / "oeil_subjects.csv.gz", dtype={"code": "string"})
    labels = labels[~labels.code.str.contains(r"\.")].assign(topic=lambda d: d.code.astype(int))
    topics = (sv[["vote_id", "topic"]].drop_duplicates()
              .merge(labels[["topic", "label"]], on="topic", how="left"))
    topics.to_parquet(PROC / "vote_topics.parquet", index=False)

    print(f"votes: {len(votes):,} ({votes.term.value_counts().to_dict()})")
    print(f"member votes: {len(mv):,}")
    print(f"vote-topic links: {len(topics):,}")


# builds the parquet files first if they are missing
def load():
    names = ["votes", "member_votes", "vote_topics"]
    if not all((PROC / f"{n}.parquet").exists() for n in names):
        build()
    d = {n: pd.read_parquet(PROC / f"{n}.parquet") for n in names}
    gm = pd.read_csv(RAW / "group_memberships.csv.gz", parse_dates=["start_date", "end_date"])
    gm["group_code"] = gm.group_code.replace(GROUP_ALIASES)
    d["group_memberships"] = gm
    d["members"] = pd.read_csv(RAW / "members.csv.gz",
                               usecols=["id", "first_name", "last_name", "country_code"])
    d["required"] = pd.read_csv(RAW / "groups_required_for_majority.csv.gz")
    return d
