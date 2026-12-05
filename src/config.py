# Parameters for the whole project; change them here, not in the analysis code

# pinned release so every number is reproducible (HowTheyVote releases weekly)
RELEASE = "2026-11-21"
BASE_URL = f"https://github.com/HowTheyVote/data/releases/download/{RELEASE}/"

# old code for The Left, used for 3 MEPs in Jul 2019 - Feb 2020
GROUP_ALIASES = {"GUE_NGL_1995_0": "GUE_NGL"}

# VoteWatch export (https://cadmus.eui.eu/handle/1814/74918); its EP9 file is only used for checks
VOTEWATCH_DIR = "VoteWatch-EP-voting-data_2004-2022"
VW_TERMS = {
    6: {"rcv": "EP6_RCVs_2022_06_13.xlsx", "docs": "EP6_Voted docs.xlsx",
        "dates": ("2004-07-20", "2009-07-14")},
    7: {"rcv": "EP7_RCVs_2014_06_19.xlsx", "docs": "EP7_Voted docs.xlsx",
        "dates": ("2009-07-14", "2014-07-01")},
    8: {"rcv": "EP8_RCVs_2019_06_25.xlsx", "docs": "EP8_Voted docs.xlsx",
        "dates": ("2014-07-01", "2019-07-02")},
    9: {"rcv": "EP9_RCVs_2022_06_22.xlsx", "docs": "EP9_Voted docs.xlsx",
        "dates": ("2019-07-02", "2022-06-23")},
}
MERGED_VW_TERMS = (6, 7, 8)
HTV_START = "2019-07-02"
# start dates of the legislative terms (unlike TERMS, term 9 starts before Brexit)
EP_TERM_STARTS = {6: "2004-07-20", 7: "2009-07-14", 8: "2014-07-01", 9: "2019-07-02",
                  10: "2024-07-16"}
# vote_id = term * offset + n, so VoteWatch ids never clash with HowTheyVote's
VW_VOTE_ID_OFFSET = 1_000_000
# 0 = not an MEP that day (dropped), 4 = absent, 5 = present but didn't vote, 6 = excused
VW_POSITIONS = {1: "FOR", 2: "AGAINST", 3: "ABSTENTION",
                4: "DID_NOT_VOTE", 5: "DID_NOT_VOTE", 6: "DID_NOT_VOTE"}
EP_API = "https://data.europarl.europa.eu/api/v2/"
# renamed groups share a code; groups whose members changed (ALDE vs Renew) keep their own
EP_GROUP_CODES = {
    "PPE-DE": "EPP", "PPE": "EPP", "PSE": "SD", "S&D": "SD",
    "Verts/ALE": "GREEN_EFA", "GUE/NGL": "GUE_NGL", "The Left": "GUE_NGL", "ECR": "ECR",
    "NI": "NI", "ALDE": "ALDE", "Renew": "RENEW", "UEN": "UEN", "IND/DEM": "IND_DEM",
    "ITS": "ITS", "EFD": "EFD", "EFDD": "EFDD", "ENF": "ENF", "ID": "ID", "PfE": "PFE",
    "ESN": "ESN",
}
# two EP7 MEPs whose names can't be matched automatically (Jędrzejewska = MAZUR, de Jong)
VW_EP7_MANUAL_IDS = {"JĘDRZEJEWSKA": 96782, "JONG": 96748}
VW_COUNTRY_ALIASES = {"Czech Republic": "Czechia"}

# term 9 starts after Brexit (1 Feb 2020) so the set of MEPs is stable
TERMS = {
    9: ("2020-02-01", "2024-07-16"),
    10: ("2024-07-16", "2030-01-01"),
}
# terms 6-8 use the dates in EP_TERM_STARTS, 9-10 use TERMS
ALL_TERMS = (6, 7, 8, 9, 10)
TERM_NAMES = {6: "2004-09", 7: "2009-14", 8: "2014-19", 9: "2020-24", 10: "2024-26"}
# centre and far right of each term (far right = right bloc without ECR)
EXTREMES = {   # term: (centre groups, far-right groups)
    6: (["EPP", "SD", "ALDE"], ["UEN", "IND_DEM", "ITS"]),
    7: (["EPP", "SD", "ALDE"], ["EFD"]),
    8: (["EPP", "SD", "ALDE"], ["EFDD", "ENF"]),
    9: (["EPP", "SD", "RENEW"], ["ID"]),
    10: (["EPP", "SD", "RENEW"], ["PFE"]),
}
EXTREMES_DROP = {8: ["ITA:M5S"]}   # M5S sat in EFDD but mostly votes with The Left

# abstentions and absences count as missing (an abstention is ambiguous)
POSITIONS = ("FOR", "AGAINST")

# drop near-unanimous votes (more than 90% on one side)
LOPSIDED = 0.90

# fewer votes makes agreement too noisy; 500 is about 3% of a term's contested votes
MIN_VOTES = 500

# Minimum number of votes two MEPs must share before their agreement is trusted.
MIN_SHARED = 100

# kNN instead of a threshold: a threshold isolates MEPs, kNN never does
K = 15

GAMMA = 1.0                    # resolution; >1 gives more, smaller communities
SEEDS = list(range(10))        # Louvain is order-dependent, so report over 10 seeds
GAMMA_SWEEP = [0.1, 0.2, 0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0]

N_PERMUTATIONS = 200           # shuffled-label baseline for NMI/ARI
MIN_VOTES_POLICY = 150         # minimum contested votes per policy area / per MEP in it

# a party needs this many voting MEPs to enter a basket
MIN_PARTY_VOTERS = 2
MIN_SUPPORT = 0.30             # share of baskets an itemset must appear in

MIN_PRE_SWITCH_VOTES = 200     # switchers need this many votes before the switch
N_BOOTSTRAP = 2000
