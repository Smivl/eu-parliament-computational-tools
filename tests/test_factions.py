# Tests for analysis/factions.py on a small made-up parliament
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
import numpy as np
import pandas as pd
from analysis.factions import breakaways, decisive, faction_labels


# G = MEPs 0-9 (0-2 are community 1), H = MEPs 10-14; on vote 1, MEPs 0-2 break away
def toy():
    rows = []
    for v in (1, 2):
        for m in range(10):
            pos = -1 if (v == 1 and m < 3) else 1
            rows.append((v, m, "G", "AAA" if m < 3 else "BBB", pos))
        for m in range(10, 15):
            rows.append((v, m, "H", "CCC", -1))
    rec = pd.DataFrame(rows, columns=["vote_id", "member_id", "group", "country", "pos"])
    comm_of = pd.Series([1] * 3 + [0] * 7 + [2] * 5, index=range(15))
    return rec, comm_of


def test_minority_faction_voting_against_its_group_breaks_away():
    rec, comm_of = toy()
    br = breakaways(rec, comm_of)
    assert len(br) == 1
    row = br.iloc[0]
    assert (row.vote_id, row.group, row.comm, row.dissent) == (1, "G", 1, 3)


def test_majority_of_a_group_is_not_a_faction():
    rec, comm_of = toy()
    rec.loc[(rec.vote_id == 2) & (rec.member_id.between(3, 9)), "pos"] = -1   # community 0 = 7 of 10
    br = breakaways(rec, comm_of)
    assert not ((br.vote_id == 2) & (br.comm == 0)).any()


def test_decisive_when_returning_dissenters_flip_the_result():
    rec, comm_of = toy()
    dec = decisive(rec, breakaways(rec, comm_of))
    assert bool(dec.decisive.iloc[0])           # 7-8 fails; with the 3 back it is 10-5


def test_not_decisive_when_margin_is_large():
    rec, comm_of = toy()
    rec.loc[rec.group == "H", "pos"] = 1        # H now votes FOR: 12-3, passes either way
    dec = decisive(rec, breakaways(rec, comm_of))
    assert not dec.decisive.any()


def test_faction_names_use_group_and_country():
    rec, comm_of = toy()
    names = faction_labels(rec, comm_of)
    assert names[(1, "G")] == "G:AAA(3)" and names[(2, "H")] == "H:CCC(5)"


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
