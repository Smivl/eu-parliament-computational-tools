# Dated group and party memberships of every MEP from the EP Open Data API (cached)
import json
import ssl
import time
import unicodedata
import urllib.request

import pandas as pd
from paths import RAW
from config import EP_API, VW_TERMS, VOTEWATCH_DIR, VW_COUNTRY_ALIASES, VW_EP7_MANUAL_IDS

CACHE = RAW / "ep_api"
HISTORY = RAW / "ep_group_history.csv"
CITIZENSHIP = RAW / "ep_citizenship.csv"
EP7_IDS = RAW / "votewatch_ep7_ids.csv"
KINDS = ("EU_POLITICAL_GROUP", "NATIONAL_POLITICAL_GROUP")
PAUSE = 0.3   # seconds between requests; the API answers HTTP 429 when hit faster


def _ssl():
    # python.org Python on macOS ships without root certificates; use certifi if present
    try:
        import certifi
        return ssl.create_default_context(cafile=certifi.where())
    except ImportError:
        return ssl.create_default_context()


SSL = _ssl()


# cached API call, retries with backoff
def get_json(path, cache_file):
    if cache_file.exists():
        return json.loads(cache_file.read_text())
    url = EP_API + path + ("&" if "?" in path else "?") + "format=application%2Fld%2Bjson"
    req = urllib.request.Request(url, headers={"User-Agent": "mep-voting-blocs/1.0 (research)",
                                               "Accept": "application/ld+json"})

    # up to 8 tries, waiting Retry-After or an increasing delay
    for attempt in range(8):
        try:
            time.sleep(PAUSE)
            with urllib.request.urlopen(req, timeout=60, context=SSL) as r:
                data = json.loads(r.read())
            break
        except Exception as e:
            if attempt == 7:
                raise RuntimeError(f"{url}: {e}")
            wait = getattr(e, "headers", None) and e.headers.get("Retry-After")
            time.sleep(int(wait) if wait and str(wait).isdigit() else 5 * 2 ** attempt)

    # cache the answer so reruns don't call the API again
    cache_file.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps(data))
    return data


# only the MEP columns of a VoteWatch workbook (fast)
def read_meta(term):
    import openpyxl
    path = RAW / VOTEWATCH_DIR / VW_TERMS[term]["rcv"]
    ws = openpyxl.load_workbook(path, read_only=True).worksheets[0]
    rows = list(ws.iter_rows(max_col=11, values_only=True))
    rows = rows[1:] if term == 6 else rows   # EP6: junk header row above the real one
    df = pd.DataFrame(rows[1:], columns=[str(c) for c in rows[0]])
    df = df[df.iloc[:, 0].notna() & (df.iloc[:, 0].astype(str).str.strip() != "")]
    return pd.DataFrame({
        "id": df.iloc[:, 0].astype(str).str.strip().astype(int).to_numpy(),
        "first_name": df["Fname"].astype(str).str.strip().to_numpy(),
        "last_name": df["Lname"].astype(str).str.strip().to_numpy(),
        "country": df["Country"].astype(str).str.strip().to_numpy(),
    })


# lowercase ASCII letters only, so names with accents compare equal
def norm(s):
    s = str(s).translate(str.maketrans({"ø": "o", "Ø": "o", "ł": "l", "Ł": "l", "ß": "ss",
                                        "đ": "d", "Đ": "d", "æ": "ae", "Æ": "ae"}))
    s = unicodedata.normalize("NFKD", s)
    return "".join(c for c in s.lower() if "a" <= c <= "z")


# EP7 has no EP IDs: match by full name, then looser keys, then the manual list
def match_ep7(meta):
    api = pd.DataFrame(get_json("meps?parliamentary-term=7&offset=0&limit=2000",
                                CACHE / "term7_meps.json")["data"])
    api["member_id"] = api.identifier.astype(int)
    api["k_full"] = (api.givenName + api.familyName).map(norm)
    api["k_first"] = (api.givenName.str.split().str[0] + api.familyName).map(norm)
    api["k_last"] = api.familyName.map(norm)
    meta = meta.assign(k_full=(meta.first_name + meta.last_name).map(norm),
                       k_first=(meta.first_name.str.split().str[0] + meta.last_name).map(norm),
                       k_last=meta.last_name.map(norm))
    meta["member_id"] = pd.NA
    meta["how"] = pd.NA

    # strictest key first, and only keys that are unique on the EP side
    for key in ["k_full", "k_first", "k_last"]:
        unique = api.drop_duplicates(key, keep=False).set_index(key)["member_id"]
        todo = meta.member_id.isna()
        meta.loc[todo, "member_id"] = meta.loc[todo, key].map(unique)
        meta.loc[todo & meta.member_id.notna(), "how"] = key

    # surname variants (married name, particle...), only used if exactly one EP MEP fits
    def similar(a, b):
        return a in b or b in a or a[:5] == b[:5]
    for i in meta.index[meta.member_id.isna()]:
        first, last = norm(meta.first_name[i].split()[0]), norm(meta.last_name[i])
        cand = api[api.givenName.map(lambda g: norm(g.split()[0])[:4] == first[:4]
                                     or norm(g.split()[0])[1:5] == first[1:5])
                   & api.k_last.map(lambda k: similar(k, last))]
        if len(cand) == 1:
            meta.loc[i, ["member_id", "how"]] = [cand.member_id.iloc[0], "surname_variant"]
    for last, mid in VW_EP7_MANUAL_IDS.items():
        meta.loc[meta.last_name.eq(last), ["member_id", "how"]] = [mid, "manual"]

    # no EP ID may be matched twice
    dup = meta.member_id.dropna().duplicated(keep=False)
    assert not dup.any(), meta.loc[dup[dup].index, ["first_name", "last_name", "member_id"]]
    return meta


def parse(mep):
    rows = []
    for m in mep.get("hasMembership", []):
        # keep only group and national party memberships
        kind = str(m.get("membershipClassification", "")).split("/")[-1]
        if kind in KINDS:
            p = m.get("memberDuring", {})
            rows.append({"member_id": int(mep["identifier"]), "kind": kind,
                         "org_id": m["organization"].split("/")[-1],
                         "start_date": p.get("startDate"), "end_date": p.get("endDate")})
    return rows, mep.get("citizenship", "").split("/")[-1]


def main():
    countries = pd.read_csv(RAW / "countries.csv.gz").set_index("label")["code"]
    metas = {t: read_meta(t) for t in VW_TERMS}

    m7 = match_ep7(metas[7])
    print(f"EP7 name matches: {m7.how.value_counts().to_dict()}, "
          f"unmatched: {m7.member_id.isna().sum()} {m7.last_name[m7.member_id.isna()].tolist()}")

    # EP7 rows without a match are dropped
    metas[7] = m7.assign(id=m7.member_id).dropna(subset=["id"])

    want = []   # (member_id, expected ISO-3 country, term)
    for t, meta in metas.items():
        iso = meta.country.replace(VW_COUNTRY_ALIASES).map(countries)
        want += list(zip(meta.id.astype(int), iso, [t] * len(meta)))
    htv = pd.read_csv(RAW / "members.csv.gz", usecols=["id", "country_code"])
    want += list(zip(htv.id, htv.country_code, ["htv"] * len(htv)))

    # every MEP from any source, fetched once
    ids = sorted({int(w[0]) for w in want})
    todo = sum(not (CACHE / "meps" / f"{i}.json").exists() for i in ids)
    print(f"{len(ids)} MEPs, {todo} not cached yet; fetching from {EP_API} ...")
    rows, citizenship = [], {}
    for n, i in enumerate(ids, 1):
        data = get_json(f"meps/{i}", CACHE / "meps" / f"{i}.json")
        r, c = parse(data["data"][0])
        rows += r
        citizenship[i] = c
        if n % 200 == 0:
            print(f"  {n}/{len(ids)}")
    hist = pd.DataFrame(rows)

    # mismatch = wrong EP7 name match, or an MEP elected outside their own country
    bad = sorted({(t, i, c, citizenship.get(i)) for i, c, t in want if citizenship.get(i) != c},
                 key=str)
    print(f"source country != EP citizenship: {len(bad)} {bad[:20]}")

    orgs = sorted(hist.org_id.unique())
    labels = [get_json(f"corporate-bodies/{o}", CACHE / "orgs" / f"{o}.json")["data"][0]
              .get("label") for o in orgs]
    hist["org_label"] = hist.org_id.map(dict(zip(orgs, labels)))
    hist = hist[["member_id", "kind", "org_id", "org_label", "start_date", "end_date"]]
    hist.sort_values(["member_id", "kind", "start_date"]).to_csv(HISTORY, index=False)
    pd.Series(citizenship, name="citizenship").rename_axis("member_id").reset_index().to_csv(
        CITIZENSHIP, index=False)
    m7[["id", "member_id", "how"]].rename(columns={"id": "vw_id"}).dropna(
        subset=["member_id"]).to_csv(EP7_IDS, index=False)
    print(f"wrote {HISTORY.name}: {len(hist):,} memberships of {hist.member_id.nunique()} MEPs")


def load_history():
    h = pd.read_csv(HISTORY, parse_dates=["start_date", "end_date"])
    h["org_id"] = h.org_id.astype(int)
    return h


# membership covering each (member_id, date); on a switch day the later one wins
def on_date(keys, h):
    m = keys.merge(h, on="member_id")
    m = m[(m.start_date <= m.date) & (m.end_date.isna() | (m.date <= m.end_date))]
    return m.sort_values("start_date").drop_duplicates(["member_id", "date"], keep="last")


if __name__ == "__main__":
    main()
