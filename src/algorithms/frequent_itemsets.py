# Our own A-priori, PCY and multistage PCY (checked against brute force in tests/)
from itertools import combinations
from collections import Counter
import time
import numpy as np


# counts every itemset, only for testing on small data (exponential)
def brute_force(baskets, min_support, max_size=3):
    threshold = _threshold(min_support, len(baskets))
    counts = Counter()
    for b in baskets:
        b = sorted(b)

        # count every subset of size 1..max_size of the basket
        for k in range(1, max_size + 1):
            counts.update(frozenset(c) for c in combinations(b, k))
    return {s: c for s, c in counts.items() if c >= threshold}


def _threshold(min_support, n_baskets):
    # a fraction is turned into a number of baskets
    return min_support * n_baskets if min_support < 1 else min_support


# ids are sorted by name so the PCY hash is the same on every machine
def _encode(baskets):
    items = sorted(set().union(*baskets))
    index = {name: i for i, name in enumerate(items)}
    encoded = [np.array(sorted(index[x] for x in b), dtype=np.int64) for b in baskets]
    return items, encoded


def _count_items(encoded, n_items):
    if not encoded:
        return np.zeros(n_items, dtype=np.int64)
    return np.bincount(np.concatenate(encoded), minlength=n_items)


# baskets in chunks as a 0/1 matrix; a basket has a candidate if all its columns are 1
def _count_candidates(encoded, candidates, n_items, chunk=256):
    counts = np.zeros(len(candidates), dtype=np.int64)
    if len(candidates) == 0:
        return counts
    for start in range(0, len(encoded), chunk):
        part = encoded[start:start + chunk]

        # 0/1 matrix of this chunk: one row per basket, one column per item
        M = np.zeros((len(part), n_items), dtype=bool)
        for r, ids in enumerate(part):
            M[r, ids] = True

        # AND together the columns of the candidate's items
        contains = M[:, candidates[:, 0]]
        for col in range(1, candidates.shape[1]):
            contains &= M[:, candidates[:, col]]
        counts += contains.sum(axis=0)
    return counts


# join (k-1)-sets with the same prefix, keep if every (k-1)-subset is frequent
def _next_candidates(frequent_prev):
    prev = sorted(frequent_prev)
    prev_set = set(prev)
    by_prefix = {}
    for t in prev:
        # group the (k-1)-sets by everything except their last item
        by_prefix.setdefault(t[:-1], []).append(t[-1])
    out = []
    for prefix, lasts in by_prefix.items():
        for a, b in combinations(lasts, 2):          # lasts are sorted, so a < b
            cand = prefix + (a, b)

            # keep the candidate only if all its (k-1)-subsets are frequent
            if all(sub in prev_set for sub in combinations(cand, len(cand) - 1)):
                out.append(cand)
    return out


# A-priori passes for sizes k+1, k+2, ...
def _levels_from(frequent_k, k, encoded, n_items, threshold, max_size, stats, result):
    while k < max_size and frequent_k:
        k += 1
        cands = _next_candidates(frequent_k)
        stats["candidates"][k] = len(cands)

        # k item ids + 1 count per candidate, 4 bytes each
        stats["memory_bytes"][k] = 4 * len(cands) * (k + 1)
        if not cands:
            break
        arr = np.array(cands, dtype=np.int64)
        counts = _count_candidates(encoded, arr, n_items)
        frequent_k = []
        for cand, c in zip(cands, counts):
            if c >= threshold:
                frequent_k.append(cand)
                result[cand] = int(c)
        stats["frequent"][k] = len(frequent_k)
        stats["passes"] += 1


def _decode(result, items):
    return {frozenset(items[i] for i in ids): c for ids, c in result.items()}


# min_support is a fraction or a count; returns (frequent, stats)
def apriori(baskets, min_support, max_size=3):
    t0 = time.perf_counter()
    threshold = _threshold(min_support, len(baskets))
    items, encoded = _encode(baskets)
    n_items = len(items)
    stats = dict(candidates={}, frequent={}, memory_bytes={}, passes=1)

    # pass 1: count the single items
    item_counts = _count_items(encoded, n_items)
    frequent_items = [i for i in range(n_items) if item_counts[i] >= threshold]
    result = {(i,): int(item_counts[i]) for i in frequent_items}
    stats["candidates"][1] = n_items
    stats["frequent"][1] = len(frequent_items)
    stats["memory_bytes"][1] = 4 * n_items

    # pass 2: every pair of frequent items is a candidate
    if max_size >= 2:
        cands = list(combinations(frequent_items, 2))
        stats["candidates"][2] = len(cands)
        stats["memory_bytes"][2] = 4 * len(cands)     # triangular matrix, 4 bytes per pair
        counts = _count_candidates(encoded, np.array(cands, dtype=np.int64).reshape(-1, 2),
                                   n_items)
        frequent_pairs = [c for c, n in zip(cands, counts) if n >= threshold]
        result.update({c: int(n) for c, n in zip(cands, counts) if n >= threshold})
        stats["frequent"][2] = len(frequent_pairs)
        stats["passes"] += 1
        _levels_from(frequent_pairs, 2, encoded, n_items, threshold, max_size, stats, result)

    stats["time_s"] = time.perf_counter() - t0
    return _decode(result, items), stats


def _hash_pairs(i, j, n_buckets):
    return (i * 1_000_003 + j * 999_983) % n_buckets


# pass 1 also hashes every pair to a bucket, pass 2 only counts pairs in frequent buckets
def pcy(baskets, min_support, n_buckets=100_003, max_size=2):
    t0 = time.perf_counter()
    threshold = _threshold(min_support, len(baskets))
    items, encoded = _encode(baskets)
    n_items = len(items)
    stats = dict(candidates={}, frequent={}, memory_bytes={}, passes=1,
                 n_buckets=n_buckets)

    item_counts = _count_items(encoded, n_items)

    # pass 1 also hashes every pair of every basket into a bucket
    buckets = np.zeros(n_buckets, dtype=np.int64)
    for ids in encoded:
        if len(ids) < 2:
            continue

        # all pairs (a, b) with a < b in the basket
        a, b = np.triu_indices(len(ids), k=1)
        np.add.at(buckets, _hash_pairs(ids[a], ids[b], n_buckets), 1)
    frequent_items = [i for i in range(n_items) if item_counts[i] >= threshold]
    result = {(i,): int(item_counts[i]) for i in frequent_items}
    stats["candidates"][1] = n_items
    stats["frequent"][1] = len(frequent_items)
    stats["memory_bytes"][1] = 4 * n_items + 4 * n_buckets
    stats["bucket_counts_bytes"] = 4 * n_buckets

    if max_size >= 2:
        # between the passes: bucket counts -> bitmap of frequent buckets
        bitmap = buckets >= threshold
        stats["frequent_bucket_share"] = float(bitmap.mean())
        stats["bitmap_bytes"] = int(np.ceil(n_buckets / 8))

        all_pairs = np.array(list(combinations(frequent_items, 2)), dtype=np.int64).reshape(-1, 2)

        # candidate = both items frequent and the pair's bucket frequent
        keep = bitmap[_hash_pairs(all_pairs[:, 0], all_pairs[:, 1], n_buckets)]
        cands = all_pairs[keep]
        stats["pairs_of_frequent_items"] = len(all_pairs)
        stats["candidates"][2] = len(cands)
        stats["memory_bytes"][2] = stats["bitmap_bytes"] + 12 * len(cands)   # triples, 12 bytes each
        counts = _count_candidates(encoded, cands, n_items)
        frequent_pairs = []
        for (i, j), n in zip(cands, counts):
            if n >= threshold:
                frequent_pairs.append((int(i), int(j)))
                result[(int(i), int(j))] = int(n)
        stats["frequent"][2] = len(frequent_pairs)
        stats["passes"] += 1
        _levels_from(frequent_pairs, 2, encoded, n_items, threshold, max_size, stats, result)

    stats["time_s"] = time.perf_counter() - t0
    return _decode(result, items), stats


# multistage PCY (our modification): a second hash table removes more false candidates
def _hash_pairs_2(i, j, n_buckets):
    return (i * 2_000_003 + j * 1_999_993 + 11) % n_buckets


def _pcy_pass2(encoded, frequent_items, keep_fn, n_items, threshold, max_size,
               stats, result, extra_bytes):
    all_pairs = np.array(list(combinations(frequent_items, 2)), dtype=np.int64).reshape(-1, 2)
    cands = all_pairs[keep_fn(all_pairs[:, 0], all_pairs[:, 1])]
    stats["pairs_of_frequent_items"] = len(all_pairs)
    stats["candidates"][2] = len(cands)
    stats["memory_bytes"][2] = extra_bytes + 12 * len(cands)
    counts = _count_candidates(encoded, cands, n_items)
    frequent_pairs = []
    for (i, j), n in zip(cands, counts):
        if n >= threshold:
            frequent_pairs.append((int(i), int(j)))
            result[(int(i), int(j))] = int(n)
    stats["frequent"][2] = len(frequent_pairs)
    stats["passes"] += 1
    _levels_from(frequent_pairs, 2, encoded, n_items, threshold, max_size, stats, result)


# a pair is counted only if its bucket is frequent in both hash tables
def pcy_multistage(baskets, min_support, n_buckets=100_003, max_size=2):
    t0 = time.perf_counter()
    threshold = _threshold(min_support, len(baskets))
    items, encoded = _encode(baskets)
    n_items = len(items)
    stats = dict(candidates={}, frequent={}, memory_bytes={}, passes=1, n_buckets=n_buckets)
    item_counts = _count_items(encoded, n_items)
    b1 = np.zeros(n_buckets, dtype=np.int64)
    for ids in encoded:
        if len(ids) < 2:
            continue
        a, b = np.triu_indices(len(ids), k=1)
        np.add.at(b1, _hash_pairs(ids[a], ids[b], n_buckets), 1)
    frequent_items = [i for i in range(n_items) if item_counts[i] >= threshold]
    is_freq = np.zeros(n_items, bool)
    is_freq[frequent_items] = True
    result = {(i,): int(item_counts[i]) for i in frequent_items}
    stats["candidates"][1] = n_items
    stats["frequent"][1] = len(frequent_items)
    stats["memory_bytes"][1] = 4 * n_items + 4 * n_buckets
    if max_size >= 2:
        m1 = b1 >= threshold
        # extra pass: rehash surviving pairs into a second table
        b2 = np.zeros(n_buckets, dtype=np.int64)
        for ids in encoded:
            # only pairs of frequent items whose first bucket is frequent go into b2
            ids = ids[is_freq[ids]]
            if len(ids) < 2:
                continue
            a, b = np.triu_indices(len(ids), k=1)
            i, j = ids[a], ids[b]
            ok = m1[_hash_pairs(i, j, n_buckets)]
            np.add.at(b2, _hash_pairs_2(i[ok], j[ok], n_buckets), 1)
        stats["passes"] += 1
        stats["memory_bytes"]["rehash"] = int(np.ceil(n_buckets / 8)) + 4 * n_buckets
        m2 = b2 >= threshold
        stats["frequent_bucket_share"] = float(m1.mean())
        stats["frequent_bucket_share_stage2"] = float(m2.mean())

        # candidate = frequent bucket in both tables
        keep = lambda i, j: m1[_hash_pairs(i, j, n_buckets)] & m2[_hash_pairs_2(i, j, n_buckets)]
        _pcy_pass2(encoded, frequent_items, keep, n_items, threshold, max_size, stats,
                   result, 2 * int(np.ceil(n_buckets / 8)))
    stats["time_s"] = time.perf_counter() - t0
    return _decode(result, items), stats
