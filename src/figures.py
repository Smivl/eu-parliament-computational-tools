# Report figures (300 dpi PNGs); each group has the same colour in every figure
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from config import ALL_TERMS, TERM_NAMES

INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
GROUP_COLOURS = {
    "EPP": "#257de0", "SD": "#ec4647", "RENEW": "#f2a600", "GREEN_EFA": "#008a17",
    "GUE_NGL": "#ee7fac", "ECR": "#00b894", "ID": "#6a4ce2", "PFE": "#6a4ce2",
    "ESN": "#f47230", "NI": "#9c9c9c",
    # groups that only exist before 2019, coloured like their closest successor
    "ALDE": "#f2a600", "ENF": "#6a4ce2", "EFDD": "#8c6d31", "EFD": "#8c6d31",
    "IND_DEM": "#a0785a", "UEN": "#b07aa1", "ITS": "#4b3b8f",
}
GROUP_NAMES = {"EPP": "EPP", "SD": "S&D", "RENEW": "Renew", "GREEN_EFA": "Greens/EFA",
               "GUE_NGL": "The Left", "ECR": "ECR", "ID": "ID", "PFE": "PfE",
               "ESN": "ESN", "NI": "Non-attached",
               "ALDE": "ALDE", "ENF": "ENF", "EFDD": "EFDD", "EFD": "EFD",
               "IND_DEM": "IND/DEM", "UEN": "UEN", "ITS": "ITS"}
LABEL_COLOURS = {"group": "#257de0", "country": "#f47230", "party": "#00b894"}
LABEL_NAMES = {"group": "European group", "country": "Country", "party": "National party"}

plt.rcParams.update({
    "font.family": "sans-serif", "font.size": 9, "axes.edgecolor": AXIS,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.titlesize": 10, "axes.titlecolor": INK, "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


# push label y-positions apart to at least gap, keeping their order
def _spread(ys, gap):
    idx = np.argsort(ys)
    out = np.array(ys, float)
    for _ in range(50):
        moved = False

        # neighbours closer than gap are pushed apart around their midpoint
        for a, b in zip(idx[:-1], idx[1:]):
            if out[b] - out[a] < gap:
                mid = (out[a] + out[b]) / 2
                out[a], out[b] = mid - gap / 2, mid + gap / 2
                moved = True
        if not moved:
            break
    return out


# nudge overlapping text labels apart vertically
def _repel(pos, coords, fx=0.13, fy=0.07):
    rx = np.ptp(coords[:, 0])
    ry = np.ptp(coords[:, 1])
    p = pos.copy()
    for _ in range(100):
        moved = False
        for i in range(len(p)):
            for j in range(i + 1, len(p)):
                if abs(p[i, 0] - p[j, 0]) < fx * rx and abs(p[i, 1] - p[j, 1]) < fy * ry:
                    s_ = 1 if p[i, 1] >= p[j, 1] else -1
                    p[i, 1] += s_ * 0.02 * ry
                    p[j, 1] -= s_ * 0.02 * ry
                    moved = True
        if not moved:
            break
    lo, hi = coords[:, 0].min() + 0.07 * rx, coords[:, 0].max() - 0.07 * rx
    p[:, 0] = np.clip(p[:, 0], lo, hi)        # keep labels inside the axes
    return p


def _save(fig, path):
    fig.tight_layout()
    if path is not None:
        fig.savefig(path)
    return fig


# maps = {term: (coords, labels, explained)}, one panel per term
def svd_maps(maps, path=None):
    fig, axes = plt.subplots(1, len(maps), figsize=(3.6 * len(maps), 3.4))
    for ax, (term, (c, lab, ex)) in zip(np.atleast_1d(axes), maps.items()):
        g = lab.group.to_numpy()

        # NI first so it is drawn below the groups
        order = ["NI"] + [x for x in GROUP_COLOURS if x != "NI"]
        for grp in order:
            m = g == grp
            if m.any():
                ax.scatter(c[m, 0], c[m, 1], s=9, color=GROUP_COLOURS[grp], alpha=0.75,
                           linewidths=0.3, edgecolors="white", label=GROUP_NAMES[grp])
        groups = list(np.unique(g))

        # group name at the median position of its MEPs
        pos = np.array([[np.median(c[g == x, 0]), np.median(c[g == x, 1])] for x in groups])
        for grp, (x, y) in zip(groups, _repel(pos, c)):
            ax.annotate(GROUP_NAMES[grp], (x, y), fontsize=7.5, color=INK, ha="center",
                        va="center", weight="bold",
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", ec="none", alpha=0.85))
        ax.margins(x=0.12, y=0.06)
        ax.set_title(f"{TERM_NAMES[term]}  ({ex[0]:.0%} + {ex[1]:.0%} of variance)", loc="left")
        ax.set_xlabel("Dimension 1")
        ax.set_ylabel("Dimension 2")
        ax.set_xticks([])
        ax.set_yticks([])
    return _save(fig, path)


PAIR_ORDER = [("same group, same national party", "Same group,\nsame party"),
              ("same group, different country", "Same group,\ndifferent country"),
              ("different group, same country", "Different group,\nsame country"),
              ("different group, different country (baseline)", "Different group,\ndifferent country")]


TERM_SHADES = ["#dbe8f8", "#b9d3f2", "#8bb8ec", "#5797e4", "#257de0"]


def pair_agreement(pairs, path=None):
    fig, b = plt.subplots(figsize=(5.2, 2.9))
    width = 0.8 / len(ALL_TERMS)
    for i, t in enumerate(ALL_TERMS):
        p = pairs[pairs.term == t].set_index("pair_type").mean_agreement
        vals = [p.get(k, np.nan) for k, _ in PAIR_ORDER]

        # one bar per term, side by side
        b.bar(np.arange(len(PAIR_ORDER)) + (i - (len(ALL_TERMS) - 1) / 2) * width, vals,
              width=width * 0.95, color=TERM_SHADES[i], label=TERM_NAMES[t])
    b.set_xticks(np.arange(len(PAIR_ORDER)), [lbl for _, lbl in PAIR_ORDER], fontsize=7.5)
    b.set_ylim(0.4, 1.09)
    b.set_yticks(np.arange(0.4, 1.01, 0.1))
    b.set_ylabel("Mean agreement of MEP pairs")
    b.set_title("How often two MEPs vote the same way", loc="left")
    b.legend(ncol=len(ALL_TERMS), fontsize=6.5, loc="upper right")
    return _save(fig, path)


# left: singular value / shuffled, right: accuracy on held-out votes
def dimensions_needed(pa, ho, max_dim=15, path=None):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.8))
    for i, t in enumerate(ALL_TERMS):
        p = pa[(pa.term == t) & (pa.dim <= max_dim)]
        a.plot(p.dim, p.ratio_to_shuffled, color=TERM_SHADES[i], lw=1.8, marker="o", ms=3,
               label=TERM_NAMES[t])
        h = ho[ho.term == t]
        b.plot(h.k, h.accuracy, color=TERM_SHADES[i], lw=1.8, marker="o", ms=2.5)
        gm = h.group_majority_accuracy.iloc[0]

        # group-label baseline as a short dashed line on the right
        b.plot([17.5, 20.5], [gm, gm], color=TERM_SHADES[i], lw=1.2, ls="--")
    a.axhline(1, color=AXIS, lw=0.8, ls="--")
    a.axvline(2.5, color=AXIS, lw=0.8)
    a.set_xlabel("SVD dimension")
    a.set_ylabel("Singular value / shuffled")
    a.set_title("Strength of each dimension over shuffled votes", loc="left", fontsize=9)
    a.set_xticks([1, 2, 3, 5, 10, 15])
    b.axvline(2, color=AXIS, lw=0.8)
    b.set_xlabel("Dimensions used (k)")
    b.set_ylabel("Hidden votes predicted correctly")
    b.set_title("Prediction of held-out votes (dashed: group label)", loc="left", fontsize=9)
    b.set_xticks([0, 1, 2, 5, 10, 15, 20])
    a.legend(fontsize=7, loc="upper right")
    return _save(fig, path)


# AMI with each label as more SVD dimensions are removed (mean and range over terms)
def residual_sweep(original, residual, path=None):
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    names = {"group": "group", "party": "national party", "country": "country"}
    ks = [0] + sorted(residual.k_dims.unique())
    ends = {}
    for col, lbl in names.items():
        # k = 0 from the step 1 table, then one row per k
        vals = [original[original.label == col].set_index("term").AMI.reindex(ALL_TERMS).to_numpy()]
        for k in ks[1:]:
            r = residual[(residual.k_dims == k) & (residual.label == lbl)]
            vals.append(r.set_index("term").AMI.reindex(ALL_TERMS).to_numpy())
        v = np.array(vals)
        x = np.arange(len(ks))
        ax.fill_between(x, v.min(1), v.max(1), color=LABEL_COLOURS[col], alpha=0.15, lw=0)
        ax.plot(x, v.mean(1), color=LABEL_COLOURS[col], lw=2, marker="o", ms=4)
        ends[col] = v.mean(1)[-1]
    for (col, _), y in zip(ends.items(), _spread(list(ends.values()), gap=0.07)):
        ax.annotate(LABEL_NAMES[col], (len(ks) - 1, y), xytext=(6, 0),
                    textcoords="offset points", va="center", fontsize=7.5, color=INK2,
                    annotation_clip=False)
    ax.set_xticks(np.arange(len(ks)), ["none\n(original)"] + [str(k) for k in ks[1:]])
    ax.set_xlabel("SVD dimensions removed before clustering")
    ax.set_ylabel("AMI with label (0 = chance)")
    ax.set_ylim(0, 1)
    ax.set_title("What organises the votes beneath the map?", loc="left", fontsize=9)
    return _save(fig, path)


# left: breakaway shares per term, right: AUC of the four pre-switch scores
def factions(summary, scores, path=None):
    fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 2.6), gridspec_kw={"width_ratios": [1.2, 1]})
    x = np.arange(len(summary))
    a.bar(x - 0.2, summary.share_votes_with_breakaway, 0.4, color="#b9d3f2",
          label="a faction breaks away")
    a.bar(x + 0.2, summary.share_votes_decided_by_breakaway, 0.4, color="#257de0",
          label="a breakaway decides the result")
    a.set_xticks(x, [TERM_NAMES[t] for t in summary.term], fontsize=7.5)
    a.set_ylabel("Share of contested votes")
    a.set_ylim(0, 1)
    a.set_title("Factions break away often, rarely decisively", loc="left", fontsize=9)
    a.legend(fontsize=7, loc="upper right")
    names = {"against_group": "Votes against group (RQ3)", "ideology_distance": "Distance on dimension 1",
             "residual_distance": "Distance beneath the map", "faction_breakaway": "Faction breaks away"}
    s = scores.set_index("test").loc[list(names)]
    y = np.arange(len(s))[::-1]
    b.errorbar(s.AUC, y, xerr=[s.AUC - s.CI_low, s.CI_high - s.AUC], fmt="o", color="#257de0",
               ecolor="#8bb8ec", capsize=3, ms=5)
    b.axvline(0.5, color=AXIS, lw=0.8, ls="--")
    b.set_yticks(y, list(names.values()), fontsize=7.5)
    b.set_xlim(0.4, 0.8)
    b.set_xlabel("AUC, leavers vs stayers (0.5 = no difference)")
    b.set_title("What sets leavers apart before they leave?", loc="left", fontsize=9)
    return _save(fig, path)


# ALDE and Renew are drawn as one line
def voting_power(power, path=None):
    fig, ax = plt.subplots(figsize=(3.6, 2.8))
    x = np.arange(len(ALL_TERMS))
    p = power.set_index("group")
    lines = [("EPP", ["EPP"]), ("S&D", ["SD"]), ("ALDE / Renew", ["ALDE", "RENEW"]),
             ("Greens/EFA", ["GREEN_EFA"])]
    ends = {}
    for name, codes in lines:
        y = []
        for t in ALL_TERMS:
            # ALDE before 2019, Renew after: take whichever exists
            v = [p.loc[c, f"pivotal_share_term{t}"] for c in codes
                 if c in p.index and not np.isnan(p.loc[c, f"pivotal_share_term{t}"])]
            y.append(v[0] if v else np.nan)
        colour = GROUP_COLOURS[codes[-1]]
        ax.plot(x, y, color=colour, lw=2.2 if name == "EPP" else 1.5, marker="o", ms=4)
        ends[name] = (y[-1], colour)
    for (name, (_, colour)), yy in zip(ends.items(), _spread([v for v, _ in ends.values()], gap=0.05)):
        ax.annotate(name, (x[-1], yy), xytext=(6, 0), textcoords="offset points", va="center",
                    fontsize=7.5, color=INK2, annotation_clip=False)
    ax.set_xticks(x, [TERM_NAMES[t] for t in ALL_TERMS], fontsize=7.5)
    ax.set_ylim(0, 0.7)
    ax.set_ylabel("Share of contested votes\nthe group could flip alone")
    ax.set_title("Who decides contested votes?", loc="left", fontsize=9)
    return _save(fig, path)


# appendix figure: robustness, signed Louvain, PCY candidates, placebo
def verification(robust, signed_vs_pos, pcy, fac_summary, path=None):
    fig, ((a, b), (c, d)) = plt.subplots(2, 2, figsize=(7.4, 5.6))
    rng = np.random.default_rng(0)
    for i, col in enumerate(["group", "party", "country"]):
        y = robust[f"AMI_{col}"].to_numpy()
        a.scatter(i + rng.uniform(-0.15, 0.15, len(y)), y, s=12, color=LABEL_COLOURS[col], alpha=0.8)
    a.set_xticks(range(3), [LABEL_NAMES[c] for c in ["group", "party", "country"]], fontsize=7.5)
    a.set_ylim(0, 1)
    a.set_ylabel("AMI (0 = chance)")
    a.set_title(f"A. Robustness: {len(robust)} runs (k, with/without NI)", loc="left", fontsize=8.5)

    # one point per term and split
    w = signed_vs_pos.pivot_table(index=["term", "split"], columns="method", values="heldout_contrast")
    b.scatter(w["positive edges only"], w["signed, matched size"], s=16, color="#257de0")
    lo, hi = w.min().min() - 0.02, w.max().max() + 0.02
    b.plot([lo, hi], [lo, hi], color=AXIS, lw=0.8, ls="--")
    b.set_xlim(lo, hi)
    b.set_ylim(lo, hi)
    b.set_xlabel("Positive-only Louvain")
    b.set_ylabel("Signed Louvain (equal size)")
    b.set_title("B. Fit on unseen votes (within - between)", loc="left", fontsize=8.5)

    p = pcy.assign(kind=np.where(pcy.baskets.str.startswith("FOR"), "dense (FOR)", "sparse (rebels)"))
    m = p.groupby(["kind", "algorithm"]).false_candidates.mean().unstack()
    algos = ["A-priori", "PCY", "multistage PCY"]
    shades = ["#b9d3f2", "#5797e4", "#257de0"]
    x = np.arange(len(m))
    for j, (al, sh) in enumerate(zip(algos, shades)):
        # clip at 1 so zero still shows on the log scale
        c.bar(x + (j - 1) * 0.26, m[al].clip(lower=1), 0.26, color=sh, label=al)
    c.set_yscale("log")
    c.set_xticks(x, m.index, fontsize=7.5)
    c.set_ylabel("False candidate pairs (mean)")
    c.legend(fontsize=6.5)
    c.set_title("C. Same itemsets, fewer false candidates", loc="left", fontsize=8.5)

    xt = np.arange(len(fac_summary))
    d.bar(xt - 0.2, fac_summary.share_breakaways_decisive, 0.4, color="#257de0", label="real breakaways")
    d.bar(xt + 0.2, fac_summary.share_decisive_placebo, 0.4, color="#c2c2c2", label="placebo (random vote)")
    d.set_xticks(xt, [TERM_NAMES[t] for t in fac_summary.term], fontsize=7)
    d.set_ylabel("Share that flips the result")
    d.legend(fontsize=6.5)
    d.set_title("D. Decisive breakaways vs placebo", loc="left", fontsize=8.5)
    return _save(fig, path)
