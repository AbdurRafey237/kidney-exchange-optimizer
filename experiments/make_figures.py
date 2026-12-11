"""Turn results/*.csv into figures (PDF for the report, PNG for slides) and results/summary.json."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results"
FIG = ROOT / "figures"
FIG.mkdir(exist_ok=True)

# ----------------------------------------------------------------- palette (validated, see report appendix)
CRIMSON, BLUE, AMBER, TEAL, VIOLET = "#c8233f", "#2f62c9", "#e09a00", "#009a8c", "#8e4fd0"
GRAY, INK, MUTED, GRID = "#80868b", "#1b1f2a", "#5f6368", "#e8eaed"
METHOD_COLOR = {"price-and-fix": CRIMSON, "greedy+LS": BLUE, "greedy": AMBER, "online-greedy": TEAL,
                "matching L=2": VIOLET, "CF (all columns)": GRAY, "cycle-cover UB": GRAY}
METHOD_LABEL = {"price-and-fix": "Price-and-fix (exact, ours)", "greedy+LS": "Greedy + local search",
                "greedy": "Scarcity greedy", "online-greedy": "Online greedy (no enumeration)",
                "matching L=2": "Edmonds matching (2-way only)", "CF (all columns)": "Full cycle formulation in HiGHS",
                "cycle-cover UB": "Cycle-cover bound"}
POP_COLOR = {"US": BLUE, "PK-unrelated": AMBER, "PK": CRIMSON}
POP_LABEL = {"US": "US model (Saidman / PrefLib)", "PK-unrelated": "Pakistan ABO, unrelated donors",
             "PK": "Pakistan ABO, related donors (legal)"}

MODE = "report"


def style(mode="report"):
    global MODE
    MODE = mode
    base = 9 if mode == "report" else 16
    mpl.rcParams.update({
        "font.family": "Carlito", "font.size": base, "axes.titlesize": base + 1, "axes.labelsize": base,
        "xtick.labelsize": base - 0.5, "ytick.labelsize": base - 0.5, "legend.fontsize": base - 0.5,
        "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": "#b0b4b9",
        "axes.linewidth": 0.8, "xtick.color": MUTED, "ytick.color": MUTED, "axes.labelcolor": INK,
        "text.color": INK, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.7, "axes.axisbelow": True,
        "legend.frameon": False, "lines.linewidth": 2.0 if mode == "report" else 3.0,
        "lines.markersize": 5 if mode == "report" else 9, "pdf.fonttype": 42, "savefig.bbox": "tight",
        "savefig.pad_inches": 0.04, "axes.titleweight": "semibold", "axes.titlelocation": "left",
        "axes.facecolor": "white", "figure.facecolor": "white", "savefig.facecolor": "white",
        "xtick.major.size": 3, "ytick.major.size": 3,
    })


def size(w_report, h_report, w_slide=None, h_slide=None):
    if MODE == "report":
        return (w_report, h_report)
    return (w_slide or 11.5, h_slide or 5.6)


def save(fig, name):
    if MODE == "report":
        fig.savefig(FIG / f"{name}.pdf")
    else:
        fig.savefig(FIG / f"slide_{name}.png", dpi=200, transparent=False)
    plt.close(fig)


def end_label(ax, x, y, text, color, dy=0, dx_pts=6, weight="regular"):
    ax.annotate(text, (x, y), xytext=(dx_pts, dy), textcoords="offset points", va="center", ha="left",
                color=INK, fontsize=mpl.rcParams["font.size"] - 0.5, fontweight=weight)
    ax.plot([], [])


def load(name):
    p = RES / name
    return pd.read_csv(p) if p.exists() else None


SUMMARY: dict = {}


# ----------------------------------------------------------------- E1 runtime
def fig_runtime():
    d = load("e1_scaling.csv")
    if d is None:
        return
    cf = load("e10_cfdirect.csv")
    fig, ax = plt.subplots(figsize=size(6.3, 3.3, 11.8, 5.9))
    order = ["online-greedy", "matching L=2", "greedy", "greedy+LS", "price-and-fix"]
    med = d.groupby(["method", "pairs"])["runtime"].median().unstack(0)
    lo = d.groupby(["method", "pairs"])["runtime"].min().unstack(0)
    hi = d.groupby(["method", "pairs"])["runtime"].max().unstack(0)
    offsets = {"price-and-fix": 6, "greedy+LS": 0, "greedy": -7, "online-greedy": 0, "matching L=2": 0}
    for m in order:
        if m not in med:
            continue
        s = med[m].dropna()
        ax.plot(s.index, s.values, marker="o", color=METHOD_COLOR[m], label=METHOD_LABEL[m],
                zorder=3 if m == "price-and-fix" else 2)
        if m == "price-and-fix":
            ax.fill_between(s.index, lo[m].dropna().values, hi[m].dropna().values, color=CRIMSON, alpha=0.12, lw=0)
    if cf is not None and len(cf):
        c = cf.groupby("n")["cf_time"].median()
        ax.plot(c.index, c.values, marker="s", color=GRAY, ls="--", label=METHOD_LABEL["CF (all columns)"])
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xticks(sorted(d.pairs.unique()))
    ax.set_xticklabels([str(x) for x in sorted(d.pairs.unique())])
    ax.set_xlabel("Pool size (incompatible pairs), PrefLib 00036")
    ax.set_ylabel("Wall-clock time (s), median")
    ax.yaxis.set_major_formatter(mpl.ticker.FuncFormatter(lambda v, _: f"{v:g}"))
    ax.legend(loc="upper left", ncol=1)
    ax.set_title("Runtime: exact optimum in seconds, not minutes")
    save(fig, "runtime")
    SUMMARY["runtime_median"] = {m: {int(k): float(v) for k, v in med[m].dropna().items()} for m in med}
    SUMMARY["runtime_max"] = {m: {int(k): float(v) for k, v in hi[m].dropna().items()} for m in hi}


# ----------------------------------------------------------------- E1 quality
def fig_quality():
    d = load("e1_scaling.csv")
    if d is None:
        return
    opt = d[d.method == "price-and-fix"].set_index("instance")["transplants"]
    d = d[d.instance.isin(opt.index)].copy()
    d["ratio"] = 100 * d.transplants / d.instance.map(opt)
    fig, ax = plt.subplots(figsize=size(6.3, 3.4, 11.8, 6.2))
    g = d.groupby(["method", "pairs"])["ratio"].mean().unstack(0)
    for m in ["cycle-cover UB", "greedy+LS", "greedy", "online-greedy", "matching L=2"]:
        if m not in g:
            continue
        s = g[m].dropna()
        kw = dict(ls=":", marker="^") if m == "cycle-cover UB" else dict(marker="o")
        ax.plot(s.index, s.values, color=METHOD_COLOR[m], label=METHOD_LABEL[m] if m != "cycle-cover UB"
                else "Cycle-cover bound (polynomial, L = ∞)", **kw)
    ax.axhline(100, color=CRIMSON, lw=1.4, zorder=1, label="Proven optimum (price-and-fix)")
    ax.set_xscale("log", base=2)
    xt = sorted(d.pairs.unique())
    ax.set_xticks(xt)
    ax.set_xticklabels([str(x) for x in xt])
    ax.set_ylim(70, 106)
    ax.set_xlabel("Pool size (incompatible pairs)")
    ax.set_ylabel("Transplants, % of optimum")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=3, fontsize=mpl.rcParams["font.size"] - 1)
    ax.set_title("Solution quality relative to the proven optimum")
    save(fig, "quality")
    SUMMARY["quality_pct"] = {m: {int(k): float(v) for k, v in g[m].dropna().items()} for m in g}


# ----------------------------------------------------------------- E1 cycles vs n (theory vs measurement)
def fig_cycles():
    d = load("e1_scaling.csv")
    if d is None:
        return
    inst = d.drop_duplicates("instance")
    fig, axes = plt.subplots(1, 2, figsize=size(6.3, 2.7, 11.8, 5.2))
    ax = axes[0]
    for col, color, lab in (("cycles3", CRIMSON, "3-cycles"), ("cycles2", BLUE, "2-cycles")):
        g = inst.groupby("pairs")[col].median()
        ax.plot(g.index, g.values, marker="o", color=color, label=lab)
        sel = g[g.index >= 128]
        k, b = np.polyfit(np.log(sel.index), np.log(sel.values), 1)
        SUMMARY[f"exponent_{col}"] = float(k)
        xm = 512
        ax.annotate(f"slope {k:.2f}", (xm, g.loc[xm]), xytext=(8, -10), textcoords="offset points", color=INK,
                    fontsize=mpl.rcParams["font.size"] - 1, ha="left")
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Pairs n")
    ax.set_ylabel("Cycles enumerated")
    ax.set_title("Cycles to enumerate (dense pools)")
    ax.legend(loc="upper left")
    ax = axes[1]
    g = inst.groupby("pairs")["t_enum"].median()
    ax.plot(g.index, g.values, marker="o", color=CRIMSON, label="Enumeration time")
    sel = g[g.index >= 256]
    k, b = np.polyfit(np.log(sel.index), np.log(sel.values), 1)
    SUMMARY["exponent_t_enum"] = float(k)
    pf = d[d.method == "price-and-fix"].groupby("pairs")["runtime"].median()
    ax.plot(pf.index, pf.values, marker="o", color=BLUE, label="Whole exact solve")
    sel2 = pf[pf.index >= 256]
    k2, _ = np.polyfit(np.log(sel2.index), np.log(sel2.values), 1)
    SUMMARY["exponent_exact"] = float(k2)
    ax.annotate(f"slope {k:.2f}", (512, g.loc[512]), xytext=(8, -10), textcoords="offset points",
                fontsize=mpl.rcParams["font.size"] - 1)
    ax.annotate(f"slope {k2:.2f}", (512, pf.loc[512]), xytext=(-8, 8), textcoords="offset points", ha="right",
                fontsize=mpl.rcParams["font.size"] - 1)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("Pairs n")
    ax.set_ylabel("Seconds (median)")
    ax.set_title("Measured scaling (fit on n ≥ 256)")
    ax.legend(loc="upper left")
    fig.tight_layout(w_pad=2)
    save(fig, "cycles")


# ----------------------------------------------------------------- E2 caps
def fig_caps():
    d = load("e2_caps.csv")
    if d is None:
        return
    c = d[d.kind == "cycles"]
    fig, axes = plt.subplots(1, 3, figsize=size(6.3, 2.5, 12.5, 4.8))
    colors = {50: TEAL, 100: BLUE, 200: CRIMSON}
    ax = axes[0]
    for n, g in c.groupby("n"):
        s = g.groupby("L")["rate"].mean() * 100
        ax.plot(s.index, s.values, marker="o", color=colors[n], label=f"n = {n}")
    ax.set_xlabel("Max cycle length L")
    ax.set_ylabel("Pairs transplanted (%)")
    ax.set_title("Benefit of longer cycles")
    ax.set_xticks([2, 3, 4, 5])
    ax.legend(loc="lower right")
    ax = axes[1]
    for n, g in c.groupby("n"):
        s = g.groupby("L")["n_cycles"].mean()
        ax.plot(s.index, s.values, marker="o", color=colors[n], label=f"n = {n}")
    ax.set_yscale("log")
    ax.set_xlabel("Max cycle length L")
    ax.set_ylabel("Cycles to consider")
    ax.set_title("Cost of longer cycles")
    ax.set_xticks([2, 3, 4, 5])
    ax = axes[2]
    k = d[d.kind == "chains"]
    for n, g in k.groupby("n"):
        s = g.groupby("K")["rate"].mean() * 100
        ax.plot(s.index, s.values, marker="o", color=colors[n], label=f"n = {n}")
    ax.set_xlabel("Max chain length K (5% altruists)")
    ax.set_ylabel("Pairs transplanted (%)")
    ax.set_title("Altruist chains")
    fig.tight_layout(w_pad=1.6)
    save(fig, "caps")
    SUMMARY["caps_rate"] = {int(n): {int(L): float(v) for L, v in g.groupby("L")["rate"].mean().items()}
                            for n, g in c.groupby("n")}
    SUMMARY["caps_cycles"] = {int(n): {int(L): float(v) for L, v in g.groupby("L")["n_cycles"].mean().items()}
                              for n, g in c.groupby("n")}
    SUMMARY["caps_runtime"] = {int(n): {int(L): float(v) for L, v in g.groupby("L")["runtime"].mean().items()}
                               for n, g in c.groupby("n")}
    SUMMARY["chains_rate"] = {int(n): {int(K): float(v) for K, v in g.groupby("K")["rate"].mean().items()}
                              for n, g in k.groupby("n")}
    SUMMARY["chains_runtime"] = {int(n): {int(K): float(v) for K, v in g.groupby("K")["runtime"].mean().items()}
                                 for n, g in k.groupby("n")}


# ----------------------------------------------------------------- E3 population
def fig_population():
    d = load("e3_population.csv")
    if d is None:
        return
    pops = ["US", "PK-unrelated", "PK"]
    fig, axes = plt.subplots(1, 2, figsize=size(6.3, 3.6, 12.5, 6.0), gridspec_kw={"width_ratios": [1.05, 1]})
    ax = axes[0]
    n_sel = 200 if 200 in d.n.values else d.n.max()
    sub = d[(d.n == n_sel)]
    scen = ["L=2", "L=3", "L=3 + 5% NDD chains"]
    x = np.arange(len(scen))
    wbar = 0.26
    for i, p in enumerate(pops):
        vals = [sub[(sub["pop"] == p) & (sub.scenario == s)]["rate"].mean() * 100 for s in scen]
        bars = ax.bar(x + (i - 1) * wbar, vals, wbar - 0.03, color=POP_COLOR[p], label=POP_LABEL[p])
        for b, v in zip(bars, vals):
            ax.annotate(f"{v:.0f}", (b.get_x() + b.get_width() / 2, v), xytext=(0, 2), textcoords="offset points",
                        ha="center", va="bottom", fontsize=mpl.rcParams["font.size"] - 1.5, color=INK)
    ax.set_xticks(x)
    ax.set_xticklabels(["2-way\nonly", "2- & 3-way\ncycles", "+ altruist\nchains"])
    ax.set_ylabel(f"Pool pairs transplanted (%), n = {n_sel}")
    ax.set_title("Exchange match rate")
    ax.set_ylim(0, 85)
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.2), ncol=1, fontsize=mpl.rcParams["font.size"] - 1.5)
    ax.grid(axis="x", visible=False)
    ax = axes[1]
    # share of ALL patients with a willing donor who get a kidney: direct + via exchange
    s3 = d[(d.n == n_sel) & (d.scenario == "L=3 + 5% NDD chains")]
    direct = s3.groupby("pop")["direct_compatible"].mean() * 100
    rate = s3.groupby("pop")["rate"].mean()
    via = (100 - direct) * rate
    y = np.arange(len(pops))
    ax.barh(y, [direct[p] for p in pops], color="#c9ccd1", height=0.55, label="Donor already compatible")
    ax.barh(y, [via[p] for p in pops], left=[direct[p] for p in pops], color=[POP_COLOR[p] for p in pops],
            height=0.55)
    for i, p in enumerate(pops):
        ax.annotate(f"{direct[p]:.0f}% direct", (direct[p] / 2, i), ha="center", va="center", color=INK,
                    fontsize=mpl.rcParams["font.size"] - 1.5)
    for i, p in enumerate(pops):
        ax.annotate(f"{direct[p] + via[p]:.0f}%", (direct[p] + via[p], i), xytext=(4, 0), textcoords="offset points",
                    va="center", fontsize=mpl.rcParams["font.size"] - 0.5, fontweight="semibold")
    ax.set_yticks(y)
    ax.set_yticklabels(["US model", "PK, unrelated", "PK, related"])
    ax.invert_yaxis()
    ax.set_xlim(0, 100)
    ax.set_xlabel("Patients with a willing donor (%)")
    ax.set_title("Who gets a kidney, overall")
    ax.text(0.0, -0.3, "Grey: the donor is already compatible.\nColour: transplanted through the exchange.",
            transform=ax.transAxes, fontsize=mpl.rcParams["font.size"] - 1.5, color=MUTED, va="top")
    ax.grid(axis="y", visible=False)
    fig.tight_layout(w_pad=1.5)
    save(fig, "population")
    tab = d.groupby(["n", "pop", "scenario"])[["rate", "direct_compatible", "density", "abo_incompat"]].mean()
    SUMMARY["population"] = {f"{n}|{p}|{s}": {k: float(v) for k, v in row.items()} for (n, p, s), row in tab.iterrows()}
    # per blood group match rates (L=3 + chains)
    bg = {}
    for p in pops:
        g = s3[s3["pop"] == p]
        bg[p] = {b: float(g[f"pat_{b}_tx"].sum() / max(1, g[f"pat_{b}_n"].sum())) for b in ("O", "A", "B", "AB")}
        bg[p]["share_O_in_pool"] = float(g["pat_O_n"].sum() / g[[f"pat_{b}_n" for b in ("O", "A", "B", "AB")]].sum().sum())
        bg[p]["hs_rate"] = float(g["hs_tx"].sum() / max(1, g["hs_n"].sum()))
        bg[p]["hs_share"] = float(g["hs_n"].sum() / (len(g) * n_sel))
    SUMMARY["population_bloodgroup"] = bg
    SUMMARY["population_overall"] = {p: {"direct": float(direct[p]), "via": float(via[p])} for p in pops}


# ----------------------------------------------------------------- E4 fairness
def fig_fairness():
    d = load("e4_fairness.csv")
    if d is None:
        return
    g = d.groupby("beta")[["transplants", "hs_tx", "hs_n"]].mean()
    base = g.loc[0]
    labels = ["∞" if b >= 1000 else f"{b:g}" for b in g.index]
    fig, ax = plt.subplots(figsize=size(3.1, 2.8, 7.2, 5.4))
    x = np.arange(len(g))
    hs = 100 * (g.hs_tx / base.hs_tx - 1)
    tot = 100 * (g.transplants / base.transplants - 1)
    ax.plot(x, hs, marker="o", color=CRIMSON, label="Highly sensitised transplants")
    ax.plot(x, tot, marker="o", color=BLUE, label="All transplants")
    ax.axhline(0, color="#b0b4b9", lw=0.8)
    ax.annotate(f"+{hs.iloc[-1]:.0f}%", (x[-1], hs.iloc[-1]), xytext=(0, 6), textcoords="offset points", ha="center",
                fontsize=mpl.rcParams["font.size"] - 1)
    ax.annotate(f"{tot.iloc[-1]:.1f}%", (x[-1], tot.iloc[-1]), xytext=(0, 6), textcoords="offset points", ha="center",
                fontsize=mpl.rcParams["font.size"] - 1)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_xlabel("Fairness weight β")
    ax.set_ylabel("Change vs. β = 0 (%)")
    ax.set_ylim(min(-3, tot.min() - 2), hs.max() + 5)
    ax.set_title("The price of fairness")
    ax.legend(loc="center right", fontsize=mpl.rcParams["font.size"] - 1)
    save(fig, "fairness")
    SUMMARY["fairness"] = {float(b): {"transplants": float(r.transplants), "hs_tx": float(r.hs_tx), "hs_n": float(r.hs_n),
                                      "price_pct": float(100 * (1 - r.transplants / base.transplants)),
                                      "hs_gain_pct": float(100 * (r.hs_tx / base.hs_tx - 1))} for b, r in g.iterrows()}


# ----------------------------------------------------------------- E5 failure-aware
def fig_failure():
    d = load("e5_failure.csv")
    if d is None:
        return
    g = d.groupby(["plan", "q"])["expected"].mean().unstack(0)
    fig, ax = plt.subplots(figsize=size(3.1, 2.8, 7.2, 5.4))
    colors = {"deterministic (L=3)": BLUE, "deterministic (L=2)": VIOLET, "failure-aware (L=3)": CRIMSON}
    labels = {"deterministic (L=3)": "Max planned (L = 3)", "deterministic (L=2)": "Max planned (L = 2)",
              "failure-aware (L=3)": "Failure-aware (ours)"}
    for p in ["deterministic (L=2)", "deterministic (L=3)", "failure-aware (L=3)"]:
        if p in g:
            ax.plot(g.index * 100, g[p], marker="o", color=colors[p], label=labels[p])
    ax.set_xlabel("Probability an arc fails before surgery (%)")
    ax.set_ylabel("Expected transplants that happen")
    ax.set_title("Planning for failure")
    ax.legend(loc="upper right", fontsize=mpl.rcParams["font.size"] - 1)
    save(fig, "failure")
    SUMMARY["failure_expected"] = {p: {float(q): float(v) for q, v in g[p].items()} for p in g}
    sims = d.groupby(["plan", "q"])[["expected", "simulated"]].mean()
    SUMMARY["failure_mc_max_abs_err"] = float((sims.expected - sims.simulated).abs().max())
    comp = d.groupby(["plan", "q"])[["c2", "c3", "chains"]].mean()
    SUMMARY["failure_composition"] = {f"{p}|{q}": {k: float(v) for k, v in r.items()} for (p, q), r in comp.iterrows()}


# ----------------------------------------------------------------- E6 dynamic
def fig_dynamic():
    d = load("e6_dynamic.csv")
    if d is None:
        return
    fig, axes = plt.subplots(1, 2, figsize=size(6.3, 2.6, 12.0, 5.0))
    pol = [1, 2, 4, 13]
    names = ["Weekly", "Fortnightly", "Monthly", "Quarterly"]
    for ax, metric, title, ylab in ((axes[0], "transplanted", "More transplants with frequent runs?", "Transplants in 3 years"),
                                    (axes[1], "mean_wait", "Waiting time", "Mean weeks from entry to transplant")):
        for solver, color, lab in (("exact", CRIMSON, "Exact (price-and-fix)"), ("online-greedy", TEAL, "Online greedy")):
            s = d[d.solver == solver].groupby("policy_weeks")[metric].mean().reindex(pol)
            ax.plot(range(4), s.values, marker="o", color=color, label=lab)
        ax.set_xticks(range(4))
        ax.set_xticklabels(names)
        ax.set_title(title)
        ax.set_ylabel(ylab)
    axes[0].legend(loc="lower left")
    fig.tight_layout(w_pad=2)
    save(fig, "dynamic")
    g = d.groupby(["solver", "policy_weeks"])[["arrived", "transplanted", "left", "mean_wait", "hs_tx", "hs_arrived", "waiting_end"]].mean()
    SUMMARY["dynamic"] = {f"{s}|{p}": {k: float(v) for k, v in r.items()} for (s, p), r in g.iterrows()}


# ----------------------------------------------------------------- E9 PICEF
def fig_picef():
    d = load("e9_picef.csv")
    if d is None:
        return
    fig, ax = plt.subplots(figsize=size(3.1, 2.8, 7.2, 5.4))
    colors = {50: TEAL, 100: BLUE, 200: CRIMSON}
    for n, g in d.groupby("n"):
        a = g.groupby("K")["picef_vars"].mean()
        b = g[g.enum_chains >= 0].groupby("K")["enum_chains"].mean()
        ax.plot(a.index, a.values, marker="o", color=colors[n], label=f"PICEF, n = {n}")
        ax.plot(b.index, b.values, marker="s", ls="--", color=colors[n], alpha=0.85, label=f"enumerated, n = {n}")
    ax.set_yscale("log")
    ax.set_xticks([2, 3, 4])
    ax.set_xlabel("Max chain length K")
    ax.set_ylabel("Chain variables in the model")
    ax.set_title("Why chains are position-indexed")
    ax.legend(fontsize=mpl.rcParams["font.size"] - 1.5, ncol=1, loc="upper left", bbox_to_anchor=(1.02, 1.0))
    save(fig, "picef")
    SUMMARY["picef"] = {f"{n}|{K}": {k: float(v) for k, v in r.items()} for (n, K), r in
                        d.groupby(["n", "K"])[["picef_vars", "enum_chains", "picef_time"]].mean().iterrows()}
    if "enum_time" in d:
        SUMMARY["picef_enum_time"] = {f"{n}|{K}": float(v) for (n, K), v in d.groupby(["n", "K"])["enum_time"].mean().dropna().items()}


def tables():
    d = load("e1_scaling.csv")
    if d is not None:
        opt = d[d.method == "price-and-fix"]
        SUMMARY["e1_instances"] = int(opt.instance.nunique())
        SUMMARY["e1_optimal_all"] = bool((opt.status == "optimal").all())
        SUMMARY["e1_by_size"] = {int(n): {"instances": int(g.instance.nunique()), "density": float(g.density.mean()),
                                          "arcs": float(g.arcs.mean()), "cycles2": float(g.cycles2.mean()),
                                          "cycles3": float(g.cycles3.mean()), "opt": float(g.transplants.mean()),
                                          "opt_rate": float((g.transplants / g.pairs).mean())}
                                 for n, g in opt.groupby("pairs")}
    v = load("e7_validation.csv")
    if v is not None:
        SUMMARY["validation"] = {f"{n}|{s}": {k: float(x) for k, x in r.items()} for (n, s), r in
                                 v.groupby(["n", "source"])[["density", "outdeg", "hs", "pat_O", "rate"]].mean().iterrows()}
    c = load("e10_cfdirect.csv")
    if c is not None:
        SUMMARY["cfdirect"] = {int(n): {"pf": float(g.pf_time.median()), "cf": float(g.cf_time.median()),
                                        "cf_max": float(g.cf_time.max()), "k": int(len(g)),
                                        "same_obj": bool((g.pf_obj == g.cf_obj).all())} for n, g in c.groupby("n")}


if __name__ == "__main__":
    modes = sys.argv[1:] or ["report", "slide"]
    for mode in modes:
        style(mode)
        for f in (fig_runtime, fig_quality, fig_cycles, fig_caps, fig_population, fig_fairness, fig_failure,
                  fig_dynamic, fig_picef):
            try:
                f()
            except Exception as e:  # keep going; report which figure failed
                print("figure failed:", f.__name__, repr(e))
    tables()
    (RES / "summary.json").write_text(json.dumps(SUMMARY, indent=1, default=float))
    print("figures:", sorted(p.name for p in FIG.iterdir()))
