"""
analysis.py - İstatistikler ve grafikler (Fatma'nın bölümü).
Girdi : results/results.csv, results/ablation.csv, results/scalability.csv,
        results/training_history.csv, results/learned_weights.json
Çıktı : results/summary_stats.csv (95% güven aralıklarıyla), results/statistical_tests.csv,
        results/ablation_summary.csv, results/cost_summary.csv, results/scalability_summary.csv,
        results/plots/*.png

Not: Çözülemeyen (limitte kalan) çalıştırmalar için "düğüm" değeri node_limit
olarak cezalandırılır (penalized_nodes); karşılaştırmalar bu değer üzerinden yapılır.
"""
import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, "results")
PLOTS = os.path.join(RES, "plots")

METHOD_ORDER = ["BT", "BT+FC", "BT+MAC", "BT+MAC+MRV", "BT+MAC+MRV+DEG",
                "BT+MAC+RS", "BT+MAC+GA"]
PROBLEMS = ["nqueens", "graph_coloring", "sudoku"]
PROBLEM_TITLES = {"nqueens": "N-Queens", "graph_coloring": "Graph Coloring",
                  "sudoku": "Sudoku"}

# Renkler: dataviz referans paleti (açık tema)
BASE = "#9c9c9c"      # sabit yöntemler (nötr)
GA_C = "#257de0"      # slot 1 - mavi
RS_C = "#f47230"      # slot 2 - turuncu
TEXT = "#191919"
TEXT2 = "#666666"
GRID = "#e5e5e5"

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": GRID, "axes.labelcolor": TEXT2,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.titlecolor": TEXT,
    "axes.spines.top": False, "axes.spines.right": False,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.8,
    "axes.axisbelow": True, "figure.dpi": 150, "savefig.bbox": "tight",
})


SHORT = {"BT": "BT", "BT+FC": "FC", "BT+MAC": "MAC", "BT+MAC+MRV": "MRV",
         "BT+MAC+MRV+DEG": "MRV\n+Deg", "BT+MAC+RS": "RS", "BT+MAC+GA": "GA"}


def color_for(method):
    return GA_C if method.endswith("GA") else RS_C if method.endswith("RS") else BASE


def load():
    df = pd.read_csv(os.path.join(RES, "results.csv"))
    with open(os.path.join(RES, "learned_weights.json")) as f:
        limit = json.load(f)["config"]["test_node_limit"]
    df["penalized_nodes"] = np.where(df["solved"], df["nodes"], limit)
    return df, limit


# ---------------------------------------------------------------
# Özet tablo
# ---------------------------------------------------------------
def boot_ci(x, n_boot=10_000, seed=0):
    """Ortalama için %95 bootstrap güven aralığı (yüzdelik yöntem)."""
    x = np.asarray(x, float)
    if len(x) < 2 or np.all(x == x[0]):
        return (float(x.mean()), float(x.mean()))
    rng = np.random.default_rng(seed)
    means = rng.choice(x, size=(n_boot, len(x)), replace=True).mean(axis=1)
    return tuple(np.percentile(means, [2.5, 97.5]).round(1))


def t_ci(x):
    """Ortalama için %95 t-güven aralığı (seed düzeyindeki ortalamalar için)."""
    x = np.asarray(x, float)
    if len(x) < 2:
        return (np.nan, np.nan)
    h = stats.t.ppf(0.975, len(x) - 1) * x.std(ddof=1) / np.sqrt(len(x))
    return (round(x.mean() - h, 1), round(x.mean() + h, 1))


def summary(df):
    rows = []
    for (p, m), g in df.groupby(["problem", "method"]):
        lo, hi = boot_ci(g["penalized_nodes"])
        if g["seed"].nunique() > 1:      # öğrenilen yöntem: seed'ler arası değişkenlik
            seed_means = g.groupby("seed")["penalized_nodes"].mean()
            slo, shi = t_ci(seed_means)
            seed_sd = round(seed_means.std(ddof=1), 1)
        else:
            slo = shi = seed_sd = np.nan
        rows.append({
            "problem": p, "method": m, "runs": len(g),
            "solve_rate_%": round(100 * g["solved"].mean(), 1),
            "nodes_mean": round(g["penalized_nodes"].mean(), 1),
            "nodes_ci95_low": lo, "nodes_ci95_high": hi,
            "seed_sd": seed_sd, "seed_ci95_low": slo, "seed_ci95_high": shi,
            "nodes_median": g["penalized_nodes"].median(),
            "nodes_std": round(g["penalized_nodes"].std(ddof=1), 1) if len(g) > 1 else 0.0,
            "backtracks_mean": round(g["backtracks"].mean(), 1),
            "checks_mean": round(g["checks"].mean(), 0),
            "time_mean_sec": round(g["time_sec"].mean(), 4),
        })
    out = pd.DataFrame(rows)
    out["method"] = pd.Categorical(out["method"], METHOD_ORDER, ordered=True)
    out["problem"] = pd.Categorical(out["problem"], PROBLEMS, ordered=True)
    return out.sort_values(["problem", "method"])


# ---------------------------------------------------------------
# İstatistiksel testler
# ---------------------------------------------------------------
def wilcoxon_row(name, a, b, level):
    a, b = np.asarray(a, float), np.asarray(b, float)
    d = a - b
    wins, losses, ties = int((d < 0).sum()), int((d > 0).sum()), int((d == 0).sum())
    if np.all(d == 0):
        stat, p = np.nan, 1.0
    else:
        res = stats.wilcoxon(a, b, zero_method="zsplit")
        stat, p = res.statistic, res.pvalue
    return {"comparison": name, "paired_by": level, "n_pairs": len(d),
            "median_A": np.median(a), "median_B": np.median(b),
            "A_better": wins, "B_better": losses, "ties": ties,
            "W": stat, "p_value": p, "significant_0.05": bool(p < 0.05)}


def tests(df):
    out = []
    # (1) GA vs RS: aynı bütçe, (örnek, seed) eşleştirmeli
    g = df[df.method == "BT+MAC+GA"].set_index(["instance", "seed"])["penalized_nodes"]
    r = df[df.method == "BT+MAC+RS"].set_index(["instance", "seed"])["penalized_nodes"]
    idx = g.index.intersection(r.index)
    out.append(wilcoxon_row("A=BT+MAC+GA vs B=BT+MAC+RS", g[idx], r[idx], "instance x seed"))

    # (2) Örnek düzeyinde: öğrenilen yöntemler seed'ler üzerinden ortalanır
    inst = df.groupby(["instance", "method"])["penalized_nodes"].mean().unstack()
    pairs = [("BT+MAC+GA", "BT+MAC+MRV"), ("BT+MAC+GA", "BT+MAC+MRV+DEG"),
             ("BT+MAC+RS", "BT+MAC+MRV"), ("BT+MAC+MRV", "BT+MAC"),
             ("BT+MAC", "BT+FC"), ("BT+FC", "BT")]
    for a, b in pairs:
        out.append(wilcoxon_row(f"A={a} vs B={b}", inst[a], inst[b], "instance"))

    # (3) Friedman: tüm yöntemler, örnekler blok olarak
    cols = [m for m in METHOD_ORDER if m in inst.columns]
    fr = stats.friedmanchisquare(*[inst[c] for c in cols])
    ranks = inst[cols].rank(axis=1).mean().round(2).to_dict()
    out.append({"comparison": "Friedman (all methods)", "paired_by": "instance",
                "n_pairs": len(inst), "W": fr.statistic, "p_value": fr.pvalue,
                "significant_0.05": bool(fr.pvalue < 0.05),
                "median_A": np.nan, "median_B": np.nan, "A_better": np.nan,
                "B_better": np.nan, "ties": np.nan})
    rank_df = pd.DataFrame({"method": list(ranks), "mean_rank": list(ranks.values())})
    return pd.DataFrame(out), rank_df.sort_values("mean_rank")


# ---------------------------------------------------------------
# Grafikler
# ---------------------------------------------------------------
def _bar_labels(ax, bars, fmt):
    for b in bars:
        ax.annotate(fmt(b.get_height()), (b.get_x() + b.get_width() / 2, b.get_height()),
                    ha="center", va="bottom", fontsize=8, color=TEXT2,
                    xytext=(0, 2), textcoords="offset points")


def plot_metric(summ, col, fname, ylabel, log=False, fmt=lambda v: f"{v:.0f}"):
    fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), sharey=log)
    for ax, p in zip(axes, PROBLEMS):
        s = summ[summ.problem == p]
        ms = [str(m) for m in s["method"]]
        bars = ax.bar(range(len(ms)), s[col], width=0.66,
                      color=[color_for(m) for m in ms], edgecolor="white", linewidth=2)
        _bar_labels(ax, bars, fmt)
        ax.set_xticks(range(len(ms)))
        ax.set_xticklabels([SHORT.get(m, m) for m in ms], fontsize=9)
        ax.set_title(PROBLEM_TITLES[p], fontsize=11, loc="left")
        ax.grid(axis="x", visible=False)
        if log:
            ax.set_yscale("log")
    axes[0].set_ylabel(ylabel)
    fig.text(0.01, -0.09, "BT = backtracking, FC = forward checking, MAC = AC-3; MRV, MRV+Deg, RS and GA all run with MAC. "
             "Gray: fixed heuristics · Blue: GA-learned weights · Orange: random-search weights.\n"
             "Mean over test instances (GA/RS also over 10 seeds). Unsolved runs counted at the node limit.", fontsize=8, color=TEXT2)
    fig.savefig(os.path.join(PLOTS, fname))
    plt.close(fig)


def plot_convergence(hist_path):
    h = pd.read_csv(hist_path)
    fig, ax = plt.subplots(figsize=(7, 4.2))
    for m, c, label, dy in [("GA", GA_C, "Genetic Algorithm", 7), ("RS", RS_C, "Random Search", -7)]:
        g = h[h.method == m]
        if g.empty:
            continue
        piv = g.pivot_table(index="evaluations", columns="seed", values="best_fitness")
        mean, lo, hi = piv.mean(axis=1), piv.min(axis=1), piv.max(axis=1)
        ax.fill_between(piv.index, lo, hi, color=c, alpha=0.15, linewidth=0)
        ax.plot(piv.index, mean, color=c, linewidth=2, marker="o", markersize=5)
        ax.annotate(label, (piv.index[-1], mean.iloc[-1]), xytext=(8, dy),
                    textcoords="offset points", va="center", fontsize=9, color=TEXT)
    ax.set_xlabel("Fitness evaluations (same budget for both)")
    ax.set_ylabel("Best training fitness\n(avg. nodes, lower is better)")
    ax.set_title("Learning curve on training set (mean of 10 seeds, band = min–max)",
                 fontsize=11, loc="left")
    ax.margins(x=0.15)
    fig.savefig(os.path.join(PLOTS, "ga_vs_rs_convergence.png"))
    plt.close(fig)


def plot_checks_vs_nodes(df):
    """Çıkarımın bedeli: daha az düğüm ama daha çok kısıt kontrolü."""
    fig, ax = plt.subplots(figsize=(7, 4.4))
    agg = df.groupby("method")[["penalized_nodes", "checks", "time_sec"]].mean()
    agg = agg.reindex([m for m in METHOD_ORDER if m in agg.index])
    for m, row in agg.iterrows():
        ax.scatter(row["penalized_nodes"], row["checks"], s=70, color=color_for(m),
                   edgecolor="white", linewidth=2, zorder=3)
        off = {"BT+MAC+GA": (8, 8), "BT+MAC+RS": (8, -12), "BT+MAC+MRV+DEG": (10, -2)}.get(m, (7, 3))
        ax.annotate(m, (row["penalized_nodes"], row["checks"]), xytext=off,
                    textcoords="offset points", fontsize=8, color=TEXT)
    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlabel("Mean nodes (penalized, log)")
    ax.set_ylabel("Mean constraint checks (log)")
    ax.set_title("Search effort vs. inference cost (all test runs)", fontsize=11, loc="left")
    fig.savefig(os.path.join(PLOTS, "nodes_vs_checks.png"))
    plt.close(fig)


# ---------------------------------------------------------------
# Ablation
# ---------------------------------------------------------------
ABL_ORDER = ["BT+MAC+GA", "BT+MAC+GA-noNorm", "BT+MAC+GA-noDomain", "BT+MAC+GA-noDegree",
             "BT+MAC+GA-noNbr", "BT+MAC+RS", "BT+MAC+MRV", "BT+MAC+MRV+DEG",
             "BT+FC", "BT+FC+MRV", "BT+FC+GA"]
ABL_LABEL = {"BT+MAC+GA": "GA (full)", "BT+MAC+GA-noNorm": "GA, no normalization",
             "BT+MAC+GA-noDomain": "GA without domain_size",
             "BT+MAC+GA-noDegree": "GA without degree",
             "BT+MAC+GA-noNbr": "GA without neighbor_domains",
             "BT+MAC+RS": "Random search (same budget)", "BT+MAC+MRV": "MRV (no learning)",
             "BT+MAC+MRV+DEG": "MRV+Degree (no learning)",
             "BT+FC": "FC, first-unassigned", "BT+FC+MRV": "FC + MRV", "BT+FC+GA": "FC + GA weights"}


def ablation(df, limit, learned):
    abl = pd.read_csv(os.path.join(RES, "ablation.csv"))
    abl["penalized_nodes"] = np.where(abl["solved"], abl["nodes"], limit)
    allr = pd.concat([df, abl], ignore_index=True)
    allr = allr[allr.method.isin(ABL_ORDER)]
    train = pd.DataFrame(learned)
    train["method"] = "BT+MAC+" + train["method"]

    ga = allr[allr.method == "BT+MAC+GA"].set_index(["instance", "seed"])["penalized_nodes"]
    rows, tests_out = [], []
    for m in ABL_ORDER:
        g = allr[allr.method == m]
        if g.empty:
            continue
        lo, hi = boot_ci(g["penalized_nodes"])
        tr = train[train.method == m]["train_fitness"]
        rows.append({"method": m, "label": ABL_LABEL[m], "runs": len(g),
                     "solve_rate_%": round(100 * g["solved"].mean(), 1),
                     "nodes_mean": round(g["penalized_nodes"].mean(), 1),
                     "nodes_ci95_low": lo, "nodes_ci95_high": hi,
                     "checks_mean": round(g["checks"].mean(), 0),
                     "time_mean_sec": round(g["time_sec"].mean(), 4),
                     "train_fitness_mean": round(tr.mean(), 2) if len(tr) else np.nan,
                     "train_fitness_sd": round(tr.std(ddof=1), 2) if len(tr) > 1 else np.nan})
        if m != "BT+MAC+GA":
            if g["seed"].nunique() > 1:     # öğrenilen: (örnek, seed) eşleştirmeli
                other = g.set_index(["instance", "seed"])["penalized_nodes"]
                idx = ga.index.intersection(other.index)
                tests_out.append(wilcoxon_row(f"A=BT+MAC+GA vs B={m}", ga[idx], other[idx],
                                              "instance x seed"))
            else:                            # sabit: örnek düzeyinde, GA seed ortalaması
                gi = ga.groupby(level=0).mean()
                other = g.set_index("instance")["penalized_nodes"]
                idx = gi.index.intersection(other.index)
                tests_out.append(wilcoxon_row(f"A=BT+MAC+GA vs B={m}", gi[idx], other[idx],
                                              "instance"))
    fc = allr[allr.method == "BT+FC+GA"].groupby("instance")["penalized_nodes"].mean()
    fcm = allr[allr.method == "BT+FC+MRV"].set_index("instance")["penalized_nodes"]
    idx = fc.index.intersection(fcm.index)
    tests_out.append(wilcoxon_row("A=BT+FC+GA vs B=BT+FC+MRV", fc[idx], fcm[idx], "instance"))
    return pd.DataFrame(rows), pd.DataFrame(tests_out)


def plot_ablation(abl_sum):
    a = abl_sum.iloc[::-1]
    fig, ax = plt.subplots(figsize=(8, 5))
    y = np.arange(len(a))
    cols = [GA_C if m == "BT+MAC+GA" else RS_C if m == "BT+MAC+RS" else
            "#8fb8ec" if m.startswith("BT+MAC+GA") or m == "BT+FC+GA" else BASE
            for m in a["method"]]
    ax.barh(y, a["nodes_mean"], color=cols, height=0.62, edgecolor="white", linewidth=2)
    err = [a["nodes_mean"] - a["nodes_ci95_low"], a["nodes_ci95_high"] - a["nodes_mean"]]
    ax.errorbar(a["nodes_mean"], y, xerr=err, fmt="none", ecolor=TEXT2, elinewidth=1,
                capsize=3)
    for yi, (v, hi) in enumerate(zip(a["nodes_mean"], a["nodes_ci95_high"])):
        ax.annotate(f"{v:,.0f}", (hi, yi), xytext=(5, 0), textcoords="offset points",
                    va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y)
    ax.set_yticklabels(a["label"], fontsize=9)
    ax.set_xscale("log")
    ax.set_xlabel("Mean nodes over all test runs (log scale, whiskers = 95% bootstrap CI)")
    ax.set_title("Ablation: what each part of the learned heuristic contributes",
                 fontsize=11, loc="left")
    ax.grid(axis="y", visible=False)
    fig.text(0.01, -0.03, "Dark blue: full GA · light blue: GA variants (one part removed or "
             "changed) · orange: random search · gray: fixed heuristics. Learned methods: "
             "150 runs (15 instances × 10 seeds); fixed: 15 runs.", fontsize=8, color=TEXT2)
    fig.savefig(os.path.join(PLOTS, "ablation.png"))
    plt.close(fig)


# ---------------------------------------------------------------
# Hesaplama maliyeti (eğitim ve çıkarım ayrı)
# ---------------------------------------------------------------
def cost(df, learned):
    tr = pd.DataFrame(learned)
    train = tr.groupby("method").agg(train_runs=("seed", "count"),
                                     evaluations=("evaluations", "first"),
                                     train_time_mean_sec=("train_time_sec", "mean"),
                                     train_time_sd_sec=("train_time_sec", "std")).round(1)
    train.index = "BT+MAC+" + train.index
    inf = df.groupby("method").agg(test_runs=("time_sec", "count"),
                                   time_per_instance_mean_sec=("time_sec", "mean"),
                                   total_nodes=("nodes", "sum"),
                                   total_time=("time_sec", "sum"))
    inf["time_per_node_ms"] = (1000 * inf["total_time"] / inf["total_nodes"]).round(3)
    inf["time_per_instance_mean_sec"] = inf["time_per_instance_mean_sec"].round(4)
    out = inf.drop(columns=["total_nodes", "total_time"]).join(train, how="left")
    out = out.reindex([m for m in METHOD_ORDER if m in out.index])
    out.index.name = "method"
    return out.reset_index()


# ---------------------------------------------------------------
# Ölçeklenebilirlik
# ---------------------------------------------------------------
SCALE_METHODS = [("BT+MAC+GA", "GA", "#257de0"), ("BT+MAC+RS", "Random search", "#f47230"),
                 ("BT+MAC+MRV", "MRV", "#00b894"), ("BT+MAC+MRV+DEG", "MRV+Degree", "#f2a600"),
                 ("BT+MAC", "MAC", "#ee7fac"), ("BT+FC", "FC", "#008a17")]
SIZE_LABEL = {"nqueens": "n (board size)", "graph_coloring": "nodes (3 colors)",
              "sudoku": "empty cells"}


def scalability(limit):
    path = os.path.join(RES, "scalability.csv")
    if not os.path.exists(path):
        return None
    sc = pd.read_csv(path)
    sc["penalized_nodes"] = np.where(sc["solved"], sc["nodes"], limit)
    summ = (sc.groupby(["problem", "size", "method"])
              .agg(runs=("solved", "size"), solve_rate=("solved", "mean"),
                   nodes_median=("penalized_nodes", "median"),
                   nodes_mean=("penalized_nodes", "mean"),
                   time_median_sec=("time_sec", "median"))
              .reset_index())
    summ["solve_rate"] = (100 * summ["solve_rate"]).round(1)
    summ.to_csv(os.path.join(RES, "scalability_summary.csv"), index=False)

    for metric, fname, ylab in [("nodes_median", "scalability_nodes.png", "Median nodes (log)"),
                                ("time_median_sec", "scalability_time.png",
                                 "Median time, s (log)")]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2))
        for ax, p in zip(axes, PROBLEMS):
            s = summ[summ.problem == p]
            for m, lab, c in SCALE_METHODS:
                t = s[s.method == m].sort_values("size")
                if t.empty:
                    continue
                ax.plot(t["size"], t[metric], color=c, linewidth=2, marker="o",
                        markersize=5, label=lab, markeredgecolor="white", markeredgewidth=1)
            if metric == "nodes_median":
                ax.axhline(limit, color=TEXT2, linewidth=1, linestyle="--")
                ax.annotate("node limit", (s["size"].max(), limit), xytext=(0, -11),
                            textcoords="offset points", fontsize=8, color=TEXT2, ha="right")
            ax.set_yscale("log")
            ax.set_title(PROBLEM_TITLES[p], fontsize=11, loc="left")
            ax.set_xlabel(SIZE_LABEL[p])
        axes[0].set_ylabel(ylab)
        h, l = axes[0].get_legend_handles_labels()
        fig.legend(h, l, frameon=False, fontsize=9, loc="lower center", ncol=6,
                   bbox_to_anchor=(0.5, -0.07))
        fig.text(0.01, -0.13, "Weights learned on small training instances are applied "
                 "unchanged to larger ones. GA and random search: median over 10 seeds "
                 "and the instances of each size; fixed heuristics: median over instances.\n"
                 "Where lines overlap the methods needed the same number of nodes "
                 "(e.g. all four MRV-based selectors on N-Queens).", fontsize=8, color=TEXT2)
        fig.savefig(os.path.join(PLOTS, fname))
        plt.close(fig)
    return summ


def main():
    os.makedirs(PLOTS, exist_ok=True)
    df, limit = load()
    summ = summary(df)
    summ.to_csv(os.path.join(RES, "summary_stats.csv"), index=False)
    t, ranks = tests(df)
    t.to_csv(os.path.join(RES, "statistical_tests.csv"), index=False)
    ranks.to_csv(os.path.join(RES, "friedman_mean_ranks.csv"), index=False)

    plot_metric(summ, "solve_rate_%", "solve_rate.png", "Solve rate (%)",
                fmt=lambda v: f"{v:.0f}%")
    plot_metric(summ, "nodes_mean", "mean_nodes.png", "Mean nodes (log scale)", log=True)
    plot_metric(summ, "time_mean_sec", "mean_time.png", "Mean time (s, log scale)", log=True,
                fmt=lambda v: f"{v:.3f}")
    plot_convergence(os.path.join(RES, "training_history.csv"))
    plot_checks_vs_nodes(df)

    with open(os.path.join(RES, "learned_weights.json")) as f:
        learned = json.load(f)["runs"]
    if os.path.exists(os.path.join(RES, "ablation.csv")):
        abl_sum, abl_tests = ablation(df, limit, learned)
        abl_sum.to_csv(os.path.join(RES, "ablation_summary.csv"), index=False)
        abl_tests.to_csv(os.path.join(RES, "ablation_tests.csv"), index=False)
        plot_ablation(abl_sum)
        print(abl_sum.to_string(index=False))
        print(abl_tests.to_string(index=False))
    c = cost(df, learned)
    c.to_csv(os.path.join(RES, "cost_summary.csv"), index=False)
    print(c.to_string(index=False))
    sc = scalability(limit)
    if sc is not None:
        print(sc.to_string(index=False))

    pd.set_option("display.width", 200)
    print(summ.to_string(index=False))
    print(t.to_string(index=False))
    print(ranks.to_string(index=False))


if __name__ == "__main__":
    main()
