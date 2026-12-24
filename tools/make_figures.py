"""Draws two report figures from the saved runs: the score distributions on 2_2 and the ACER of every seed.

Output: scores_2_2.pdf and seeds_acer.pdf in work/ (and in files/ if that folder exists), plus the slide versions
work/scores_2_2_slide.png and work/seeds_acer_slide.png. Usage: python tools/make_figures.py
"""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parent))
import results_lib as R
from paired_tests import acer

HERE = Path(__file__).resolve().parents[1]


def draw(figsize, rc, outs, dpi=None):
    plt.rcParams.update(rc)
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
    bins = np.linspace(0, 1, 26)
    for ax, (mode, name) in zip(axes, [("sup", "E1 supervised-only"), ("mt", "E3 Mean Teacher"), ("kd", "E4 frozen ResNet-50")]):
        parts, thr = [], []
        for s in (3, 4):
            sc = R.load_scores(f"{mode}_2_2_400_hidden_s{s}")
            if sc is None:
                continue
            val, test = sc[sc.part == "val"], sc[sc.part == "test"]
            thr.append(R.eer_threshold(val.score.values, val.label.values)[0])
            parts.append(test)
        if not parts:
            continue
        t = pd.concat(parts)
        for lab, sel, c in [("live", t.label == 1, "#1F6F78"), ("print", t.attack == "print", "#C8621E"),
                            ("3D mask", t.attack == "3d", "#888888")]:
            w = np.ones(int(sel.sum())) / int(sel.sum()) * 100
            ax.hist(t[sel].score.values, bins, weights=w, histtype="step", lw=rc.get("lines.linewidth", 1.3),
                    color=c, label=lab)
        for x in thr:
            ax.axvline(x, color="k", ls="--", lw=0.8)
        ax.set_title(name)
        ax.set_xlabel("score (probability of live)")
        ax.set_yscale("log")
    axes[0].set_ylabel("share of videos (%)")
    axes[0].legend(loc="upper center", frameon=False)
    plt.tight_layout(pad=0.3)
    for out in outs:
        fig.savefig(out, dpi=dpi)
    plt.close(fig)


def draw_seeds(figsize, rc, outs, names, dot, dpi=None):
    """One dot per seed; a grey line joins the runs that share the same labeled videos; the bar is the mean."""
    plt.rcParams.update(rc)
    fig, axes = plt.subplots(1, 3, figsize=figsize, sharey=True)
    colors = {"sup": "#6B7280", "mt": "#007C8A", "kd": "#C8621E"}
    data = {(m, sub, b): acer(m, sub, b) for m in colors for sub in ("2_1", "2_2") for b in (100, 400)}
    for ax, sub, title in zip(axes, ("2_1", "2_2", None), ("2_1 (trained on print)", "2_2 (trained on replay)", "Mean of 2_1 and 2_2")):
        for g, b in enumerate((100, 400)):
            y = {m: data[m, sub, b] if sub else (data[m, "2_1", b] + data[m, "2_2", b]) / 2 for m in colors}
            xs = [g * 3.8 + k for k in range(3)]
            for seed in range(5):
                ax.plot(xs, [y[m][seed] for m in colors], color="#C9CDD3", lw=rc["lines.linewidth"] * .6, zorder=1)
            for x, (m, c) in zip(xs, colors.items()):
                ax.scatter([x] * 5, y[m], s=dot, color=c, edgecolor="white", linewidth=.5, zorder=3)
                ax.plot([x - .36, x + .36], [y[m].mean()] * 2, color="#14213D", lw=rc["lines.linewidth"] * 1.6, zorder=4)
                ax.text(x, max(y[m]) + 1.6, f"{y[m].mean():.1f}", ha="center", color="#14213D", fontsize=rc["legend.fontsize"])
        ax.set_xticks([1, 4.8], ["100 labeled", "400 labeled"])
        ax.set_title(title)
        ax.set_ylim(0, 58)
        ax.tick_params(length=0)
        ax.grid(axis="y", color="#E7E9EC", lw=.6)
        ax.set_axisbelow(True)
        for k in ("top", "right", "left"):
            ax.spines[k].set_visible(False)
    axes[0].set_ylabel("test ACER (%)")
    handles = [plt.Line2D([], [], marker="o", ls="", color=c, ms=dot ** .5, label=n) for c, n in zip(colors.values(), names)]
    handles.append(plt.Line2D([], [], color="#14213D", lw=rc["lines.linewidth"] * 1.6, label="mean"))
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False, handletextpad=.4, columnspacing=1.6)
    plt.tight_layout(pad=0.3, rect=(0, .1, 1, 1))
    for out in outs:
        fig.savefig(out, dpi=dpi)
    plt.close(fig)


def outputs(name):
    return [d / name for d in (HERE / "work", HERE / "files") if d.is_dir()]


# report figures (two-column width)
draw((7.0, 1.9), {"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7}, outputs("scores_2_2.pdf"))
draw_seeds((7.0, 2.25), {"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7, "lines.linewidth": 1},
           outputs("seeds_acer.pdf"), ("E1 supervised-only", "E3 Mean Teacher", "E4 frozen ResNet-50 teacher"), 16)
# slide figures: same data, larger type
draw((16, 4.6), {"font.family": "sans-serif", "font.size": 17, "axes.titlesize": 19, "legend.fontsize": 16,
                 "lines.linewidth": 2.4}, [HERE / "work" / "scores_2_2_slide.png"], dpi=120)
draw_seeds((17.4, 5.6), {"font.family": "Arial", "font.size": 20, "axes.titlesize": 21, "legend.fontsize": 18, "lines.linewidth": 2.2},
           [HERE / "work" / "seeds_acer_slide.png"], ("Supervised-only", "Mean Teacher", "Frozen ResNet-50 teacher"), 130, dpi=200)
print("saved scores_2_2 and seeds_acer (report and slide versions)")
