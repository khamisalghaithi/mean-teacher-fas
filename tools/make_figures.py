"""Draws the final report's new figure from the saved video-level scores: the score distributions on 2_2.

Output: files/scores_2_2.pdf (and work/scores_2_2.pdf), plus work/scores_2_2_slide.png for the slides. Usage: python tools/make_figures.py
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


# report figure (two-column width)
draw((7.0, 1.9), {"font.family": "serif", "font.size": 8, "axes.titlesize": 8, "legend.fontsize": 7},
     [HERE / "files" / "scores_2_2.pdf", HERE / "work" / "scores_2_2.pdf"])
# slide figure: same data, larger type
draw((16, 4.6), {"font.family": "sans-serif", "font.size": 17, "axes.titlesize": 19, "legend.fontsize": 16,
                 "lines.linewidth": 2.4}, [HERE / "work" / "scores_2_2_slide.png"], dpi=120)
print("saved scores_2_2.pdf and work/scores_2_2_slide.png")
