"""Builds Project_Explained.ipynb, the study notebook for the project. Run, then execute the notebook:

    .venv/bin/python tools/build_explainer.py
    .venv/bin/jupyter nbconvert --to notebook --execute --inplace Project_Explained.ipynb

The notebook needs no CeFA data: it reads the run files in work/ and trains only a toy model on 2-D points.
"""
import nbformat as nbf
from pathlib import Path

cells = []
md = lambda s: cells.append(nbf.v4.new_markdown_cell(s.strip("\n")))
code = lambda s: cells.append(nbf.v4.new_code_cell(s.strip("\n")))

md(r"""
# Mean Teacher for face anti-spoofing: the project explained

COMP6603, Fall 2025. Khamis Al Ghaithi (115406).

This notebook explains the whole project from the beginning: the problem, the method, the data, the six experiments, the code, the results, and the questions likely to come up in the presentation. It does not need the CeFA dataset. Every table is rebuilt from the run files in `work/`, which are the same files the final report quotes, and the only model trained here is a toy network on 2-D points.

| Part | Content |
|---|---|
| 1 | The problem: face anti-spoofing and why labels are expensive |
| 2 | How a face anti-spoofing model is scored (APCER, BPCER, ACER, threshold, AUC) |
| 3 | Semi-supervised learning: consistency, the $\Pi$ model, Mean Teacher, a frozen teacher |
| 4 | A toy run of all three methods |
| 5 | The data: CeFA Protocol 2 |
| 6 | The experiments E0 to E5 |
| 7 | Where everything is in the code |
| 8 | The results, rebuilt from the run files |
| 9 | What the results mean |
| 10 | Questions likely in the presentation, with answers |
| 11 | Glossary |
""")

md(r"""
## 1. The problem

A **face anti-spoofing (FAS)** model looks at the face in front of a camera and decides whether it is a **bona fide presentation** (a live person) or an **attack presentation**. The attacks in this project are of three kinds, called *presentation attack instruments*:

* **print**: a printed photo of the person held up to the camera;
* **replay**: a video of the person played on a phone or tablet screen;
* **3D mask**: a printed 3D mask (and a few silicone masks).

Two facts make the problem a good test for semi-supervised learning.

1. **Labels are expensive.** For ordinary images someone only has to name the class. For FAS, every attack video has to be *made*: photos printed, replays recorded, masks built, for many subjects. Unlabeled face video is cheap once a system is in use.
2. **The deployed model must be small.** FAS runs on phones and door cameras, so the model is a mobile network. Here it is **MobileNetV3-Small** with 1.52M parameters.

A third fact makes it hard: at test time the model meets attack instruments that no labeled video showed. A model trained on print attacks has to reject replay attacks it has never seen.

**Mean Teacher** (Tarvainen and Valpola, NeurIPS 2017) is a semi-supervised method built for "few labels, many unlabeled images". Its evidence comes from multi-class image classification (SVHN, CIFAR-10), where the unlabeled images come from the same classes as the labeled ones. The project asks whether it still helps on FAS.

**The three research questions**

* **RQ1.** Do Mean Teacher's gains over supervised-only and $\Pi$-model training reappear on SVHN, and do they carry over to FAS when only 100 or 400 training videos are labeled?
* **RQ2.** With a small MobileNetV3-Small student, is a frozen ResNet-50 teacher fine-tuned on the same labels better than the averaged (EMA) teacher?
* **RQ3.** With 400 labeled videos of one attack instrument, does adding *unlabeled* videos of the other instrument lower the error on that instrument at test time?
""")

md(r"""
## 2. How a face anti-spoofing model is scored

The model outputs a **score** for each video: the softmax probability of "live", averaged over 5 frames. A video is **accepted as live** when its score is at or above a **threshold**. The metrics are the ones in ISO/IEC 30107-3:

| Metric | Meaning | In words |
|---|---|---|
| **APCER** | attack presentation classification error rate | share of attacks wrongly accepted as live |
| **BPCER** | bona fide presentation classification error rate | share of live faces wrongly rejected |
| **ACER** | average classification error rate | (APCER + BPCER) / 2, the main number in every table |
| **AUC** | area under the ROC curve | how well the scores *rank* live above attack, with no threshold |
| **EER** | equal error rate | the error at the threshold where APCER = BPCER |

**The threshold is chosen on the validation subjects only**, at their equal-error point, and then frozen. The test subjects are never used to choose anything. This matters later: the validation subjects hold only the attack instrument used in training, so the threshold is placed for that instrument.

ACER and AUC answer different questions. A model can rank well (high AUC) and still have a high ACER because the threshold sits in the wrong place. The cell below shows this with made-up scores.
""")

code(r"""
import sys, numpy as np, pandas as pd
sys.path.insert(0, "tools")
import results_lib as R

def apcer_bpcer(scores, labels, thr):
    return np.mean(scores[labels == 0] >= thr), np.mean(scores[labels == 1] < thr)

rng = np.random.default_rng(0)
# validation: live around 0.8, replay attacks around 0.2 (the instrument seen in training)
val_s = np.r_[rng.normal(0.8, 0.08, 300), rng.normal(0.2, 0.08, 300)]
val_y = np.r_[np.ones(300), np.zeros(300)]
thr, eer = R.eer_threshold(val_s, val_y)
# test: the same live faces, but print attacks the model never saw score around 0.6
test_s = np.r_[rng.normal(0.8, 0.08, 600), rng.normal(0.6, 0.08, 600)]
test_y = np.r_[np.ones(600), np.zeros(600)]
a, b = apcer_bpcer(test_s, test_y, thr)
print(f"threshold from validation: {thr:.3f}  (validation EER {100*eer:.2f}%)")
print(f"test: APCER {100*a:.2f}%  BPCER {100*b:.2f}%  ACER {100*(a+b)/2:.2f}%  AUC {100*R.auc(test_s, test_y):.2f}%")
""")

md(r"""
The made-up model ranks the test videos fairly well (AUC near 96%), but the threshold was placed between live faces and *replay*, so most *print* attacks land above it and are accepted. This is a **calibration** failure. When the AUC is also low, the model cannot separate the classes at any threshold: a **ranking** failure. Section 8.4 shows that sub-protocol 2_2 has both.
""")

md(r"""
## 3. Semi-supervised learning in four steps

**Supervised-only (E1).** Train on the labeled videos with cross-entropy. The unlabeled videos are not used.

**Consistency regularization.** Show the network two noisy versions of the same frame (random shift, flip, Gaussian noise) and penalize it when the two predictions differ. The penalty needs no label, so it can be computed on unlabeled frames. It pushes the decision boundary away from dense regions of data.

**The $\Pi$ model (E2).** Both predictions come from the same network. The target is the network's own prediction on the other noisy view.

**Mean Teacher (E3).** The target comes from a second network, the *teacher*, whose weights are an exponential moving average (EMA) of the student's weights:

$$\theta'_t = \alpha\,\theta'_{t-1} + (1-\alpha)\,\theta_t,\qquad \alpha = 0.99 \text{ then } 0.999.$$

The teacher is not trained by gradients. It is a smoothed copy of the student, so its predictions are steadier than the student's, and a steadier target is the paper's explanation for why Mean Teacher beats the $\Pi$ model. The loss is

$$\mathcal{L} = \mathcal{L}_{\text{CE}}(\text{labeled frames}) + \lambda_c(t)\; \big\lVert p_{\text{student}} - p_{\text{teacher}} \big\rVert^2 ,$$

where $\lambda_c(t)$ rises from almost zero to $\lambda_c=100$ over the first 22% of training (the "ramp-up"), so the consistency cost does not dominate while the teacher is still poor. The model that is evaluated is the EMA teacher, as in the paper.

**A frozen teacher (E4).** The project's variant for RQ2. Instead of an average of the small student, the teacher is a large ResNet-50 (23.51M parameters), fine-tuned on the *same* labeled videos and then frozen. The consistency cost is the same. The evaluated model is the small student, because the ResNet-50 is too big to deploy. This is close to knowledge distillation, with the unlabeled frames as extra inputs.

One point is easy to miss: the unlabeled frames enter **only through the consistency cost**. They change the student directly and the EMA teacher only indirectly, through the weight average.
""")

code(r"""
import math, matplotlib.pyplot as plt

def rampup(step, ramp_steps):                     # the same function as the experiment notebook
    x = min(step / max(ramp_steps, 1), 1.0)
    return math.exp(-5.0 * (1.0 - x) ** 2)

steps = np.arange(3000)
fig, ax = plt.subplots(1, 2, figsize=(10, 3))
ax[0].plot(steps, [100 * rampup(s, int(0.22 * 3000)) for s in steps])
ax[0].set(title="Consistency weight $\\lambda_c(t)$", xlabel="training step", ylabel="weight")

# EMA on a noisy 1-D "weight": the teacher follows the student but is smoother
rng = np.random.default_rng(1)
student = np.cumsum(rng.normal(0.01, 0.15, 600))
teacher = np.zeros_like(student)
for t in range(1, len(student)):
    a = min(1 - 1 / (t + 1), 0.95)
    teacher[t] = a * teacher[t - 1] + (1 - a) * student[t]
ax[1].plot(student, lw=0.8, label="student weight")
ax[1].plot(teacher, lw=2, label="EMA teacher weight")
ax[1].set(title="Exponential moving average", xlabel="training step"); ax[1].legend()
plt.tight_layout(); plt.show()
""")

md(r"""
## 4. A toy run of the three methods

Before looking at faces, here is the idea on a problem small enough to train in seconds: two interleaving half-moons in 2-D, with **only 10 labeled points** out of 3,000. The network is a small MLP. The settings are chosen for this toy only ($\lambda_c=30$, $\alpha=0.95$) and say nothing about CeFA; the point is to see what consistency does to the decision boundary.
""")

code(r"""
import copy, torch, torch.nn as nn, torch.nn.functional as F
from sklearn.datasets import make_moons
torch.set_num_threads(2)

def toy(mode, seed, n_lab=10, steps=3000, lam=30.0, alpha=0.95):
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    X, y = make_moons(3000, noise=0.1, random_state=seed)
    mu, sd = X.mean(0), X.std(0)
    Xte, yte = make_moons(2000, noise=0.1, random_state=100 + seed)
    X, Xte = (X - mu) / sd, (Xte - mu) / sd
    lab = np.concatenate([rng.choice(np.where(y == c)[0], n_lab // 2, replace=False) for c in (0, 1)])
    X, y = torch.tensor(X, dtype=torch.float32), torch.tensor(y)
    net = nn.Sequential(nn.Linear(2, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 2))
    teacher = copy.deepcopy(net).requires_grad_(False)
    opt = torch.optim.Adam(net.parameters(), 1e-2)
    noise = lambda x: x + 0.1 * torch.randn_like(x)
    for t in range(steps):
        il, iu = torch.tensor(rng.choice(lab, 10)), torch.tensor(rng.choice(len(X), 100))
        xb = torch.cat([X[il], X[iu]])
        out = net(noise(xb))
        loss = F.cross_entropy(out[:10], y[il])                     # labeled points only
        w = lam * rampup(t, 1000)
        if mode == "pi":
            loss = loss + w * F.mse_loss(F.softmax(out, 1), F.softmax(net(noise(xb)), 1))
        if mode == "mt":
            with torch.no_grad(): target = teacher(noise(xb))
            loss = loss + w * F.mse_loss(F.softmax(out, 1), F.softmax(target, 1))
        opt.zero_grad(); loss.backward(); opt.step()
        if mode == "mt":                                             # EMA update of the teacher
            a = min(1 - 1 / (t + 1), alpha)
            with torch.no_grad():
                for pt, ps in zip(teacher.parameters(), net.parameters()):
                    pt.mul_(a).add_(ps, alpha=1 - a)
    model = teacher if mode == "mt" else net
    with torch.no_grad():
        err = 100 * np.mean(model(torch.tensor(Xte, dtype=torch.float32)).argmax(1).numpy() != yte)
    return model, err, X.numpy(), y.numpy(), lab

names = {"sup": "Supervised-only", "pi": "Π model", "mt": "Mean Teacher"}
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
gx, gy = np.meshgrid(np.linspace(-2.5, 2.5, 200), np.linspace(-2.5, 2.5, 200))
grid = torch.tensor(np.c_[gx.ravel(), gy.ravel()], dtype=torch.float32)
errs = {}
for ax, m in zip(axes, names):
    errs[m] = [toy(m, s)[1] for s in range(3)]
    model, _, X, y, lab = toy(m, 0)
    with torch.no_grad(): p = F.softmax(model(grid), 1)[:, 1].numpy().reshape(gx.shape)
    ax.contourf(gx, gy, p, levels=20, cmap="RdBu", alpha=0.5)
    ax.scatter(X[:, 0], X[:, 1], s=2, c="grey")
    ax.scatter(X[lab, 0], X[lab, 1], c=y[lab], cmap="bwr", s=60, edgecolor="k")
    ax.set_title(f"{names[m]}: test error {np.mean(errs[m]):.1f}% (3 seeds)"); ax.set_xticks([]); ax.set_yticks([])
plt.tight_layout(); plt.show()
pd.DataFrame({names[m]: [f"{e:.1f}" for e in errs[m]] for m in names}, index=["seed 0", "seed 1", "seed 2"])
""")

md(r"""
With 10 labels the supervised boundary is a rough line through the labeled points. Both consistency methods bend the boundary into the gap between the moons, because a boundary through dense data would make the two noisy views disagree. On this toy the $\Pi$ model does at least as well as Mean Teacher; the paper's advantage for Mean Teacher was measured on large image sets with long training. The same pattern, consistency helps and the averaged teacher adds little, comes back on CeFA.

Why this works on moons and less well on faces is the core of the project. The moons' unlabeled points sit in the same two clusters as the labeled ones. On CeFA the test errors come from **attack types that are absent from the labeled data** and mostly absent from the unlabeled data too, so there is no unlabeled cluster for the boundary to wrap around.
""")

md(r"""
## 5. The data: CASIA-SURF CeFA, Protocol 2

CeFA has 1,607 subjects from three ethnic groups and RGB, depth and infrared video. This project uses **RGB only** and **Protocol 2**, the cross-instrument protocol. Within each ethnic group, subjects 1-200 are for training, 201-300 for validation and 301-500 for testing, so no person appears in two splits.

| Sub-protocol | Train (labeled instrument) | Validation | Test |
|---|---|---|---|
| **2_1** | 600 live + 1,200 **print** | 300 live + 600 print | 600 live + 600 **replay** + 1,123 masks |
| **2_2** | 600 live + 600 **replay** | 300 live + 300 replay | 600 live + 1,200 **print** + 1,123 masks |

Five evenly spaced frames are taken from each video, using the face crops released with CeFA, resized to 112×112 (35,615 frames from 7,123 videos). The CeFA license forbids redistribution, so no CeFA frame appears in this notebook, the report, the slides or the repository.

**Labeled budgets.** 100 or 400 labeled videos, sampled per seed and stratified by class and ethnic group; seed $s$ gives the same labeled videos to every method. The rest of the training videos form the unlabeled pool, with labels removed.

**U-hidden and U-visible (E5).** In U-hidden (the default) the unlabeled pool holds only the labeled instrument. In U-visible it also holds the training subjects' videos of the *other* instrument, unlabeled. This is the project's own change to the protocol, made to answer RQ3.
""")

md(r"""
## 6. The six experiments

| | What is trained | What is evaluated | Question |
|---|---|---|---|
| **E0** | SVHN, 1,000 labels: supervised, $\Pi$ model, Mean Teacher with the paper's 13-layer ConvNet | each model | Is the implementation correct? (implementation check) |
| **E1** | CeFA, labels only (cross-entropy) | student | the baseline |
| **E2** | CeFA, labels + consistency against the student's own second view | student | RQ1: how much does consistency alone give? |
| **E3** | CeFA, labels + consistency against the EMA teacher | EMA teacher | RQ1: does Mean Teacher beat E1 and E2? |
| **E4** | CeFA, labels + consistency against a frozen ResNet-50 | student | RQ2: is a larger separate teacher better? |
| **E5** | E3 and E4 with the other instrument added, unlabeled | as E3, E4 | RQ3: do unlabeled videos of the missing instrument help? |

**Why E0 comes first.** If Mean Teacher failed on CeFA without E0, nobody could tell whether the method failed or the code was wrong. E0 reproduces the paper's own setting, so a pass there means a failure on CeFA is a finding.

**Controls that keep the comparisons fair.** Every CeFA method uses the same student, the same 3,000 steps, the same augmentation, the same labeled videos for a given seed, the same validation-EER threshold, and the same BatchNorm recalibration before scoring (Section 7).
""")

md(r"""
## 7. Where everything is in the code

| File | What it does |
|---|---|
| `mean_teacher_cefa_experiments.ipynb` | The experiment notebook: configuration, metrics, manifest and count checks, splits, models, smoke tests, E0 on SVHN, the CeFA training function, tables and figures. |
| `tools/cache_frames.py` | Reads CeFA once and writes the 5-frame, 112-px caches the notebook uses. |
| `tools/svhn_mt_v2.py`, `tools/run_svhn_v2.py` | The corrected SVHN check (E0), 10,000 steps, paper's recipe; validation hold-out for tuning. |
| `tools/cefa_extra.py` | Runs added after the first grid: E2, E3 with teacher in training mode, E5 for E4, seeds 3-4 on 2_1, $\lambda_c$ and KL ablations. |
| `tools/final_runs.py` | The final runs: seeds 3-4 on 2_2, the input-noise ablation, the 10,000-step schedule; saves video-level scores. |
| `tools/results_lib.py`, `tools/summarise_results.py` | Load the run files and print every number the report quotes. |
| `work/results/*.json` | One file per CeFA run: settings, validation curve, test metrics. |
| `work/scores/*.csv` | Video-level scores of the final runs (no video names). |

**One training step** (function `run_experiment` in the experiment notebook, Step 9):

1. draw 32 labeled and 32 unlabeled frames;
2. augment every frame twice, independently (shift up to 7 px, horizontal flip, Gaussian noise $\sigma=0.15$);
3. student logits on view 1; teacher logits on view 2 without gradients ($\Pi$: the student again, with gradients);
4. loss = cross-entropy on the labeled frames + $\lambda_c(t)$ × MSE between the two softmax outputs on all 64 frames;
5. one AdamW step on the student; then the EMA update of the teacher (E3 only).

**The BatchNorm fix.** The first grid gave a broken baseline: supervised training with all labels scored 48.11% ACER on 2_1, worse than with 100 labels. The cause: training adds Gaussian noise to every frame, so BatchNorm's running statistics describe noisy frames, while the test frames are clean. Before scoring, every model now has its BatchNorm statistics recomputed on clean labeled training frames, with the weights unchanged. The same model then scores 11.92%. Every run file keeps both numbers (`acer` and `acer_raw`). The input-noise ablation in Section 8.6 checks this from the other side, by training without the noise.
""")

md(r"""
## 8. The results, rebuilt from the run files

All numbers are percentages. "Mean ± sd" is over seeds with the sample standard deviation. Threshold: validation EER. The cells below read `work/results/` and `work/scores/`.
""")

code(r"""
df = R.load_cefa()
sv = R.load_svhn()
print(len(df), "CeFA runs,", len(sv), "SVHN runs on file")
""")

md(r"""
### 8.1 E0: SVHN implementation check

Paper: supervised 12.32 ± 0.95, $\Pi$ model 4.95 ± 0.26, Mean Teacher 3.95 ± 0.19 (1,000 labels, 180,000 steps, 10 runs). This project: 10,000 steps, 3 seeds, plus one Mean Teacher run of 30,000 steps.
""")

code(r"""
rows = []
for mode, name in [("sup", "Supervised-only"), ("pi", "Π model"), ("mt", "Mean Teacher")]:
    d = sv[(sv["mode"] == mode) & (sv.steps == 10000)].sort_values("seed")
    rows.append(dict(method=name, per_seed=", ".join(f"{x:.2f}" for x in d.error_pct),
                     mean_sd=R.ms(d.error_pct / 100), paper={"sup": "12.32", "pi": "4.95", "mt": "3.95"}[mode]))
long = sv[sv.steps == 30000]
rows.append(dict(method="Mean Teacher, 30,000 steps", per_seed=", ".join(f"{x:.2f}" for x in long.error_pct),
                 mean_sd="(1 seed)", paper="3.95"))
pd.DataFrame(rows)
""")

md(r"""
The paper's ordering (Mean Teacher < $\Pi$ < supervised) holds on every seed. The semi-supervised errors are 2 to 2.5 points above the paper's, and tripling the schedule closed about half of that gap on one seed, so the short schedule is the likely cause. E0 passes: the code reproduces the method.
""")

md(r"""
### 8.2 CeFA Protocol 2: the main table (E1 to E4)
""")

code(r"""
methods = [("sup", "", "E1 Supervised-only"), ("pi", "", "E2 Π model"), ("mt", "", "E3 Mean Teacher (teacher eval mode)"),
           ("mt", "ttrain", "E3 Mean Teacher (teacher train mode)"), ("kd", "", "E4 Frozen ResNet-50 teacher")]
rows = []
for mode, tag, name in methods:
    r = dict(method=name)
    for sp in ["2_1", "2_2"]:
        for b in [100, 400]:
            r[f"{sp} / {b}"] = R.ms(R.pick(df, mode, sp, b, tag=tag).acer)
    for b in [100, 400]:
        a, c = R.pick(df, mode, "2_1", b, tag=tag), R.pick(df, mode, "2_2", b, tag=tag)
        r[f"mean / {b}"] = R.ms((a.acer.values + c.acer.values) / 2) if len(a) == len(c) == 3 else "--"
    rows.append(r)
main = pd.DataFrame(rows).set_index("method"); main
""")

code(r"""
auc_rows = []
for mode, tag, name in methods:
    auc_rows.append(dict(method=name, **{f"AUC {sp} / 400": R.ms(R.pick(df, mode, sp, 400, tag=tag).auc) for sp in ["2_1", "2_2"]},
                         **{f"BPCER {sp} / 400": R.ms(R.pick(df, mode, sp, 400, tag=tag).bpcer) for sp in ["2_1", "2_2"]}))
pd.DataFrame(auc_rows).set_index("method")
""")

md(r"""
**How to read it.** The direction of transfer matters far more than the method: every method scores 12-16% on 2_1 and 35-45% on 2_2. On 2_1 at 400 videos, the semi-supervised methods are about 3 points below supervised-only training and rank better (higher AUC). On 2_2 the BPCER is near zero, so almost all of the error is attacks accepted as live.
""")

md(r"""
### 8.3 Five seeds on both sub-protocols

With three seeds the differences are about one standard deviation, so E1, E3 and E4 were run with two more label subsets (seeds 3 and 4). "Lower" counts the seeds on which the method beat supervised-only training on the same labeled videos.
""")

code(r"""
seeds5 = (0, 1, 2, 3, 4)
rows = []
for sp in ["2_1", "2_2"]:
    for b in [100, 400]:
        base = R.pick(df, "sup", sp, b, seeds=seeds5).set_index("seed").acer
        for mode, name in [("sup", "E1"), ("mt", "E3"), ("kd", "E4")]:
            d = R.pick(df, mode, sp, b, seeds=seeds5).set_index("seed").acer
            common = d.index.intersection(base.index)
            lower = "--" if mode == "sup" else f"{int((d[common] < base[common]).sum())}/{len(common)}"
            rows.append(dict(sub_protocol=sp, budget=b, method=name, n_seeds=len(d), acer=R.ms(d),
                             per_seed=", ".join(f"{100*x:.2f}" for x in d), lower_than_E1=lower))
five = pd.DataFrame(rows); five
""")

md(r"""
**How to read it.** On 2_1 with 100 videos Mean Teacher wins only 2 of 5 seeds, so there is no gain at that budget; at 400 it wins 3 of 5 and is never clearly worse. On 2_2 both semi-supervised methods win on most seeds, but the error stays near 37-41%. Averaged over both sub-protocols at 400 videos: supervised-only 28.24%, Mean Teacher 26.02%, frozen teacher 24.83%. The per-seed differences are about as large as the spread between seeds, so these gains are suggestive, not established.
""")

md(r"""
### 8.4 Why 2_2 fails: calibration and ranking

The final runs saved every video's score (seeds 3 and 4 on 2_2). Three numbers separate the two failures:

* **APCER on print at the official threshold** (set on validation live + replay);
* **AUC live vs print**: whether any threshold could work;
* **APCER on print at a print-aware threshold**: the equal-error threshold of the *validation* subjects' live and print videos. These subjects are disjoint from the test subjects, so no test video sets anything. It answers "if the threshold had been placed for print, how much of the error would go away?" It is an analysis, not a method: in the real setting the print videos would not exist.
""")

code(r"""
rows, hist = [], {}
for b in [100, 400]:
    for mode, name in [("sup", "E1"), ("mt", "E3"), ("kd", "E4")]:
        for s in (3, 4):
            sc = R.load_scores(f"{mode}_2_2_{b}_hidden_s{s}")
            if sc is None:
                continue
            val, test, ov = sc[sc.part == "val"], sc[sc.part == "test"], sc[sc.part == "other_val"]
            thr_off, _ = R.eer_threshold(val.score.values, val.label.values)
            pv = pd.concat([val[val.label == 1], ov])                      # validation live + validation print
            thr_pr, _ = R.eer_threshold(pv.score.values, pv.label.values)
            tp = test[(test.label == 1) | (test.attack == "print")]
            live = test[test.label == 1].score.values; prn = test[test.attack == "print"].score.values
            rows.append(dict(budget=b, method=name, seed=s,
                             thr_official=round(thr_off, 3), print_APCER_official=100 * np.mean(prn >= thr_off),
                             BPCER_official=100 * np.mean(live < thr_off),
                             AUC_live_vs_print=100 * R.auc(tp.score.values, tp.label.values),
                             thr_print_aware=round(thr_pr, 3), print_APCER_print_aware=100 * np.mean(prn >= thr_pr),
                             BPCER_print_aware=100 * np.mean(live < thr_pr)))
            hist[(b, name, s)] = (live, prn, test[test.attack == "3d"].score.values, thr_off, thr_pr)
an = pd.DataFrame(rows).round(2)
an if len(an) else "the 2_2 score files are not there yet"
""")

code(r"""
if len(an):
    print(an.groupby(["budget", "method"])[["print_APCER_official", "BPCER_official", "AUC_live_vs_print",
                                            "print_APCER_print_aware", "BPCER_print_aware"]].mean().round(2))
""")

code(r"""
keys = [k for k in [(400, "E1", 3), (400, "E3", 3), (400, "E4", 3)] if k in hist]
if keys:
    fig, axes = plt.subplots(1, len(keys), figsize=(4.3 * len(keys), 3.2), sharey=True)
    for ax, k in zip(np.atleast_1d(axes), keys):
        live, prn, m3d, t1, t2 = hist[k]
        bins = np.linspace(0, 1, 41)
        ax.hist(live, bins, alpha=0.6, density=True, label="live")
        ax.hist(prn, bins, alpha=0.6, density=True, label="print")
        ax.hist(m3d, bins, alpha=0.4, density=True, label="3D mask")
        ax.axvline(t1, color="k", ls="--", label="official threshold")
        ax.axvline(t2, color="r", ls=":", label="print-aware threshold")
        ax.set(title=f"2_2, {k[0]} videos, {k[1]}, seed {k[2]}", xlabel="score (probability of live)")
    np.atleast_1d(axes)[0].legend(fontsize=7); plt.tight_layout(); plt.show()
""")

md(r"""
**How to read it.** The official threshold (0.20 to 0.93) accepts 91-99% of print attacks while BPCER stays at or below 2%. Most live videos *and* many print videos score above 0.999, so the scores are saturated. The print-aware threshold lands at 0.9997 or higher; it cuts print APCER to 17-44% in 11 of 12 runs but raises BPCER to 16-34%. So the threshold explains part of the failure, and the ranking explains the rest. At 400 videos Mean Teacher ranks print best (AUC 84.5%, against 70.9% for supervised-only), a gain the official ACER hides.
""")

md(r"""
### 8.5 E5: unlabeled videos of the missing instrument (RQ3)

400 labeled videos, seeds 0-2. The measure is the APCER on the instrument that is absent from the labels (replay for 2_1, print for 2_2), and ACER.
""")

code(r"""
rows = []
for mode, name in [("mt", "E3"), ("kd", "E4")]:
    for sp, key in [("2_1", "apcer_replay"), ("2_2", "apcer_print")]:
        h, v = R.pick(df, mode, sp, 400), R.pick(df, mode, sp, 400, variant="visible")
        rows.append(dict(method=name, sub_protocol=sp, instrument=key.split("_")[1],
                         APCER_hidden=R.ms(h[key]), APCER_visible=R.ms(v[key]),
                         ACER_hidden=R.ms(h.acer), ACER_visible=R.ms(v.acer),
                         mask_APCER_hidden=R.ms(h.apcer_3d), mask_APCER_visible=R.ms(v.apcer_3d)))
pd.DataFrame(rows)
""")

md(r"""
### 8.6 Ablations: consistency loss, consistency weight, input noise, longer training
""")

code(r"""
rows = []
mse, kl = R.pick(df, "mt", "2_1", 400), R.pick(df, "mt", "2_1", 400, tag="kl")
rows.append(dict(ablation="consistency loss (E3, 2_1, 400)", setting="MSE (paper)", acer=R.ms(mse.acer)))
rows.append(dict(ablation="consistency loss (E3, 2_1, 400)", setting="KL, τ = 2", acer=R.ms(kl.acer)))
for tag, lam in [("", 100), ("lam300_recal", 300), ("lam1000_recal", 1000)]:
    d = R.pick(df, "mt", "2_1", 400, tag=tag, seeds=(0,))
    rows.append(dict(ablation="λc (E3, 2_1, 400, seed 0)", setting=f"λc = {lam}", acer=R.ms(d.acer),
                     val_eer=R.ms(d.val_eer)))
for sp in ["2_1", "2_2"]:
    for mode, name in [("sup", "E1"), ("mt", "E3")]:
        a, z = R.pick(df, mode, sp, 400), R.pick(df, mode, sp, 400, tag="noise0")
        rows.append(dict(ablation=f"input noise ({name}, {sp}, 400)", setting="σ = 0.15 (used)", acer=R.ms(a.acer),
                         acer_before_BN_recal=R.ms(a.acer_raw)))
        rows.append(dict(ablation=f"input noise ({name}, {sp}, 400)", setting="σ = 0", acer=R.ms(z.acer),
                         acer_before_BN_recal=R.ms(z.acer_raw)))
for mode, name in [("sup", "E1"), ("mt", "E3"), ("kd", "E4")]:
    a, l = R.pick(df, mode, "2_1", 400), R.pick(df, mode, "2_1", 400, tag="steps10k")
    rows.append(dict(ablation=f"schedule ({name}, 2_1, 400)", setting="3,000 steps", acer=R.ms(a.acer), auc=R.ms(a.auc)))
    rows.append(dict(ablation=f"schedule ({name}, 2_1, 400)", setting="10,000 steps", acer=R.ms(l.acer), auc=R.ms(l.auc)))
pd.DataFrame(rows).fillna("")
""")

code(r"""
# validation curves (threshold 0.5, video level) on 2_1 with 400 labeled videos, 3,000 and 10,000 steps
fig, ax = plt.subplots(1, 2, figsize=(11, 3.3), sharey=True)
for a, tag, title in [(ax[0], "", "3,000 steps"), (ax[1], "steps10k", "10,000 steps")]:
    for mode, name in [("sup", "E1"), ("mt", "E3"), ("kd", "E4")]:
        d = R.pick(df, mode, "2_1", 400, tag=tag)
        if len(d) == 0:
            continue
        c = np.array([np.array(x)[:, :2] for x in d.curve])
        a.plot(c[0, :, 0], 100 * c[:, :, 1].mean(0), marker="o", ms=3, label=name)
    a.set(title=title, xlabel="step"); a.legend()
ax[0].set_ylabel("validation error (%)"); plt.tight_layout(); plt.show()
""")

md(r"""
**How to read it.**

* **KL vs MSE:** KL is worse on all three seeds, as in the paper.
* **λc:** 300 and 1000 give no clear validation gain over 100.
* **Input noise:** with σ = 0 the scores before and after BatchNorm recalibration are the same, which proves the noise caused the BatchNorm problem. Removing the noise does not lower ACER, so it was kept.
* **Longer training (10,000 steps):** the frozen-teacher student improves (12.77% to 10.36%, AUC 98.90%), supervised-only does not change, and Mean Teacher gets worse on all three seeds (12.64% to 15.46%) because its 3D-mask errors rise.
""")

md(r"""
### 8.7 Efficiency

| Model | Parameters | MACs at 112 px | CPU latency (1 image, 1 thread, M3 Max) |
|---|---|---|---|
| MobileNetV3-Small (deployed) | 1.52M | 0.016G | 5.7 ms |
| ResNet-50 teacher (training only) | 23.51M | 1.08G | 9.1 ms |

The frozen teacher is used only during training, so E4's deployed model costs the same as E1's and E3's. The latency is a laptop CPU measurement, not a phone measurement.
""")

md(r"""
## 9. What the results mean

The written answers are in the final report (Discussion). In short:

**RQ1.** On SVHN Mean Teacher does what the paper says. On CeFA the gain is small and depends on the budget and direction: averaged over both sub-protocols and five seeds at 400 labeled videos, it lowers ACER from 28.24% to 26.02%; at 100 videos on 2_1 it shows no gain; a longer schedule made it worse on 2_1. The $\Pi$ model sits between the two on the averages, as on SVHN, but per seed the order often breaks.

**RQ2.** The frozen ResNet-50 teacher gives the lowest mean ACER over both sub-protocols (24.83% at 400 videos, five seeds), the best ranking on 2_1, and the only gain from longer training (10.36% at 10,000 steps). Against Mean Teacher the margin is within the seed spread.

**RQ3.** Unlabeled videos of the missing instrument help only when the teacher already handles that instrument. On 2_1 (teacher rejects most replay) the frozen-teacher student improved on every seed, mostly on 3D masks. On 2_2 (teacher accepts most print) print errors got worse for both methods on every seed: consistency spreads the teacher's predictions to the unlabeled data, right or wrong.

**The 2_2 failure** has two parts, separated in Section 8.4: a threshold placed for replay, and saturated scores that do not separate print from live well.
""")

QA = r"""
## 10. Questions likely in the presentation, with answers

The answers are short, in the first person, and every number is in the tables above or in the report.

**About the problem and the choices**

**Q1. Why face anti-spoofing for a semi-supervised method?**
Because FAS is where labels really cost money: every attack video has to be produced, while unlabeled faces are cheap. It also has a twist the paper did not test: the test set contains attack types that no labeled video showed.

**Q2. Why Mean Teacher and not FixMatch or a newer method?**
The course project is to reproduce and test one paper. Mean Teacher is the paper I chose; it is simple, well documented, and the basis of many later methods. Comparing it with newer methods would be a different project.

**Q3. Why MobileNetV3-Small?**
FAS runs on phones, so the deployed model must be small. MobileNetV3-Small has 1.52M parameters and needs 0.016 GMACs at 112 px. The paper's 13-layer ConvNet would need about 9.3 GMACs at that size.

**Q4. Why CeFA and not CelebA-Spoof or OULU-NPU?**
CeFA Protocol 2 has official subject-disjoint splits that train on one attack instrument and test on another, which is exactly what RQ3 needs, and its authors publish baseline numbers on it.

**Q5. Why only RGB, when CeFA has depth and infrared?**
A phone camera gives RGB. The authors' 0.4% and 7.5% baselines use all three modalities and full labels, so they are context, not a target.

**About the method**

**Q6. What is the difference between the Π model and Mean Teacher?**
Both penalize disagreement between two noisy views. In the Π model the target is the same network's second prediction; in Mean Teacher it is a second network whose weights are a moving average of the first, so the target is steadier.

**Q7. Why evaluate the EMA teacher and not the student?**
The paper does. I also scored the student: the averaged teacher was better than its own student in only 3 of 12 runs with the teacher in training mode, so the gain comes from training with the consistency cost, not from averaging the weights at the end.

**Q8. What does "teacher in training mode" mean?**
When the teacher makes its targets, it either uses dropout and the current batch's BatchNorm statistics (training mode, as in the paper) or not (evaluation mode). I ran both. On 2_1 they are the same; on 2_2 at 400 videos training mode was lower on all three seeds.

**Q9. Why is E4 different from ordinary knowledge distillation?**
The teacher is fine-tuned on the same few labels only, so it gets no extra label information; the student learns from it during training on labeled and unlabeled frames together, with the same ramped consistency cost as Mean Teacher.

**Q10. How did you choose λc = 100?**
With a sweep on the validation subjects of 2_1 (Mean Teacher, 400 videos, seed 0): validation EER 3.67, 2.58 and 2.00% for 1, 10 and 100. I extended it to 300 and 1000 (2.08 and 2.58%), which is no clear improvement, so I kept 100. The test set was never used.

**About the evaluation**

**Q11. Why ACER and not accuracy?**
The test sets are unbalanced (e.g. 600 live against 2,323 attacks in 2_2), so accuracy would mostly measure attacks. ACER weights the two error types equally and is the ISO/IEC 30107-3 metric CeFA reports.

**Q12. Where does the threshold come from?**
The equal-error point of the validation subjects, frozen before testing. The validation subjects only contain the training instrument, which is the official protocol and the main reason 2_2 looks so bad.

**Q13. What was the BatchNorm problem?**
Training adds Gaussian noise to every frame, so BatchNorm's running statistics described noisy frames while testing used clean ones. The supervised model with all labels scored 48.11% ACER. Recomputing the statistics on clean training frames, with no weight changes, brought it to 11.92%. Every model is scored this way, and each run file keeps both numbers.

**Q14. Isn't recalibrating BatchNorm a kind of tuning?**
No. It uses only labeled training frames, no validation or test frames, and changes no weights. It is applied to every method in the same way.

**Q15. Three or five seeds is few. Are the differences significant?**
I did not run significance tests, because three to five seeds are too few for them to mean much. I compare methods seed by seed on identical labeled videos and report how many seeds each method won. Where the per-seed differences are as large as the seed spread, I say the result is not established.

**About the results**

**Q16. Did Mean Teacher work?**
On SVHN, yes, on every seed. On CeFA only a little. Over both sub-protocols and five seeds at 400 labeled videos it lowered ACER from 28.24% to 26.02%, with the smallest seed spread. With 100 videos on 2_1 there was no gain. The differences are about as large as the spread between label subsets.

**Q17. Why are your SVHN errors higher than the paper's (6.45 vs 3.95)?**
My schedule was 18 times shorter (10,000 against 180,000 steps). With 30,000 steps the error fell to 5.26%, about half of the gap, on one seed.

**Q18. Why is 2_2 so much worse than 2_1?**
Two reasons. The threshold is set on replay attacks, so most print attacks score above it (84-96% accepted at 400 videos) while live faces are almost never rejected. And the scores do not rank print below live well (AUC 69-83%), so even a better threshold cannot fully fix it. The CeFA authors also find 2_2 harder (7.5% against 0.4%).

**Q19. What does the print-aware threshold show?**
That the threshold is only half the problem. Set on the validation subjects' print videos, the threshold moves to 0.9997 or above and print APCER falls from over 91% to 17-44% in 11 of 12 runs, but BPCER rises to 16-34%, so the mean error is still 22-40%. Most live and print videos score above 0.999, so no threshold separates them well. It is an analysis on two seeds, not a method I propose, because in the real setting no print videos would exist.

**Q20. What is the most interesting result?**
E5: unlabeled videos of the missing instrument helped only when the teacher already handled it. On 2_1 the frozen-teacher student improved on every seed (ACER 12.77 to 8.44%), mostly on 3D masks it never saw. On 2_2 the same idea made print errors worse on every seed, because consistency spreads the teacher's wrong answers.

**Q21. Why did the extra unlabeled data help on 3D masks, which were never in the data?**
I can only describe it: mask APCER fell from 35.3 to 20.2% on average. A plausible reason, not tested, is that seeing two attack types pushes the student to learn what attacks have in common rather than what is specific to print.

**Q22. Why did KL do worse than MSE?**
It raised ACER on all three seeds (14.09 against 12.64%), as the paper also found on SVHN. A possible reason, not tested: MSE between probabilities is bounded, while KL grows large when the target is confidently wrong.

**Q23. Did longer training help on CeFA as it did on SVHN?**
Only for the frozen teacher. At 10,000 steps on 2_1 (400 videos, 3 seeds) the frozen-teacher student fell from 12.77% to 10.36% ACER, with AUC 98.90% and fewer mask errors. Supervised-only did not change (15.66% to 15.96%). Mean Teacher became worse on all three seeds (12.64% to 15.46%), because its 3D-mask APCER rose from 30.0% to 39.3%. My reading: the unlabeled pool holds only print attacks, so longer consistency training makes the EMA teacher more sure of print without helping on masks; the frozen teacher does not drift.

**Q24. What does the input-noise ablation show?**
That the noise caused the BatchNorm problem, but removing it does not help. With σ = 0 the scores before and after recalibration match (supervised-only on 2_1: 16.70% and 16.70%). ACER did not improve: 16.70% against 15.66% for supervised-only and 12.91% against 12.64% for Mean Teacher on 2_1, and about one point higher on 2_2. So I kept the noise and the recalibration.

**About limits and next steps**

**Q25. What are the main limitations?**
Few seeds; a short schedule on CeFA (10,000 steps tested on 2_1 at one budget only); RGB only; the threshold rule of the official protocol; E5 changes the official protocol, so its numbers cannot be compared with published Protocol 2 results; latency was measured on a laptop CPU, not a phone.

**Q26. What would you do next?**
Use an unlabeled pool with more than one attack type, to see whether Mean Teacher needs varied unlabeled data as on SVHN; use a teacher that is already right about the unseen attack (for example trained on a second dataset) to test the RQ3 explanation; and measure latency on a phone and add depth and infrared.

**Q27. Can you show some CeFA faces?**
No. The CeFA license forbids redistribution, so the report, slides and repository contain no frames.

**Q28. Is the code available?**
Yes: the notebook, scripts and every run file are on GitHub (khamisalghaithi/mean-teacher-fas). The CeFA frames and protocol lists are not, because of the license; the README says how to rebuild them after requesting the dataset.
"""
md(QA)

md(r"""
## 11. Glossary

| Term | Meaning |
|---|---|
| FAS | face anti-spoofing: deciding whether a face is live or an attack |
| bona fide / attack presentation | a live person / a spoof (print, replay, mask) |
| instrument (PAI) | the attack type: print, replay, 3D mask |
| APCER, BPCER, ACER | attacks accepted, live faces rejected, their mean (ISO/IEC 30107-3) |
| EER | error where APCER = BPCER; its threshold is the one used |
| AUC | how well scores rank live above attack, with no threshold |
| consistency regularization | penalizing different predictions on two noisy views of one input |
| Π model | consistency against the same network's second view |
| Mean Teacher | consistency against an EMA of the network's weights |
| EMA | exponential moving average, $\theta' \leftarrow \alpha\theta' + (1-\alpha)\theta$ |
| ramp-up | the consistency weight rises from near 0 to $\lambda_c$ over the first 22% of training |
| frozen teacher (E4) | a ResNet-50 fine-tuned on the same labels, then fixed, used as the consistency target |
| U-hidden / U-visible | unlabeled pool without / with the missing instrument (E5) |
| BatchNorm recalibration | recomputing BatchNorm statistics on clean training frames before scoring |
| sub-protocol 2_1 / 2_2 | train on print, test on replay + masks / train on replay, test on print + masks |
""")

nb = nbf.v4.new_notebook(cells=cells, metadata={"kernelspec": {"name": "python3", "display_name": "Python 3"}})
out = Path(__file__).resolve().parents[1] / "Project_Explained.ipynb"
nbf.write(nb, out)
print("wrote", out)
