# Reproducing Mean Teacher on face anti-spoofing

Course project for COMP6603 (Fall 2025) at Sultan Qaboos University, Khamis Al Ghaithi (115406).

The project tests whether Mean Teacher (Tarvainen and Valpola, NeurIPS 2017) helps a small face anti-spoofing
model when only a few training videos are labeled and the test set holds an attack type that no labeled video
showed. The student is MobileNetV3-Small (1.52M parameters) on 112x112 RGB face crops from CASIA-SURF CeFA,
Protocol 2. The implementation is first checked against the paper on SVHN.

## Start here

| If you want to | Open |
|---|---|
| understand the project, the method, the results and the likely questions | `Project_Explained.ipynb` (runs without CeFA) |
| see how every experiment was run | `mean_teacher_cefa_experiments.ipynb` |
| print every number in the final report | `python tools/summarise_results.py` |

## What is in the repository

| Path | Content |
|---|---|
| `Project_Explained.ipynb` | Study notebook: the problem, the metrics, the method with a toy example, the data, the six experiments, all results rebuilt from the run files, and questions with answers. Built by `tools/build_explainer.py`. |
| `mean_teacher_cefa_experiments.ipynb` | The experiment notebook: configuration, metrics with unit tests, manifest and count checks, splits, models, smoke tests, the SVHN check (first version), the CeFA training function, tables and figures. |
| `mean_teacher_cefa_experiments_executed.ipynb` | The same notebook after the first full run, with its printed output. |
| `tools/cache_frames.py` | Builds the frame caches the notebook reads (5 frames per video, 112 px). |
| `tools/svhn_mt_v2.py`, `tools/run_svhn_v2.py` | The SVHN check (E0) with the paper's training recipe, 10,000 steps; tuning on a validation hold-out. |
| `tools/cefa_extra.py` | CeFA runs added after the first grid: E2, E3 with the teacher in training mode, E5 for E4, seeds 3 and 4 on 2_1, the consistency-weight and KL ablations. |
| `tools/final_runs.py` | The last CeFA runs: seeds 3 and 4 on 2_2, the input-noise ablation, the 10,000-step schedule. Also saves video-level scores. |
| `tools/results_lib.py`, `tools/summarise_results.py` | Load the run files and print every number the report quotes. |
| `tools/make_figures.py` | Draws the report's figures from the run files. |
| `work/results/` | One JSON per CeFA run: settings, validation curve and test metrics. |
| `work/results_svhn_v2/` | One JSON per SVHN run. |
| `work/scores/` | Video-level scores of the final runs (label, attack type, split, score; no video names). |
| `work/diagnostics/` | The script and output that found the BatchNorm problem. |
| `work/results_v1_no_bn_recal_2026-11-15/` | The first CeFA grid, before the BatchNorm fix. Kept for the record. |

## The experiments

| | Training | Evaluated model | Question |
|---|---|---|---|
| E0 | SVHN, 1,000 labels: supervised, Pi model, Mean Teacher (paper's ConvNet) | each model | implementation check |
| E1 | CeFA, labeled videos only | student | baseline |
| E2 | CeFA, Pi model | student | RQ1 |
| E3 | CeFA, Mean Teacher (EMA teacher) | EMA teacher | RQ1 |
| E4 | CeFA, frozen ResNet-50 teacher fine-tuned on the same labels | student | RQ2 |
| E5 | E3 and E4 with the other attack type added to the unlabeled pool | as E3, E4 | RQ3 |

CeFA Protocol 2: sub-protocol 2_1 trains on print attacks and tests on replay attacks and 3D masks; 2_2 trains on
replay and tests on print and 3D masks. 100 or 400 labeled videos, seeds 0 to 4 for E1, E3 and E4 and 0 to 2 for
the rest. File names give the method, sub-protocol, budget, unlabeled pool, seed and an optional tag, for example
`mt_2_1_400_hidden_s0_ttrain.json`.

Metrics are APCER, BPCER and ACER (ISO/IEC 30107-3) at the equal-error threshold of the validation subjects. The
test subjects are never used to choose anything.

## The BatchNorm fix

The first CeFA grid gave a broken supervised baseline: with all labels it scored 48.11% ACER. Training adds
Gaussian noise to every input, so the BatchNorm running statistics describe noisy frames, while the test frames are
clean. Every model is now scored after its BatchNorm statistics are recomputed on clean labeled training frames,
with no weight changed. Each JSON keeps both numbers (`acer` after, `acer_raw` before).

## How to rerun

The CASIA-SURF CeFA dataset is **not** included. Its license forbids redistribution, so this repository has no
frames, caches or protocol lists. To rerun, request CeFA from its authors, then:

```bash
python -m venv .venv && .venv/bin/pip install -r requirements.txt
python tools/cache_frames.py "<CeFA root>" --protocol p2.1 --frames 5 --size 112
python tools/cache_frames.py "<CeFA root>" --protocol p2.2 --frames 5 --size 112
CEFA_ROOT="<CeFA root>" jupyter nbconvert --to notebook --execute mean_teacher_cefa_experiments.ipynb
CEFA_ROOT="<CeFA root>" python tools/cefa_extra.py A B C D E F
CEFA_ROOT="<CeFA root>" python tools/final_runs.py G N L
python tools/run_svhn_v2.py
python tools/summarise_results.py
```

The caches are written inside the CeFA folder. SVHN is downloaded by torchvision on first use. Finished runs are
skipped, so delete `work/results/` to start again. On an Apple M3 Max (MPS backend) the first CeFA grid took about
eight hours, the SVHN check about six, and the added runs about seven.

The study notebook needs only the run files:

```bash
python tools/build_explainer.py
jupyter nbconvert --to notebook --execute --inplace Project_Explained.ipynb
```
