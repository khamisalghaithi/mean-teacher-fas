"""Final CeFA runs for the Future Plan items, using the notebook's own code (cells are executed, not copied).

G  Seeds 3 and 4 on 2_2 for E1, E3 and E4 at 100 and 400 videos, so both sub-protocols have five seeds.
N  Input-noise ablation: E1 and E3 with noise_sigma = 0, 2_1 and 2_2, 400 videos, seeds 0-2. Tag "noise0".
L  Longer schedule: 10,000 steps instead of 3,000 for E1, E3 and E4, 2_1, 400 videos, seeds 0-2. Tag "steps10k".

Every run also writes its video-level scores to work/scores/<run>.csv (label, attack, split part, score; no
video names, so the file is not a CeFA protocol list). Part "other_val" holds the validation subjects' videos of
the instrument that is missing from training (print for 2_2, replay for 2_1). They are used only in the 2_2
analysis, to ask whether a threshold set on that instrument would have fixed the failure; the test subjects
are never used to set anything.
Finished runs are skipped. Usage: python tools/final_runs.py [G] [N] [L]
"""
import json, os, sys
os.environ["MPLBACKEND"] = "Agg"
nb = json.load(open("mean_teacher_cefa_experiments.ipynb"))
cells = ["".join(c["source"]) for c in nb["cells"]]
g = {"__name__": "__main__"}
for i in [2, 4, 6, 8, 9, 11, 14, 15, 17]:
    exec(compile(cells[i], f"cell{i}", "exec"), g)

old = '    met = fas_metrics(score_split(ev, d["val_idx"]), score_split(ev, d["test_idx"]))\n'
new = old + (
    '    _other, _col = ("print", "split_2_1") if sp == "2_2" else ("replay", "split_2_2")\n'
    '    _ov = FM[(FM.attack == _other) & (FM[_col] == "val")].frame_id.values\n'
    '    _parts = []\n'
    '    for _nm, _ids in [("val", d["val_idx"]), ("test", d["test_idx"]), ("other_val", _ov)]:\n'
    '        _s = score_split(ev, _ids).drop(columns="video_id"); _s["part"] = _nm; _parts.append(_s)\n'
    '    SCORES.mkdir(exist_ok=True); pd.concat(_parts).to_csv(SCORES / f"{name}.csv", index=False)\n')
assert cells[24].count(old) == 1
g["SCORES"] = g["ROOT"] / "scores"
exec(compile(cells[24].replace(old, new), "cell24", "exec"), g)

CFG, run = g["CFG"], g["run_experiment"]
which = sys.argv[1:] or ["G", "N", "L"]

if "G" in which:
    for b in [100, 400]:
        for s in [3, 4]:
            for m in ["sup", "mt", "kd"]:
                run(m, "2_2", b, s)
if "N" in which:
    for sp in ["2_1", "2_2"]:
        for s in [0, 1, 2]:
            for m in ["sup", "mt"]:
                run(m, sp, 400, s, cfg=dict(CFG, noise_sigma=0.0), tag="noise0")
if "L" in which:
    for s in [0, 1, 2]:
        for m in ["sup", "mt", "kd"]:
            run(m, "2_1", 400, s, cfg=dict(CFG, steps=10000, eval_every=1000), tag="steps10k")
print("ALL DONE", flush=True)
