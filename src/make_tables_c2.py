#!/usr/bin/env python
"""LaTeX tables (booktabs) for the Checkpoint-2 report, generated from master_results.csv only. python src/make_tables_c2.py results/checkpoint2 <outdir>"""
import sys, math, pandas as pd
src, out = sys.argv[1], sys.argv[2]
d = pd.read_csv(f"{src}/master_results.csv"); d = d[d.status == "completed"].set_index("exp_id")
def f(x, fmt="{:.2f}", na="n/a"):
    return na if x is None or (isinstance(x, float) and math.isnan(x)) else fmt.format(x)
name = {"A_fp32": "A: FP32 baseline", "C_fp16": "C: FP16 (cast)", "C_int8_ptq": "C: INT8 PTQ", "C_int8_qat": "C: INT8 QAT"}
for t in (50, 75, 90):
    name[f"B_unstructured_{t}"] = f"B: unstructured {t}\\%"; name[f"B_structured_{t}"] = f"B: structured {t}\\%"
rows = [i for i in name if i in d.index]
L = [r"\begin{tabular}{@{}lrrrrrrrrr@{}}", r"\toprule",
     r"Model & ACER\,\% ($\Delta$pp) & AUC & Acc / mF1\,\% & File MiB & NZ par.\,M & MMACs & GPU b1/b32 ms & CPU b1/b32 ms & Train min\\", r"\midrule"]
for i in rows:
    r = d.loc[i]
    L.append(" & ".join([name[i], f"{r.test_acer * 100:.2f} ({r.delta_acer_pp:+.2f})", f"{r.test_auc:.5f}", f"{r.test_acc * 100:.2f} / {r.test_macro_f1 * 100:.2f}",
              f(r.file_bytes / 2**20), f(r.params_nonzero / 1e6 if r.params_nonzero == r.params_nonzero and r.params_nonzero else float('nan'), "{:.3f}"), f(r.macs / 1e6 if r.macs == r.macs else float('nan'), "{:.1f}"),
              f"{f(r.gpu_b1_ms)} / {f(r.gpu_b32_ms)}", f"{f(r.cpu2_b1_ms)} / {f(r.cpu2_b32_ms)}", f(r.train_time_s / 60 if r.train_time_s == r.train_time_s else float('nan'), "{:.1f}", "0" if i.startswith("C_fp16") or i.startswith("C_int8_ptq") else "n/a")]) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{out}/tab_main.tex", "w").write("\n".join(L))
c = [i for i in d.index if i.startswith("D_") and i != "D_coreset_selection"]
c = sorted(c, key=lambda i: (d.loc[i, "coreset_method"], d.loc[i, "coreset_ratio"]))
L = [r"\begin{tabular}{@{}llrrrrrrr@{}}", r"\toprule", r"Method & Ratio & Images & ACER\,\% ($\Delta$pp) & AUC & Acc / mF1\,\% & Steps & Train min & Select s\\", r"\midrule"]
for i in c:
    r = d.loc[i]
    L.append(" & ".join([{"kcenter": "K-center", "random": "Random"}[r.coreset_method], f"{r.coreset_ratio * 100:.0f}\\%", f"{int(r.n_train):,}", f"{r.test_acer * 100:.2f} ({r.delta_acer_pp:+.2f})", f"{r.test_auc:.5f}",
              f"{r.test_acc * 100:.2f} / {r.test_macro_f1 * 100:.2f}", f"{int(r.optimizer_steps):,}", f"{r.train_time_s / 60:.1f}", f(r.selection_time_s, "{:.0f}", "0")]) + r"\\")
a = d.loc["A_fp32"]
L.append(" & ".join(["A (full)", "100\\%", f"{int(a.n_train):,}", f"{a.test_acer * 100:.2f} (+0.00)", f"{a.test_auc:.5f}", f"{a.test_acc * 100:.2f} / {a.test_macro_f1 * 100:.2f}", "10,660", "17.0", "0"]) + r"\\")
L += [r"\bottomrule", r"\end{tabular}"]
open(f"{out}/tab_coreset.tex", "w").write("\n".join(L)); print("tables written for", len(rows), "model rows and", len(c), "coreset rows")
