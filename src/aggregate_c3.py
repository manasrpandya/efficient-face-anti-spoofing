#!/usr/bin/env python
"""Cumulative master table (Baselines A-I), paired H-vs-I analysis, frozen-constraint feasibility analysis, figures. Reads only stored result/bench JSONs.
    python src/aggregate_c3.py --c2 results/checkpoint2/runs --c3 results/checkpoint3/runs --out results/checkpoint3"""
import argparse, json, os, math
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

ap = argparse.ArgumentParser(); ap.add_argument("--c2", default="results/checkpoint2/runs"); ap.add_argument("--c3", default="results/checkpoint3/runs"); ap.add_argument("--out", default="results/checkpoint3"); a = ap.parse_args()
os.makedirs(a.out, exist_ok=True)


def load(d):
    R = {}
    for e in sorted(os.listdir(d)):
        p = os.path.join(d, e, "result.json")
        if os.path.exists(p):
            r = json.load(open(p)); bp = os.path.join(d, e, "bench.json"); r["bench"] = json.load(open(bp)) if os.path.exists(bp) else {}; r["_dir"] = os.path.join(d, e); R[e] = r
        elif os.path.exists(os.path.join(d, e, "failed.json")): R[e] = dict(json.load(open(os.path.join(d, e, "failed.json"))), _dir=os.path.join(d, e))
    return R


R2, R3 = load(a.c2), load(a.c3)
A = R2["A_fp32"]; TA = A["eval"]["test"]


def mf1(m):
    tp, tn, fp, fn = m["tp"], m["tn"], m["fp"], m["fn"]
    pl, rl = tn / max(tn + fn, 1), tn / max(tn + fp, 1); fl = 2 * pl * rl / max(pl + rl, 1e-12)
    return (m["f1_spoof"] + fl) / 2


# bench (latency) of a representative architecture-identical artifact: dense FP16 / FP16-sparse-expanded models share kernels; documented in the report
def bench_of(r, rep=None):
    b = r.get("bench") or {}
    if not b and rep: b = rep
    return b


FP16_REP = next((R3[e]["bench"] for e in ("H_kc10_u50_s42", "E_u50_fp16") if e in R3 and R3[e].get("bench")), R2.get("C_fp16", {}).get("bench", {}))
INT8_REP = next((R3[e]["bench"] for e in ("G_ptq_kc10", "E_u50_int8ptq") if e in R3 and R3[e].get("bench")), R2.get("C_int8_ptq", {}).get("bench", {}))


def mk_row(exp, r, ev, base, precision, extra=None, fp32_bench=None, bytes_dense=None, bytes_csr=None, bytes_bmp=None, bench=None, bench_note=None):
    t, v = ev["test"], ev["val"]; b = bench or {}; g = b.get("cuda", {}); c = b.get("cpu_2threads", {})
    if not (r.get("prune_target") or r.get("target")): bytes_csr = bytes_bmp = None            # sparse formats only apply to pruned models
    cands = [x for x in (bytes_dense, bytes_csr, bytes_bmp) if x]
    row = dict(exp_id=exp, status="completed", baseline=base, method=r.get("method"), precision=precision, coreset_method=("kcenter" if r.get("coreset_ratio") not in (None, 1.0) and base in "EFGHI" and base != "E" else r.get("coreset_method")),
               coreset_ratio=r.get("coreset_ratio"), n_train=r.get("n_train"), train_fraction=r.get("train_fraction") if r.get("train_fraction") is not None else r.get("coreset_ratio"), prune_target=r.get("prune_target", r.get("target")),
               actual_sparsity_eligible=r.get("actual_sparsity_final_eligible", r.get("actual_sparsity_eligible")), seed=r.get("finetune_seed", 42), variant=r.get("variant"), alpha=r.get("alpha"),
               threshold_val=ev["threshold"], val_acer=v["acer"], val_apcer=v["apcer"], val_bpcer=v["bpcer"], val_auc=v["auc"], test_acc=t["accuracy"], test_macro_f1=mf1(t), test_auc=t["auc"], test_apcer=t["apcer"], test_bpcer=t["bpcer"], test_acer=t["acer"],
               params_total=r.get("params_total"), params_nonzero=r.get("params_nonzero"), file_bytes=bytes_dense, csr_bytes=bytes_csr, bitmap_bytes=bytes_bmp, deployed_bytes=min(cands) if cands else None,
               macs=r.get("macs"), macs_nonzero_theoretical=r.get("macs_nonzero_theoretical"),
               gpu_b1_ms=g.get("batch1", {}).get("total_ms_mean"), gpu_b32_ms=g.get("batch32", {}).get("total_ms_mean"), gpu_peak_mib_b32=g.get("batch32", {}).get("peak_alloc_mib_incl_weights_excl_dataset"),
               cpu2_b1_ms=c.get("batch1", {}).get("total_ms_mean"), cpu2_b32_ms=c.get("batch32", {}).get("total_ms_mean"), cpu_peak_rss_mib=c.get("process_peak_rss_mib_after"), latency_note=bench_note,
               train_time_s=r.get("train_time_s"), selection_time_s=r.get("selection_time_s"), score_time_s=r.get("score_time_s"), finetune_steps=r.get("finetune_steps", r.get("optimizer_steps")),
               ret_auc_pct=100 * t["auc"] / TA["auc"], ret_macro_f1_pct=100 * mf1(t) / mf1(TA), ret_acer_pct=(100 * TA["acer"] / t["acer"]) if t["acer"] > 0 else None, delta_acer_pp=100 * (t["acer"] - TA["acer"]),
               artifact=os.path.relpath(r["_dir"], os.path.dirname(a.out)) if "_dir" in r else None)
    if row["train_fraction"] is not None and not (isinstance(row["train_fraction"], float) and math.isnan(row["train_fraction"])): row["train_fraction"] = round(float(row["train_fraction"]), 3)     # 40,981/136,603 = 0.300 (ties resolved by bytes)
    row["exploratory"] = bool(row.get("variant") in ("Ishuf", "Iswap", "Hswaprand") or (row.get("variant") == "I" and row.get("alpha") not in (None, 2.0) and not (isinstance(row.get("alpha"), float) and math.isnan(row.get("alpha")))))
    row["feasible_val"] = bool(v["acer"] <= 0.010 and v["auc"] >= 0.998 and v["apcer"] <= 0.02)             # PRIMARY = Checkpoint-1 pre-registered criterion
    row["feasible_relaxed"] = bool(v["acer"] <= 0.015 and v["auc"] >= 0.998 and v["apcer"] <= 0.02)         # Checkpoint-3 proposal (sensitivity)
    row["viol_val_acer_pp"] = 100 * (v["acer"] - 0.010)
    if extra: row.update(extra)
    if row["deployed_bytes"]: row["size_compression_x_vs_A"] = A["artifact_bytes"] / row["deployed_bytes"]
    if row["macs"]: row["macs_reduction_x"] = A["macs"] / row["macs"]
    return row


REPACK = json.load(open(os.path.join(a.out, "B_repacked_sizes.json"))) if os.path.exists(os.path.join(a.out, "B_repacked_sizes.json")) else {}
rows = []
for e, r in R2.items():                                                    # Checkpoint 2 (A-D), unchanged
    if r.get("status") != "completed" or "eval" not in r or e == "D_coreset_selection":
        if r.get("status") != "completed": rows.append(dict(exp_id=e, status=r.get("status", "failed"), note=r.get("error", "")))
        continue
    b = r.get("baseline_id"); fp = r.get("sparse_csr_bytes")
    rp = REPACK.get(e, {})
    row = mk_row(e, r, r["eval"], b, r["precision"], bytes_dense=r.get("artifact_bytes"), bytes_csr=rp.get("csr16", fp), bytes_bmp=rp.get("bitmap"), bench=r.get("bench"), extra=dict(seed=42, variant=None))
    if b == "D": row["coreset_method"] = r.get("coreset_method")
    if b in ("A", "B"): row["train_fraction"] = 1.0; row["coreset_ratio"] = 1.0
    row["prune_target"] = r.get("target") if b == "B" else None
    rows.append(row)
for e, r in R3.items():
    if r.get("status") == "diagnostic": continue
    if r.get("status") != "completed":
        rows.append(dict(exp_id=e, status=r.get("status", "failed"), note=r.get("error", ""))); continue
    if e.startswith("CHECK"): continue
    b = r.get("baseline_id"); d = r["_dir"]
    if e.startswith(("H_", "I_", "Ishuf_")):
        rep = r["bench"] or {}
        rows.append(mk_row(e, r, r["eval"], b, "fp16", bytes_dense=r["artifact_bytes"], bytes_csr=r["csr16_bytes"], bytes_bmp=r["bitmap_bytes"], bench=rep or FP16_REP, bench_note=None if rep else "measured on a representative FP16 model of identical architecture (dense kernels)"))
        if e.startswith("H_"):                                             # Baseline F = the same run's FP32 evaluation (before the FP16 cast)
            f = dict(r); f["precision"] = "fp32"; f["method"] = r["method"].replace("FP16 cast", "(evaluated in FP32; Baseline F)")
            rows.append(mk_row("F_" + e[2:], f, r["eval_fp32"], "F", "fp32", bytes_dense=r.get("fp32_file_bytes"), bytes_csr=r.get("fp32_csr16_bytes"), bytes_bmp=r.get("fp32_bitmap_bytes"), bench=None, extra=dict(variant="F", params_total=r.get("params_total"))))
    elif e.startswith(("E_", "G_")):
        if r["precision"].startswith("int8"):
            rows.append(mk_row(e, r, r["eval"], b, "int8", bytes_dense=r["artifact_bytes"], bench=r["bench"] or INT8_REP, bench_note=None if r["bench"] else "measured on a representative INT8 model of identical architecture"))
        else:
            rows.append(mk_row(e, r, r["eval"], b, "fp16", bytes_dense=r["artifact_bytes"], bytes_csr=r.get("csr16_bytes"), bytes_bmp=r.get("bitmap_bytes"), bench=r["bench"] or FP16_REP, bench_note=None if r["bench"] else "measured on a representative FP16 model of identical architecture (dense kernels)"))
dg = []
for e in sorted(os.listdir(a.c3)):
    pth = os.path.join(a.c3, e, "diag.json")
    if os.path.exists(pth):
        for v in json.load(open(pth))["variants"]: dg.append(dict(diagnostic=e, **v))
if dg: pd.DataFrame(dg).to_csv(os.path.join(a.out, "diag_int8_summary.csv"), index=False)
df = pd.DataFrame(rows); df.to_csv(os.path.join(a.out, "master_results_cumulative.csv"), index=False)
json.dump(json.loads(df.to_json(orient="records")), open(os.path.join(a.out, "master_results_cumulative.json"), "w"), indent=1)
d = df[df.status == "completed"].copy()
print(len(d), "completed rows;", int((df.status != "completed").sum()), "non-completed")

# ------------------------------------------------------------------ paired H vs I vs I-shuf
pair_rows = []
hi = d[d.exp_id.str.match(r"^(H|I|Ishuf)_kc\d+_u\d+_s\d+(_a2)?$")].copy()
hi["ratio"] = (hi.coreset_ratio * 100).round().astype(int); hi["prune"] = (hi.prune_target * 100).round().astype(int)
for (r_, p_), g in hi.groupby(["ratio", "prune"]):
    for s in sorted(g.seed.unique()):
        gs = g[g.seed == s]; H = gs[gs.variant == "H"]; I = gs[gs.variant == "I"]; X = gs[gs.variant == "Ishuf"]
        if len(H) and len(I):
            pair_rows.append(dict(ratio=r_, prune=p_, seed=int(s), H_val_acer=H.val_acer.iloc[0], I_val_acer=I.val_acer.iloc[0], H_test_acer=H.test_acer.iloc[0], I_test_acer=I.test_acer.iloc[0],
                                  Ishuf_val_acer=X.val_acer.iloc[0] if len(X) else None, Ishuf_test_acer=X.test_acer.iloc[0] if len(X) else None,
                                  H_test_auc=H.test_auc.iloc[0], I_test_auc=I.test_auc.iloc[0], H_val_auc=H.val_auc.iloc[0], I_val_auc=I.val_auc.iloc[0],
                                  H_test_apcer=H.test_apcer.iloc[0], I_test_apcer=I.test_apcer.iloc[0], score_time_s=I.score_time_s.iloc[0], I_train_time_s=I.train_time_s.iloc[0], H_train_time_s=H.train_time_s.iloc[0]))
pr = pd.DataFrame(pair_rows); pr.to_csv(os.path.join(a.out, "paired_H_vs_I.csv"), index=False)
summ = []
if len(pr):
    for (r_, p_), g in pr.groupby(["ratio", "prune"]):
        dv = (g.I_val_acer - g.H_val_acer) * 100; dt = (g.I_test_acer - g.H_test_acer) * 100
        summ.append(dict(ratio=r_, prune=p_, n_seeds=len(g), H_val=g.H_val_acer.mean() * 100, I_val=g.I_val_acer.mean() * 100, H_test=g.H_test_acer.mean() * 100, I_test=g.I_test_acer.mean() * 100,
                         H_test_sd=g.H_test_acer.std(ddof=1) * 100 if len(g) > 1 else None, I_test_sd=g.I_test_acer.std(ddof=1) * 100 if len(g) > 1 else None,
                         d_val_pp=dv.mean(), d_test_pp=dt.mean(), I_better_test=int((dt < 0).sum()), I_better_val=int((dv < 0).sum()),
                         Ishuf_test=g.Ishuf_test_acer.mean() * 100 if g.Ishuf_test_acer.notna().any() else None, H_test_auc=g.H_test_auc.mean(), I_test_auc=g.I_test_auc.mean(), score_time_s=g.score_time_s.mean(), H_train_s=g.H_train_time_s.mean()))
sm = pd.DataFrame(summ); sm.to_csv(os.path.join(a.out, "paired_H_vs_I_summary.csv"), index=False)
if len(sm):
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 40); print(sm.round(3).to_string())
    allp = pr; dt = (allp.I_test_acer - allp.H_test_acer) * 100; dv = (allp.I_val_acer - allp.H_val_acer) * 100
    tot = dict(n_pairs=len(allp), mean_d_test_pp=float(dt.mean()), mean_d_val_pp=float(dv.mean()), I_better_test=int((dt < 0).sum()), I_better_val=int((dv < 0).sum()), I_worse_test=int((dt > 0).sum()),
               sign_test_p_two_sided=None)
    k = int((dt < 0).sum()); n = int((dt != 0).sum())
    if n: tot["sign_test_p_two_sided"] = min(1.0, 2 * sum(math.comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2 ** n)
    if allp.Ishuf_test_acer.notna().any():
        x = allp.dropna(subset=["Ishuf_test_acer"]); tot["mean_Ishuf_minus_H_test_pp"] = float(((x.Ishuf_test_acer - x.H_test_acer) * 100).mean()); tot["mean_I_minus_Ishuf_test_pp"] = float(((x.I_test_acer - x.Ishuf_test_acer) * 100).mean())
    json.dump(tot, open(os.path.join(a.out, "paired_H_vs_I_overall.json"), "w"), indent=1); print(tot)


# ------------------------------------------------------------------ additivity of compression effects (descriptive; budgets differ, see limitations)
idx = d.set_index("exp_id"); add_rows = []
for (r_, p_), g in hi[hi.variant == "H"].groupby(["ratio", "prune"]):
    bid, did = f"B_unstructured_{p_}", f"D_kcenter_{r_}"
    if bid in idx.index and did in idx.index:
        for split in ("val", "test"):
            a0 = idx.loc["A_fp32", f"{split}_acer"] * 100; dB = idx.loc[bid, f"{split}_acer"] * 100 - a0; dD = idx.loc[did, f"{split}_acer"] * 100 - a0; dH = g[f"{split}_acer"].mean() * 100 - a0
            add_rows.append(dict(split=split, ratio=r_, prune=p_, d_pruning_only_pp=dB, d_coreset_only_pp=dD, additive_prediction_pp=dB + dD, d_H_pp=dH, interaction_pp=dH - dB - dD))
pd.DataFrame(add_rows).to_csv(os.path.join(a.out, "interaction_additivity.csv"), index=False)
if add_rows: print(pd.DataFrame(add_rows).round(2).to_string())

# ------------------------------------------------------------------ feasibility (frozen constraint; D_val only) and selection
def analyse(flag, label):
    fe = d[d[flag] & ~d.exploratory & (d.seed == 42)].copy()          # selection pool: main pipelines of A-I, primary seed; controls / alpha sweeps / swap variants and replicate seeds are not candidates
    res = dict(constraint=label, n_completed=int(len(d)), n_candidates=int(((~d.exploratory) & (d.seed == 42)).sum()), n_feasible=int(len(fe)))
    if len(fe):
        fe = fe[fe.deployed_bytes.notna() & fe.train_fraction.notna()]
        cols = ["exp_id", "deployed_bytes", "train_fraction", "val_acer", "val_auc", "val_apcer", "test_acer", "test_auc", "precision"]
        res["selected_final_rule_min_train_fraction_then_bytes_then_val_acer"] = fe.sort_values(["train_fraction", "deployed_bytes", "val_acer"]).iloc[0][cols].to_dict()
        res["smallest_deployed_model"] = fe.sort_values(["deployed_bytes", "train_fraction", "val_acer"]).iloc[0][cols].to_dict()
        res["smallest_training_data"] = fe.sort_values(["train_fraction", "deployed_bytes", "val_acer"]).iloc[0][cols].to_dict()
        pts = fe[["deployed_bytes", "train_fraction"]].values; keep = []
        for i, (b_, f_) in enumerate(pts):
            if not any((pts[j][0] <= b_ and pts[j][1] <= f_ and (pts[j][0] < b_ or pts[j][1] < f_)) for j in range(len(pts))): keep.append(i)
        res["pareto_front_bytes_vs_train_fraction"] = fe.iloc[keep].sort_values("deployed_bytes")[cols].to_dict("records")
    else:
        res["closest"] = d.sort_values("val_acer").head(5)[["exp_id", "val_acer", "val_auc", "val_apcer"]].to_dict("records")
    fam = d[~d.exploratory & (d.seed == 42)].assign(f=d.exp_id.str.replace(r"_s\d+.*", "", regex=True).str.replace(r"_kc\d+|_u\d+|_a\d.*|\d+$", "", regex=True)).groupby("f")[flag].agg(["sum", "count"]).reset_index()
    res["feasible_count_by_family"] = fam.to_dict("records")
    return res


res = analyse("feasible_val", "PRIMARY (Checkpoint-1 pre-registered): val ACER <= 1.0% AND val AUROC >= 0.998 AND val APCER <= 2.0%")
res_relaxed = analyse("feasible_relaxed", "RELAXED (Checkpoint-3 proposal): val ACER <= 1.5% AND val AUROC >= 0.998 AND val APCER <= 2.0%")
json.dump(dict(primary=res, relaxed=res_relaxed), open(os.path.join(a.out, "constraint_analysis.json"), "w"), indent=1, default=float)
print(json.dumps({k: v for k, v in res.items() if k != "feasible_count_by_family"}, indent=1, default=float)[:2500])

# ------------------------------------------------------------------ figures
plt.rcParams.update({"font.size": 7, "axes.spines.top": False, "axes.spines.right": False})
MC = {"A": "#444", "B": "#e76f51", "C": "#2a9d8f", "D": "#264653", "E": "#8338ec", "F": "#e9c46a", "G": "#06d6a0", "H": "#118ab2", "I": "#ef476f"}
fig, ax = plt.subplots(figsize=(3.5, 2.6))
for _, r in d.iterrows():
    if r.deployed_bytes and not pd.isna(r.test_acer) and r.baseline in MC:
        ax.scatter(r.deployed_bytes / 2**20, r.test_acer * 100, c=MC[r.baseline], s=12, alpha=.8, marker="o" if r.precision == "fp32" else "s" if r.precision == "fp16" else "^", linewidths=0)
for k, col in MC.items(): ax.scatter([], [], c=col, s=12, label=k)
ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel("deployed model size (MiB; measured artifact)"); ax.set_ylabel("test ACER (%)"); ax.legend(ncol=3, frameon=False, fontsize=5, loc="upper right")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_acer_vs_size.png"), dpi=220); plt.close(fig)

fig, AX = plt.subplots(2, 2, figsize=(7.2, 4.6))
if len(sm):
    for k, p_ in enumerate((50, 75)):
        s_ = sm[sm.prune == p_].sort_values("ratio"); a_ = AX[0][k]; x = np.arange(len(s_)); w = .26
        a_.bar(x - w, s_.H_test, w, yerr=s_.H_test_sd.fillna(0), color=MC["H"], label="H (ordinary fine-tuning)", capsize=1.5, error_kw=dict(lw=.7))
        a_.bar(x, s_.I_test, w, yerr=s_.I_test_sd.fillna(0), color=MC["I"], label="I (sensitivity-weighted)", capsize=1.5, error_kw=dict(lw=.7))
        if s_.Ishuf_test.notna().any(): a_.bar(x + w, s_.Ishuf_test, w, color="#bbb", label="I-shuf control (seed 42)")
        for _, rr in pr[pr.prune == p_].iterrows():
            if rr.ratio in list(s_.ratio):
                xi = list(s_.ratio).index(rr.ratio); a_.scatter([xi - w], [rr.H_test_acer * 100], c="k", s=5, zorder=3); a_.scatter([xi], [rr.I_test_acer * 100], c="k", s=5, zorder=3)
        a_.set_xticks(x); a_.set_xticklabels([f"{int(v)}%" for v in s_.ratio]); a_.set_xlabel("coreset size (% of $D_{train}$)"); a_.set_title(f"({'ab'[k]}) {p_}% sparsity + FP16: paired H vs I", fontsize=8); a_.set_ylabel("test ACER (%)")
    AX[0][0].legend(frameon=False, fontsize=6)
for p_, ls in ((50, "-"), (75, "--")):
    for v, col, lab in (("F", MC["F"], "F FP32"), ("H", MC["H"], "H FP16")):
        g = d[(d.variant == v) & (d.seed == 42) & ((d.prune_target * 100).round() == p_)].sort_values("coreset_ratio")
        if len(g): AX[1][0].plot(g.coreset_ratio * 100, g.test_acer * 100, ls, marker="o", ms=3, c=col, label=f"{lab}, {p_}% sparse")
dd = d[d.exp_id.str.startswith("D_kcenter")].sort_values("coreset_ratio"); AX[1][0].plot(dd.coreset_ratio * 100, dd.test_acer * 100, ":", marker="o", ms=3, c=MC["D"], label="D dense K-center")
AX[1][0].scatter([100], [TA["acer"] * 100], c="k", marker="*", s=30, label="A"); AX[1][0].set_yscale("log"); AX[1][0].set_xlabel("coreset size (% of $D_{train}$)"); AX[1][0].set_ylabel("test ACER (%)"); AX[1][0].set_title("(c) accuracy vs training data", fontsize=8); AX[1][0].legend(frameon=False, fontsize=5.5, ncol=2)
g = d[d.feasible_val & ~d.exploratory & (d.seed == 42) & d.deployed_bytes.notna() & d.train_fraction.notna() & (d.precision != "int8")]; ng = d[~d.feasible_val & ~d.exploratory & (d.seed == 42) & d.deployed_bytes.notna() & d.train_fraction.notna() & (d.precision != "int8")]
AX[1][1].scatter(ng.deployed_bytes / 2**20, ng.train_fraction * 100, c="#ccc", s=14, label="infeasible (val ACER > 1.0%)")
for b_ in sorted(set(g.baseline)): gg = g[g.baseline == b_]; AX[1][1].scatter(gg.deployed_bytes / 2**20, gg.train_fraction * 100, c=MC.get(b_, "k"), s=18, label=f"feasible, {b_}")
if "pareto_front_bytes_vs_train_fraction" in res:
    pf = pd.DataFrame(res["pareto_front_bytes_vs_train_fraction"])
    if len(pf): AX[1][1].plot(pf.deployed_bytes / 2**20, pf.train_fraction * 100, "k-", lw=.8, drawstyle="steps-post", label="Pareto front")
AX[1][1].set_xscale("log"); AX[1][1].set_xticks([0.5, 1, 2, 3, 6]); AX[1][1].get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter()); AX[1][1].minorticks_off()
AX[1][1].set_xlabel("deployed model size (MiB, measured file)"); AX[1][1].set_ylabel("training data (% of $D_{train}$)"); AX[1][1].set_title("(d) size vs training data (INT8: all infeasible)", fontsize=8)
AX[1][1].legend(frameon=False, fontsize=5.5, ncol=5, loc="upper center", bbox_to_anchor=(0.5, -0.2), columnspacing=0.8, handletextpad=0.2)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_final_2x2.png"), dpi=230); plt.close(fig)
