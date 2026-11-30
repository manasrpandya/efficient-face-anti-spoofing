#!/usr/bin/env python
"""Aggregate Checkpoint-2 results (Baselines A-D) into one master table + figures. Reads only stored result/bench JSONs.
    python src/aggregate_c2.py --runs results/checkpoint2/runs --out results/checkpoint2"""
import argparse, json, os
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="results/checkpoint2/runs"); ap.add_argument("--out", default="results/checkpoint2"); a = ap.parse_args()
R = {}
for e in sorted(os.listdir(a.runs)):
    p = os.path.join(a.runs, e, "result.json")
    if os.path.exists(p):
        r = json.load(open(p)); bp = os.path.join(a.runs, e, "bench.json"); r["bench"] = json.load(open(bp)) if os.path.exists(bp) else {}; R[e] = r
    elif os.path.exists(os.path.join(a.runs, e, "failed.json")):
        R[e] = json.load(open(os.path.join(a.runs, e, "failed.json")))
A = R["A_fp32"]; NA = lambda: None
def mf1(m):
    tp, tn, fp, fn = m["tp"], m["tn"], m["fp"], m["fn"]
    pl, rl = tn / max(tn + fn, 1), tn / max(tn + fp, 1); fl = 2 * pl * rl / max(pl + rl, 1e-12)
    return (m["f1_spoof"] + fl) / 2
rows = []
for e, r in R.items():
    if r.get("status") != "completed" or "eval" not in r:
        rows.append(dict(exp_id=e, status=r.get("status", "failed"), note=r.get("error", ""))); continue
    t, v, ev = r["eval"]["test"], r["eval"]["val"], r["eval"]
    b = r.get("bench", {}); g = b.get("cuda", {}); c = b.get("cpu_2threads", {})
    ta = A["eval"]["test"]
    row = dict(exp_id=e, status="completed", baseline=r.get("baseline_id"), method=r["method"], precision=r["precision"], target=r.get("target"),
               actual_sparsity_eligible=r.get("actual_sparsity_eligible"), structured_out_channel_removal=r.get("achieved_out_channel_removal"),
               coreset_method=r.get("coreset_method"), coreset_ratio=r.get("coreset_ratio"), n_train=r.get("n_train"), train_fraction=r.get("train_fraction", 1.0 if r.get("baseline_id") in ("A", "B") else None),
               threshold_val=ev["threshold"], val_acer=v["acer"], val_auc=v["auc"], test_acc=t["accuracy"], test_macro_f1=mf1(t), test_auc=t["auc"], test_apcer=t["apcer"], test_bpcer=t["bpcer"], test_acer=t["acer"],
               test_acer_at_fp32_thr=ev["test_at_fp32_thr"]["acer"], params_total=r.get("params_total"), params_nonzero=r.get("params_nonzero"),
               file_bytes=r.get("artifact_bytes"), sparse_csr_bytes=r.get("sparse_csr_bytes"), macs=r.get("macs"), macs_nonzero_theoretical=r.get("macs_nonzero_theoretical"),
               gpu_b1_ms=g.get("batch1", {}).get("total_ms_mean"), gpu_b32_ms=g.get("batch32", {}).get("total_ms_mean"), gpu_b32_img_s=g.get("batch32", {}).get("throughput_img_s"),
               gpu_infer_peak_mib_b32=g.get("batch32", {}).get("peak_alloc_mib_incl_weights_excl_dataset"), cpu2_b1_ms=c.get("batch1", {}).get("total_ms_mean"),
               cpu2_b32_ms=c.get("batch32", {}).get("total_ms_mean"), cpu_peak_rss_mib=c.get("process_peak_rss_mib_after"), train_time_s=r.get("train_time_s"), selection_time_s=r.get("selection_time_s"),
               optimizer_steps=r.get("optimizer_steps"),
               ret_auc_pct=100 * t["auc"] / ta["auc"], ret_acc_pct=100 * t["accuracy"] / ta["accuracy"], ret_macro_f1_pct=100 * mf1(t) / mf1(ta), ret_acer_pct=100 * ta["acer"] / t["acer"] if t["acer"] > 0 else None,
               delta_acer_pp=100 * (t["acer"] - ta["acer"]))
    if A.get("artifact_bytes") and row["file_bytes"]: row["size_compression_x"] = A["artifact_bytes"] / row["file_bytes"]
    if row["macs"]: row["macs_reduction_x"] = A["macs"] / row["macs"]
    rows.append(row)
df = pd.DataFrame(rows); os.makedirs(a.out, exist_ok=True)
df.to_csv(os.path.join(a.out, "master_results.csv"), index=False); json.dump(rows, open(os.path.join(a.out, "master_results.json"), "w"), indent=1, default=float)
d = df[df.status == "completed"].set_index("exp_id")
plt.rcParams.update({"font.size": 8, "axes.spines.top": False, "axes.spines.right": False})
C = {"u": "#e76f51", "s": "#2a9d8f", "k": "#264653", "r": "#e9c46a"}
# 1 pruning
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for kind, col, lab in (("unstructured", C["u"], "unstructured (masked, dense storage)"), ("structured", C["s"], "structured (channels removed)")):
    ids = [i for i in d.index if i.startswith(f"B_{kind}")]
    if ids:
        x = [d.loc[i, "target"] * 100 for i in ids]; ax[0].plot(x, [d.loc[i, "test_acer"] * 100 for i in ids], "o-", c=col, label=lab)
        ax[1].plot(x, [d.loc[i, "file_bytes"] / 2**20 for i in ids], "o-", c=col)
        if kind == "unstructured":
            ax[1].plot(x, [d.loc[i, "sparse_csr_bytes"] / 2**20 for i in ids], "s--", c=col, label="unstructured, CSR file")
ax[0].axhline(A["eval"]["test"]["acer"] * 100, c="gray", ls=":", lw=1); ax[0].set_xlabel("pruning target (%)"); ax[0].set_ylabel("test ACER (%)"); ax[0].legend(frameon=False, fontsize=6)
ax[1].axhline(A["artifact_bytes"] / 2**20, c="gray", ls=":", lw=1); ax[1].set_xlabel("pruning target (%)"); ax[1].set_ylabel("model file (MiB)"); ax[1].legend(frameon=False, fontsize=6)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_pruning.png"), dpi=200); plt.close(fig)
# 2 quantization
q = [i for i in ("A_fp32", "C_fp16", "C_int8_ptq", "C_int8_qat") if i in d.index]
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.3)); lab = [i.replace("C_", "").replace("A_", "") for i in q]
ax[0].bar(lab, [d.loc[i, "test_acer"] * 100 for i in q], color="#2a9d8f"); ax[0].set_ylabel("test ACER (%)")
ax[1].bar(lab, [d.loc[i, "file_bytes"] / 2**20 for i in q], color="#e76f51"); ax[1].set_ylabel("model file (MiB)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_quantization.png"), dpi=200); plt.close(fig)
# 3 coreset
fig, ax = plt.subplots(1, 2, figsize=(6.6, 2.4))
for m, col, lab in (("kcenter", C["k"], "K-center"), ("random", C["r"], "random")):
    ids = [i for i in d.index if i.startswith(f"D_{m}_")]
    if ids:
        ids = sorted(ids, key=lambda i: d.loc[i, "coreset_ratio"]); x = [d.loc[i, "coreset_ratio"] * 100 for i in ids]
        ax[0].plot(x, [d.loc[i, "test_acer"] * 100 for i in ids], "o-", c=col, label=lab); ax[1].plot(x, [d.loc[i, "train_time_s"] / 60 for i in ids], "o-", c=col, label=lab)
ax[0].plot([100], [A["eval"]["test"]["acer"] * 100], "*", c="gray", ms=8, label="A (100 %)")
ax[0].set_xlabel("coreset size (% of D_train)"); ax[0].set_ylabel("test ACER (%)"); ax[0].legend(frameon=False, fontsize=6); ax[1].set_xlabel("coreset size (% of D_train)"); ax[1].set_ylabel("training time (min)")
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_coreset.png"), dpi=200); plt.close(fig)
# 4 pareto
fig, ax = plt.subplots(figsize=(3.4, 2.5))
for i in d.index:
    if d.loc[i, "file_bytes"] and i != "D_coreset_selection":
        k = "u" if "unstr" in i else "s" if "struct" in i else "k" if "kcenter" in i else "r" if "random" in i else None
        ax.scatter(d.loc[i, "file_bytes"] / 2**20, d.loc[i, "test_acer"] * 100, c=C.get(k, "#555"), s=18)
        ax.annotate(i.replace("B_", "").replace("C_", "").replace("unstructured", "u").replace("structured", "s").replace("D_", "").replace("fp32", ""), (d.loc[i, "file_bytes"] / 2**20, d.loc[i, "test_acer"] * 100), fontsize=5, xytext=(2, 2), textcoords="offset points")
ax.set_xscale("log"); ax.set_xlabel("model file (MiB, dense/native)"); ax.set_ylabel("test ACER (%)"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_pareto.png"), dpi=200); plt.close(fig)
pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
print(df[["exp_id", "status", "val_acer", "test_acer", "test_auc", "ret_acer_pct", "delta_acer_pp", "file_bytes", "params_nonzero", "macs", "gpu_b32_ms", "cpu2_b32_ms", "train_time_s"]].to_string())
# 5 compact main figure for the report: (a) pruning, (b) coreset, (c) quantization (test ACER, log scale)
fig, ax = plt.subplots(1, 3, figsize=(7.3, 2.0))
for kind, col, lab in (("unstructured", C["u"], "unstructured"), ("structured", C["s"], "structured")):
    ids = sorted([i for i in d.index if i.startswith(f"B_{kind}")], key=lambda i: d.loc[i, "target"])
    if ids: ax[0].plot([d.loc[i, "target"] * 100 for i in ids], [d.loc[i, "test_acer"] * 100 for i in ids], "o-", c=col, label=lab)
ax[0].axhline(A["eval"]["test"]["acer"] * 100, c="gray", ls=":", lw=1, label="A"); ax[0].set_yscale("log"); ax[0].set_xlabel("pruned (%)"); ax[0].set_ylabel("test ACER (%)"); ax[0].set_title("(a) pruning", fontsize=8); ax[0].legend(frameon=False, fontsize=6)
for m, col, lab in (("kcenter", C["k"], "K-center"), ("random", C["r"], "random")):
    ids = sorted([i for i in d.index if i.startswith(f"D_{m}_")], key=lambda i: d.loc[i, "coreset_ratio"])
    if ids: ax[1].plot([d.loc[i, "coreset_ratio"] * 100 for i in ids], [d.loc[i, "test_acer"] * 100 for i in ids], "o-", c=col, label=lab)
ax[1].plot([100], [A["eval"]["test"]["acer"] * 100], "*", c="gray", ms=8, label="A"); ax[1].set_yscale("log"); ax[1].set_xlabel("train data (%)"); ax[1].set_title("(b) coreset", fontsize=8); ax[1].legend(frameon=False, fontsize=6)
q = [i for i in ("A_fp32", "C_fp16", "C_int8_ptq", "C_int8_qat", "C_int8_qat_5ep") if i in d.index]
ax[2].bar(range(len(q)), [d.loc[i, "test_acer"] * 100 for i in q], color="#2a9d8f"); ax[2].set_xticks(range(len(q))); ax[2].set_xticklabels([i.replace("C_", "").replace("A_", "").replace("int8_", "").replace("_5ep", "5") for i in q], rotation=30, fontsize=6)
ax[2].set_yscale("log"); ax[2].set_title("(c) quantization", fontsize=8)
fig.tight_layout(); fig.savefig(os.path.join(a.out, "fig_main.png"), dpi=220); plt.close(fig)
