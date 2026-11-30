#!/usr/bin/env python
"""Offline audit of the saved baseline artifacts (CPU only, no images, no dataset needed) and a consolidated
Checkpoint-1 metrics file.

Checks (assert-style; results written to split_and_metric_audit.json):
  1. split manifest: row counts per split, subject sets pairwise disjoint, label counts, excluded rows reconcile with split_summary.json
  2. the subject->split assignment is REPRODUCED from the seed (numpy RandomState(seed).permutation of the sorted subject IDs,
     same rule as data.make_splits) and equals the stored manifest
  3. per-image score files match the manifest's val (same order, labels) / test_sd (same paths, labels) rows
  4. validation-only threshold recomputed from val scores == stored threshold; test metrics recomputed from test scores == eval_metrics.json
  5. config: seed, train_subset (=null => 100% of D_train), epochs
Then writes checkpoint1_baseline_metrics.json / .csv (every value is read from a stored artifact; nothing is estimated except
the clearly-labelled memory estimates).

    python src/audit_and_summarize.py --root results/baseline --ckpt checkpoints/best_fp32.pth
"""
import argparse
import csv
import hashlib
import json
import os
import sys

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from metrics import best_threshold, summarize


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def macro_f1(m):
    tp, tn, fp, fn = m["tp"], m["tn"], m["fp"], m["fn"]
    f1s = m["f1_spoof"]
    p_l, r_l = tn / max(tn + fn, 1), tn / max(tn + fp, 1)
    f1l = 2 * p_l * r_l / max(p_l + r_l, 1e-12)
    return f1l, (f1s + f1l) / 2


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="results/baseline")
    ap.add_argument("--ckpt", default="checkpoints/best_fp32.pth")
    a = ap.parse_args()
    R = a.root; E = os.path.join(R, "eval")
    man = pd.read_csv(os.path.join(R, "split_manifest_trainpartition.csv.gz"))
    ss = json.load(open(os.path.join(R, "split_summary.json")))
    cfg = yaml.safe_load(open(os.path.join(R, "config_used.yaml")))
    em = json.load(open(os.path.join(E, "eval_metrics.json")))
    audit = {}

    # 1. manifest
    cnt = man.split.value_counts().to_dict()
    subj = {s: set(man.subject[man.split == s]) for s in ("train", "val", "test_sd")}
    overlap = {f"{x}&{y}": len(subj[x] & subj[y]) for x, y in (("train", "val"), ("train", "test_sd"), ("val", "test_sd"))}
    assert cnt["train"] == ss["n_train"] and cnt["val"] == ss["n_val"] and cnt["test_sd"] == ss["n_test_sd"]
    assert all(v == 0 for v in overlap.values())
    assert man.image_path.is_unique and len(man) == 171000
    assert cnt["excluded"] == ss["cleaning"]["dropped"] + ss["split"]["val_dropped_md5_dup"] + ss["split"]["test_sd_dropped_md5_dup"]
    lab = {s: {"live": int(((man.split == s) & (man.label == 0)).sum()), "spoof": int(((man.split == s) & (man.label == 1)).sum())} for s in ("train", "val", "test_sd")}
    audit["manifest"] = dict(rows=len(man), rows_per_split=cnt, subjects_per_split={k: len(v) for k, v in subj.items()},
                             pairwise_subject_overlap=overlap, labels_per_split=lab, columns=list(man.columns),
                             excluded_breakdown=dict(label_vs_path=ss["cleaning"]["label_vs_path"], undecodable=ss["cleaning"]["undecodable"],
                                                     md5_dup_val=ss["split"]["val_dropped_md5_dup"], md5_dup_test=ss["split"]["test_sd_dropped_md5_dup"]),
                             manifest_sha256=sha256(os.path.join(R, "split_manifest_trainpartition.csv.gz")))
    # split_summary.json's manifest_sha256 = sha256("\n".join(train image paths, manifest order)) (see train.py); recompute it
    train_paths_sha = hashlib.sha256("\n".join(man.image_path[man.split == "train"]).encode()).hexdigest()
    assert train_paths_sha == ss["manifest_sha256"], "train-path hash in split_summary.json does not match the manifest"
    audit["manifest"]["train_paths_sha256_matches_split_summary"] = train_paths_sha
    # 2. reproduce subject assignment from the seed
    allsubs = np.sort(np.array(sorted(subj["train"] | subj["val"] | subj["test_sd"])))
    perm = np.random.RandomState(cfg["seed"]).permutation(allsubs)
    nv, nt = int(round(len(allsubs) * cfg["val_frac"])), int(round(len(allsubs) * cfg["test_frac"]))
    rep_val, rep_te = set(perm[:nv].tolist()), set(perm[nv:nv + nt].tolist())
    ok_sub = (rep_val == subj["val"]) and (rep_te == subj["test_sd"]) and len(allsubs) == ss["split"]["n_subjects"]
    assert ok_sub, "seeded subject assignment does not reproduce the manifest"
    audit["subject_assignment_reproduced_from_seed"] = dict(seed=cfg["seed"], n_subjects=len(allsubs), n_val=nv, n_test=nt, identical_to_manifest=True)
    # 3/4. scores
    sc = {s: pd.read_csv(os.path.join(E, f)) for s, f in (("val", "val_scores.csv.gz"), ("test_sd", "test_sd_scores.csv.gz"), ("hf_eval", "test_hf_eval_scores.csv.gz"))}
    # val_scores.csv.gz has no path column: its rows are the manifest's val rows in manifest order (labels must match exactly)
    assert (man.label[man.split == "val"].values == sc["val"].label.values).all() and len(sc["val"]) == ss["n_val"]
    assert set(sc["test_sd"].image_path) == set(man.image_path[man.split == "test_sd"]) and sc["test_sd"].image_path.is_unique
    assert (man.set_index("image_path").label.reindex(sc["test_sd"].image_path).values == sc["test_sd"].label.values).all()
    y, p = sc["val"].label.values.astype(int), sc["val"].p_spoof.values
    thr, _, _ = best_threshold(y, p)
    assert abs(thr - em["threshold_from_validation"]) < 1e-6, (thr, em["threshold_from_validation"])
    rec = {}
    for s, key in (("val", "validation"), ("test_sd", "test_sd"), ("hf_eval", "test_hf_eval")):
        m = summarize(sc[s].label.values.astype(int), sc[s].p_spoof.values, thr)
        for k in ("auc", "apcer", "bpcer", "acer", "accuracy", "f1_spoof"):
            assert abs(m[k] - em[key][k]) < 1e-6, (s, k, m[k], em[key][k])
        assert (m["tp"], m["tn"], m["fp"], m["fn"]) == tuple(em[key][k] for k in ("tp", "tn", "fp", "fn"))
        rec[s] = "recomputed from per-image scores == eval_metrics.json"
    audit["scores_and_threshold"] = dict(threshold_recomputed_on_validation_only=thr, stored=em["threshold_from_validation"], metrics_check=rec)
    audit["config"] = dict(seed=cfg["seed"], train_subset=cfg["train_subset"], uses_100_percent_of_D_train=cfg["train_subset"] is None, epochs=cfg["epochs"],
                           n_train_images=ss["n_train"], selection_metric=cfg["selection_metric"], val_frac=cfg["val_frac"], test_frac=cfg["test_frac"],
                           images_processed=em["training"]["images_processed_train"], steps_per_epoch=533,
                           consistency=f"{cfg['epochs']} epochs x 533 steps x {cfg['batch_size']} = {cfg['epochs'] * 533 * cfg['batch_size']:,}")
    assert cfg["train_subset"] is None
    json.dump(audit, open(os.path.join(E, "split_and_metric_audit.json"), "w"), indent=2)

    # consolidated metrics
    prof = json.load(open(os.path.join(E, "profile_fp32.json")))
    lat = json.load(open(os.path.join(E, "latency_local_cpu.json")))
    rep = json.load(open(os.path.join(E, "latency_local_cpu_repeat.json")))
    def blk(key):
        m = em[key]; f1l, mf1 = macro_f1(m)
        return dict(n=int(m["tp"] + m["tn"] + m["fp"] + m["fn"]), auc=m["auc"], accuracy=m["accuracy"], macro_f1=mf1, f1_spoof=m["f1_spoof"], f1_live=f1l,
                    apcer=m["apcer"], bpcer=m["bpcer"], acer=m["acer"], eer_oracle=m["eer_oracle"], tp=m["tp"], tn=m["tn"], fp=m["fp"], fn=m["fn"], threshold=m["threshold"])
    t4 = em["latency_fp32"]
    def cpu(l, th, bs):
        r = [x for x in l["runs"] if x["torch_threads"] == th and x["batch_size"] == bs][0]
        return dict(total_ms_median=r["total_ms"]["median"], total_ms_mean=r["total_ms"]["mean"], total_ms_p95=r["total_ms"]["p95"], per_image_ms_median=r["per_image_ms_median"],
                    throughput_img_s_mean=r["throughput_img_per_s_mean"], reps=r["reps"])
    tr = em["training"]
    S = dict(
        checkpoint=dict(file=os.path.basename(a.ckpt), sha256=sha256(a.ckpt), bytes=os.path.getsize(a.ckpt), best_epoch_1based=em["best_epoch"], precision="FP32"),
        partitions=dict(D_train=man.split.eq("train").sum().item(), D_val=man.split.eq("val").sum().item(), D_test=man.split.eq("test_sd").sum().item(), seed=cfg["seed"], threshold_selected_on="D_val only"),
        D_test_primary=blk("test_sd"), D_val=blk("validation"), HF_eval_secondary_subject_overlapping=blk("test_hf_eval"), D_test_at_threshold_0p5=blk("test_sd_at_0p5"),
        model=dict(params_total=prof["params_total"], params_nonzero=prof["params_nonzero"], macs=prof["flopcounter_macs"], gmacs=prof["flopcounter_gmacs"], flops=prof["flopcounter_flops"],
                   gflops=prof["flopcounter_gflops"], flops_tool="torch.utils.flop_counter.FlopCounterMode (cross-checked with conv/linear forward hooks: identical)", convention=prof["convention"],
                   state_dict_file_bytes=em["model"]["state_dict_file_bytes"], checkpoint_file_bytes=prof["checkpoint_file_bytes"], checkpoint_file_mib=prof["checkpoint_file_mib"],
                   fp32_weights_bytes=prof["params_fp32_bytes"], fp32_weights_mib=prof["params_fp32_mib"]),
        latency=dict(
            T4_gpu_batch1=dict(source="eval_metrics.json (Colab Tesla T4, forward only)", total_ms_mean=t4["gpu_batch1"]["mean_ms"], total_ms_median=t4["gpu_batch1"]["median_ms"], total_ms_p95=t4["gpu_batch1"]["p95_ms"]),
            T4_gpu_batch32=None, T4_gpu_batch32_note="NOT MEASURED: needs a Tesla T4; run src/benchmark_latency.py --device cuda --batch-sizes 1 32 256 on a T4 (see README)",
            T4_gpu_batch256=dict(source="eval_metrics.json", total_ms_mean=t4["gpu_batch256"]["mean_ms"], per_image_ms_mean=t4["gpu_batch256"]["mean_ms"] / 256, throughput_img_s=t4["gpu_batch256"]["throughput_img_s"]),
            colab_cpu_2threads_batch1=dict(source="eval_metrics.json (Colab VM, 2 vCPU)", total_ms_mean=t4["cpu_batch1_2threads"]["mean_ms"], total_ms_p95=t4["cpu_batch1_2threads"]["p95_ms"]),
            local_cpu_2threads_batch1=cpu(lat, 2, 1), local_cpu_2threads_batch32=cpu(lat, 2, 32), local_cpu_4threads_batch1=cpu(lat, 4, 1), local_cpu_4threads_batch32=cpu(lat, 4, 32),
            local_cpu_repeat_run_2threads_batch1=cpu(rep, 2, 1), local_cpu_repeat_run_2threads_batch32=cpu(rep, 2, 32),
            local_hardware=lat["environment"]["cpu"], local_note="local laptop CPU (not the T4, not the Colab CPU); machine was shared (see loadavg in latency_local_cpu.json); repeat runs differ by ~20%"),
        memory=dict(
            measure="torch.cuda.max_memory_allocated() over the whole 20-epoch training run, Tesla T4 (allocator peak; excludes CUDA context and allocator cache slack; not reserved memory, not process RSS)",
            training_peak_allocated_gib=tr["peak_gpu_mem_gib_total"], gpu_resident_dataset_cache_gib=tr["dataset_on_gpu_gib"],
            training_peak_excluding_dataset_cache_gib=round(tr["peak_gpu_mem_gib_total"] - tr["dataset_on_gpu_gib"], 3),
            note_non_cache=("the ~1.37 GiB non-cache remainder = weights + grads + AdamW states (~23 MiB, computed: 4 x 5.79 MiB) + activations/workspace at batch 256 + eval batch of 1024; "
                            "the split between these was not measured separately"),
            inference_peak_memory="not measured on the T4; local CPU process RSS high-water marks are in latency_local_cpu.json (coarse)"))
    json.dump(S, open(os.path.join(R, "checkpoint1_baseline_metrics.json"), "w"), indent=2)
    rows = []
    def add(name, val, unit, src, note=""): rows.append((name, val, unit, src, note))
    for key, nm in (("D_test_primary", "D_test"), ("D_val", "D_val"), ("HF_eval_secondary_subject_overlapping", "HF_eval(secondary)")):
        for k in ("n", "auc", "accuracy", "macro_f1", "f1_spoof", "apcer", "bpcer", "acer", "eer_oracle"):
            add(f"{nm}.{k}", S[key][k], "count" if k == "n" else "fraction", "eval_metrics.json" + ("; macro_f1 derived from stored TP/TN/FP/FN" if k == "macro_f1" else ""))
    add("model.params_total", S["model"]["params_total"], "count", "profile_fp32.json"); add("model.params_nonzero", S["model"]["params_nonzero"], "count", "profile_fp32.json")
    add("model.macs", S["model"]["macs"], "MAC/image", "profile_fp32.json", "128x128, batch 1"); add("model.flops", S["model"]["flops"], "FLOP/image", "profile_fp32.json", "FLOPs = 2 x MACs")
    add("model.checkpoint_file", S["model"]["checkpoint_file_mib"], "MiB", "profile_fp32.json", f"{S['model']['checkpoint_file_bytes']} bytes"); add("model.fp32_weights", S["model"]["fp32_weights_mib"], "MiB", "profile_fp32.json")
    L = S["latency"]
    add("latency.T4.batch1.total_mean", L["T4_gpu_batch1"]["total_ms_mean"], "ms/batch", "eval_metrics.json", "Colab Tesla T4")
    add("latency.T4.batch32.total", "NOT MEASURED", "ms/batch", "-", "requires a T4; command in README")
    for k, nm in (("local_cpu_2threads_batch1", "local_cpu_2thr.batch1"), ("local_cpu_2threads_batch32", "local_cpu_2thr.batch32"), ("local_cpu_4threads_batch1", "local_cpu_4thr.batch1"), ("local_cpu_4threads_batch32", "local_cpu_4thr.batch32")):
        add(f"latency.{nm}.total_median", L[k]["total_ms_median"], "ms/batch", "latency_local_cpu.json", L["local_hardware"]); add(f"latency.{nm}.per_image_median", L[k]["per_image_ms_median"], "ms/image", "latency_local_cpu.json")
    add("memory.training_peak_allocated", S["memory"]["training_peak_allocated_gib"], "GiB", "train_summary.json", "torch.cuda.max_memory_allocated, T4")
    add("memory.gpu_resident_dataset_cache", S["memory"]["gpu_resident_dataset_cache_gib"], "GiB", "train_summary.json"); add("memory.training_peak_excluding_cache", S["memory"]["training_peak_excluding_dataset_cache_gib"], "GiB", "derived")
    with open(os.path.join(R, "checkpoint1_baseline_metrics.csv"), "w", newline="") as f:
        w = csv.writer(f); w.writerow(["metric", "value", "unit", "source_artifact", "note"]); w.writerows(rows)
    print(json.dumps(audit, indent=1)[:2500]); print("AUDIT OK; wrote split_and_metric_audit.json, checkpoint1_baseline_metrics.json/.csv")


if __name__ == "__main__":
    main()
