#!/usr/bin/env python
"""Evaluate best_fp32.pth: validation-selected threshold -> untouched test ('eval') split, plus efficiency numbers.

    python src/evaluate.py --run /content/runs/baseline --cache /content/cache
The threshold is (re)derived on the validation hold-out ONLY and applied unchanged to the test set.
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import pandas as pd
import torch

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.metrics import roc_curve

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import clean_labels, load_images, load_meta, to_input
from metrics import best_threshold, summarize
from model import IMAGENET_MEAN, IMAGENET_STD, build_model, count_params, logits


@torch.no_grad()
def scores_for(model, imgs, mean, std, bs=1024):
    model.eval()
    return torch.cat([torch.sigmoid(logits(model, to_input(imgs[i:i + bs], mean, std))) for i in range(0, len(imgs), bs)]).double().cpu().numpy()


@torch.no_grad()
def latency(model, res, device, bs, reps, warm, threads=None):
    if threads: torch.set_num_threads(threads)
    m = model.to(device).eval(); x = torch.randn(bs, 3, res, res, device=device)
    for _ in range(warm): m(x)
    ts = []
    for _ in range(reps):
        if device == "cuda": torch.cuda.synchronize()
        t = time.perf_counter(); m(x)
        if device == "cuda": torch.cuda.synchronize()
        ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    return dict(batch=bs, device=device, mean_ms=float(ts.mean()), median_ms=float(np.median(ts)), p95_ms=float(np.percentile(ts, 95)),
                throughput_img_s=float(bs / (ts.mean() / 1000)))


def gmacs(model, res):
    from torch.utils.flop_counter import FlopCounterMode
    model = model.cpu().eval()
    with FlopCounterMode(display=False) as fc:
        model(torch.randn(1, 3, res, res))
    return fc.get_total_flops() / 2 / 1e9      # FLOPs counter counts 2*MAC


def plot_all(out, hist, val, test, hf, thr, test_m):
    fig, ax = plt.subplots(1, 3, figsize=(15, 3.8))
    ax[0].plot(hist.epoch + 1, hist.train_loss, label="train (weighted BCE)"); ax[0].plot(hist.epoch + 1, hist.val_loss, label="val (weighted BCE)")
    ax[0].set_xlabel("epoch"); ax[0].set_title("loss"); ax[0].legend()
    ax[1].plot(hist.epoch + 1, hist.val_acer, label="val ACER"); ax[1].plot(hist.epoch + 1, hist.val_apcer, label="val APCER"); ax[1].plot(hist.epoch + 1, hist.val_bpcer, label="val BPCER")
    ax[1].set_xlabel("epoch"); ax[1].set_title("validation error rates (val-optimal thr)"); ax[1].legend()
    ax[2].plot(hist.epoch + 1, hist.val_auc); ax[2].set_title("validation ROC-AUC"); ax[2].set_xlabel("epoch")
    fig.tight_layout(); fig.savefig(os.path.join(out, "training_curves.png"), dpi=120); plt.close(fig)

    (yv, sv), (yt, st), (yh, sh) = val, test, hf
    fig, ax = plt.subplots(1, 3, figsize=(15, 4))
    for (y, s, n, c) in ((yv, sv, "validation", "#457b9d"), (yt, st, "subject-disjoint test", "#e76f51"), (yh, sh, "HF eval (subject-overlap)", "#6a994e")):
        fpr, tpr, _ = roc_curve(y, s); ax[0].plot(fpr, tpr, label=n, color=c)
    ax[0].plot([0, 1], [0, 1], "k:", lw=.7); ax[0].set_xlabel("BPCER (live rejected)"); ax[0].set_ylabel("1 - APCER (spoof detected)"); ax[0].set_title("ROC (spoof = positive)"); ax[0].legend()
    ax[1].hist(st[yt == 0], bins=60, alpha=.6, label="live", color="#2a9d8f"); ax[1].hist(st[yt == 1], bins=60, alpha=.6, label="spoof", color="#e76f51")
    ax[1].axvline(thr, color="k", ls="--", label=f"val thr {thr:.3f}"); ax[1].set_yscale("log"); ax[1].set_title("subject-disjoint test: P(spoof) by class"); ax[1].legend()
    tp, tn, fp, fn = [test_m[k] for k in ("tp", "tn", "fp", "fn")]
    cm = np.array([[tn, fp], [fn, tp]]); ax[2].imshow(cm, cmap="Blues")
    for i in range(2):
        for j in range(2): ax[2].text(j, i, f"{cm[i, j]:,}\n({100 * cm[i, j] / cm[i].sum():.2f}% of row)", ha="center", va="center", fontsize=9, color="k" if cm[i, j] < cm.max() / 2 else "w")
    ax[2].set_xticks([0, 1], ["pred live", "pred spoof"]); ax[2].set_yticks([0, 1], ["true live", "true spoof"]); ax[2].set_title("SD-test confusion @ val threshold")
    fig.tight_layout(); fig.savefig(os.path.join(out, "test_plots.png"), dpi=120); plt.close(fig)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", default="/content/runs/baseline")
    ap.add_argument("--cache", default="/content/cache")
    ap.add_argument("--ckpt", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no-latency", action="store_true")
    a = ap.parse_args()
    out = a.out or os.path.join(a.run, "eval"); os.makedirs(out, exist_ok=True)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    ckp = a.ckpt or os.path.join(a.run, "best_fp32.pth")
    ck = torch.load(ckp, map_location="cpu", weights_only=False)
    cfg, res = ck["config"], ck["res"]
    model = build_model(pretrained=False, dropout=cfg["model"]["dropout"]); model.load_state_dict(ck["model_state_dict"]); model = model.to(dev).float().eval()
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
    R = dict(checkpoint=os.path.basename(ckp), best_epoch=ck["epoch"] + 1)

    # ---- validation: threshold selection (validation data ONLY)
    man = pd.read_csv(os.path.join(a.run, "split_manifest_trainpartition.csv.gz"))
    tr_meta = load_meta(a.cache, "train")
    assert (man.image_path.values == tr_meta.image_path.values).all(), "manifest/cache row order mismatch"
    va_idx = np.flatnonzero((man.split == "val").values)
    sub = cfg.get("train_subset")
    imgs_v = load_images(a.cache, "train", dev, va_idx); yv = tr_meta.label.values[va_idx].astype(int)
    sv = scores_for(model, imgs_v, mean, std); del imgs_v
    thr, v_acer, v_eer = best_threshold(yv, sv)
    R["threshold_from_validation"] = thr
    R["threshold_stored_in_ckpt"] = ck["val_threshold"]
    R["validation"] = summarize(yv, sv, thr); R["validation_at_0p5"] = summarize(yv, sv, 0.5)

    # ---- (A) subject-disjoint test (held out of train AND validation; from the train partition) -- PRIMARY
    te_idx = np.flatnonzero((man.split == "test_sd").values)
    imgs = load_images(a.cache, "train", dev, te_idx); y_sd = tr_meta.label.values[te_idx].astype(int)
    s_sd = scores_for(model, imgs, mean, std); del imgs
    R["test_sd"] = summarize(y_sd, s_sd, thr); R["test_sd_at_0p5"] = summarize(y_sd, s_sd, 0.5)       # FIXED validation threshold
    R["test_sd_n"] = dict(n=len(te_idx), live=int((y_sd == 0).sum()), spoof=int((y_sd == 1).sum()), n_subjects=int(tr_meta.subject.values[te_idx].size and len(set(tr_meta.subject.values[te_idx]))))
    # ---- (B) official HF 'eval' split (NOT subject-disjoint from train: see EDA) -- secondary
    te = load_meta(a.cache, "eval"); keep, rep = clean_labels(te)
    ti = np.flatnonzero(keep.values)
    imgs = load_images(a.cache, "eval", dev, ti); yt = te.label.values[ti].astype(int)
    st = scores_for(model, imgs, mean, std); del imgs
    test_m = summarize(yt, st, thr)
    R["test_hf_eval"] = test_m; R["test_hf_eval_at_0p5"] = summarize(yt, st, 0.5)
    R["test_hf_eval_cleaning"] = rep; R["test_hf_eval_n"] = dict(n=int(len(ti)), live=int((yt == 0).sum()), spoof=int((yt == 1).sum()))
    # ---- leakage probes (reporting only)
    trk, _ = clean_labels(tr_meta)
    shared = te.md5.iloc[ti].isin(set(tr_meta.md5[trk])).values
    tr_sub = set(tr_meta.subject.values[(man.split == "train").values])
    sub_ov = np.array([x in tr_sub for x in te.subject.iloc[ti].values])
    R["leakage"] = dict(hf_eval_rows_with_md5_in_train_partition=int(shared.sum()), hf_eval_rows_whose_subject_in_train=int(sub_ov.sum()),
                        hf_eval_rows_total=int(len(ti)))
    if shared.any() and (~shared).sum() > 100:
        R["leakage"]["hf_eval_excluding_md5_dups"] = summarize(yt[~shared], st[~shared], thr)
    # ---- diagnostic: how does the model score the label/path CONFLICT records we excluded? (not used for anything)
    conf_hf = np.flatnonzero((~keep.values) & (te.ok.values == 1))
    if len(conf_hf):
        imgs = load_images(a.cache, "eval", dev, conf_hf); sc = scores_for(model, imgs, mean, std); del imgs
        R["excluded_conflicts_hf_eval"] = dict(n=int(len(conf_hf)), label_values=sorted(set(te.label.values[conf_hf].tolist())),
                                               path_label_values=sorted(set(te.path_label.values[conf_hf].tolist())),
                                               frac_scored_spoof_at_val_thr=float((sc >= thr).mean()), median_p_spoof=float(np.median(sc)))
    pd.DataFrame(dict(image_path=te.image_path.iloc[ti].values, label=yt, p_spoof=st)).to_csv(os.path.join(out, "test_hf_eval_scores.csv.gz"), index=False)
    pd.DataFrame(dict(image_path=tr_meta.image_path.values[te_idx], label=y_sd, p_spoof=s_sd)).to_csv(os.path.join(out, "test_sd_scores.csv.gz"), index=False)
    pd.DataFrame(dict(label=yv, p_spoof=sv)).to_csv(os.path.join(out, "val_scores.csv.gz"), index=False)

    # ---- efficiency
    torch.save(model.state_dict(), os.path.join(out, "_sd_tmp.pth")); sd_size = os.path.getsize(os.path.join(out, "_sd_tmp.pth")); os.remove(os.path.join(out, "_sd_tmp.pth"))
    R["model"] = dict(params=count_params(model), params_fp32_bytes=count_params(model) * 4, state_dict_file_bytes=sd_size,
                      state_dict_file_mb=round(sd_size / 2**20, 3), best_ckpt_file_mb=round(os.path.getsize(ckp) / 2**20, 3),
                      gmacs_per_image=round(gmacs(build_model(False, 0.2), res), 4), input_res=res,
                      all_params_fp32=all(p.dtype == torch.float32 for p in model.parameters()))
    if not a.no_latency:
        model = model.to(dev)
        lat = {}
        if dev.type == "cuda":
            lat["gpu_batch1"] = latency(model, res, "cuda", 1, 300, 50); lat["gpu_batch256"] = latency(model, res, "cuda", 256, 30, 5)
            R["gpu_name"] = torch.cuda.get_device_name(0)
        lat["cpu_batch1_2threads"] = latency(model.cpu(), res, "cpu", 1, 100, 10, threads=2)
        R["latency_fp32"] = lat; R["cpu_count"] = os.cpu_count()
    ts_p = os.path.join(a.run, "train_summary.json")
    if os.path.exists(ts_p): R["training"] = json.load(open(ts_p))
    json.dump(R, open(os.path.join(out, "eval_metrics.json"), "w"), indent=2)
    hp = os.path.join(a.run, "history.csv")
    if os.path.exists(hp): plot_all(out, pd.read_csv(hp), (yv, sv), (y_sd, s_sd), (yt, st), thr, R["test_sd"])
    print(json.dumps({k: R[k] for k in ("threshold_from_validation", "validation", "test_sd", "test_sd_at_0p5", "test_hf_eval", "test_hf_eval_at_0p5", "leakage", "excluded_conflicts_hf_eval", "model") if k in R}, indent=1))
    if "latency_fp32" in R: print(json.dumps(R["latency_fp32"], indent=1))
