#!/usr/bin/env python
"""EDA over the prepared cache (see data.py). Writes results/eda/{eda_summary.json, eda_report.md, *.png, *.csv}.

Face images are only ever rendered to *local* grids/mean images (git-ignored, never published).
Usage:  python src/eda.py --cache /content/cache --out /content/results/eda
"""
import argparse
import json
import os

import numpy as np
import pandas as pd

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from data import cache_files, clean_labels, load_meta

C = {0: "#2a9d8f", 1: "#e76f51"}
NAMES = {0: "live", 1: "spoof"}


def pct(a, b):
    return round(100.0 * a / b, 3) if b else float("nan")


def grid(cache, split, meta, idx, path, ncol=8, title=""):
    d, stems = cache_files(cache, split)
    shard_of = {s: np.load(os.path.join(d, s + ".npy"), mmap_mode="r") for s in stems}
    tiles = [shard_of[meta.shard[i]][meta.row[i]] for i in idx]
    nrow = int(np.ceil(len(tiles) / ncol))
    fig, ax = plt.subplots(nrow, ncol, figsize=(ncol * 1.5, nrow * 1.5))
    for a in np.atleast_1d(ax).ravel():
        a.axis("off")
    for a, t, i in zip(np.atleast_1d(ax).ravel(), tiles, idx):
        a.imshow(t)
        a.set_title(f"{meta.image_path[i].split('/')[2]}", fontsize=6)
    fig.suptitle(title, fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def mean_images(cache, split, meta, keep, path, n=4000, seed=0):
    d, stems = cache_files(cache, split)
    arrs = {s: np.load(os.path.join(d, s + ".npy"), mmap_mode="r") for s in stems}
    rng = np.random.RandomState(seed)
    fig, ax = plt.subplots(1, 2, figsize=(6, 3.2))
    for c in (0, 1):
        idx = rng.choice(np.flatnonzero((meta.label == c) & keep), size=n, replace=False)
        acc = np.zeros(arrs[stems[0]].shape[1:], np.float64)
        for i in idx:
            acc += arrs[meta.shard[i]][meta.row[i]]
        ax[c].imshow((acc / n).astype(np.uint8)); ax[c].set_title(f"mean {NAMES[c]} (n={n})", fontsize=9); ax[c].axis("off")
    fig.tight_layout(); fig.savefig(path, dpi=110); plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--cache", default="/content/cache")
    ap.add_argument("--out", default="/content/results/eda")
    ap.add_argument("--hf-total-gb", type=float, default=29.99, help="size of all parquet shards on the Hub")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    S = {}
    tr, ev = load_meta(a.cache, "train"), load_meta(a.cache, "eval")
    ktr, rtr = clean_labels(tr)
    kev, rev = clean_labels(ev)
    S["splits"] = {"train": rtr, "eval": rev}

    # ---- size / class distribution (raw and kept)
    for name, m, k in (("train", tr, ktr), ("eval", ev, kev)):
        s = S["splits"][name]
        s["class_counts_raw_label"] = {NAMES.get(int(c), str(c)): int(n) for c, n in m.label.value_counts().items()}
        s["class_counts_kept"] = {NAMES[int(c)]: int(n) for c, n in m[k].label.value_counts().items()}
        s["spoof_fraction_kept"] = round(float((m[k].label == 1).mean()), 4)
        s["labelNames_values"] = {str(c): int(n) for c, n in m.labelNames.value_counts().items()}
        s["missing_crop"] = int(m.missing_crop.sum()); s["missing_orig"] = int(m.missing_orig.sum())
        s["null_values"] = {c: int(m[c].isna().sum()) for c in ["image_path", "label", "labels", "labelNames", "bbox_x"] if m[c].isna().sum()}
        s["n_bbox_per_row"] = {str(c): int(n) for c, n in m.n_bbox.value_counts().items()}
        s["crop_size_values"] = {f"{w}x{h}": int(n) for (w, h), n in m.groupby(["crop_w", "crop_h"]).size().items()}
        s["path_split_values"] = {str(c): int(n) for c, n in m.path_split.value_counts().items()}

    # ---- label conflicts: record, inspect a sample, DO NOT repair
    for name, m in (("train", tr), ("eval", ev)):
        bad = m[(m.label != m.labels) | (m.label != m.path_label) | (m.ok != 1) | (~m.path_ok)]
        bad.drop(columns=["md5"]).head(200).to_csv(os.path.join(a.out, f"label_conflicts_{name}_sample.csv"), index=False)
        S["splits"][name]["conflict_sample_first10"] = bad[["image_path", "label", "labels", "labelNames", "path_label", "ok", "missing_crop"]].head(10).to_dict("records")
        if len(bad):
            grid(a.cache, name, m, bad.index[:16].tolist(), os.path.join(a.out, f"grid_conflicts_{name}.png"), title=f"{name}: label/path conflicts or undecodable (shown, not repaired)")

    # ---- duplicates
    dup = {}
    for name, m in (("train", tr), ("eval", ev)):
        ok = m[m.ok == 1]
        dup[f"{name}_dup_image_path"] = int(m.image_path.duplicated(keep=False).sum())
        dup[f"{name}_dup_md5_rows"] = int(ok.md5.duplicated(keep=False).sum())
        g = ok.groupby("md5").label.nunique()
        dup[f"{name}_md5_groups_with_conflicting_labels"] = int((g > 1).sum())
    cross = set(tr[tr.ok == 1].md5) & set(ev[ev.ok == 1].md5)
    dup["train_eval_shared_md5"] = len(cross)
    dup["train_eval_shared_image_path"] = len(set(tr.image_path) & set(ev.image_path))
    S["duplicates"] = dup

    # ---- subjects / leakage
    st, se = set(tr[ktr].subject), set(ev[kev].subject)
    sub = dict(n_subjects_train=len(st), n_subjects_eval=len(se), overlap=len(st & se),
               train_subject_id_range=[int(min(st)), int(max(st))], eval_subject_id_range=[int(min(se)), int(max(se))])
    for name, m, k in (("train", tr, ktr), ("eval", ev, kev)):
        per = m[k].groupby("subject").size()
        sub[f"{name}_images_per_subject"] = {q: float(per.quantile(v)) for q, v in (("min", 0), ("p25", .25), ("median", .5), ("p75", .75), ("max", 1))}
        mix = m[k].groupby("subject").label.mean()
        sub[f"{name}_subjects_all_spoof"] = int((mix == 1).sum()); sub[f"{name}_subjects_all_live"] = int((mix == 0).sum())
    S["subjects"] = sub

    # ---- shortcut checks: do trivially-measurable stats separate the classes?
    from sklearn.metrics import roc_auc_score
    sc = {}
    for col in ["orig_w", "orig_h", "orig_bytes", "crop_bytes", "bbox_w", "bbox_h", "bbox_score"]:
        d = tr[ktr & (tr[col] > -1)][[col, "label"]].dropna()
        sc[col] = dict(live_median=float(d[d.label == 0][col].median()), spoof_median=float(d[d.label == 1][col].median()),
                       single_feature_auc=round(float(roc_auc_score(d.label, d[col])), 4))
    d = tr[ktr].assign(aspect=lambda x: x.orig_w / x.orig_h.clip(lower=1))
    sc["orig_aspect"] = dict(single_feature_auc=round(float(roc_auc_score(d.label, d.aspect)), 4))
    S["shortcut_metadata_auc"] = sc

    # ---- storage
    S["storage"] = dict(hub_parquet_total_gb=a.hf_total_gb, train_crop_jpeg_gb=round(tr.crop_bytes.sum() / 1e9, 2),
                        train_orig_jpeg_gb=round(tr.orig_bytes.sum() / 1e9, 2), eval_crop_jpeg_gb=round(ev.crop_bytes.sum() / 1e9, 2),
                        cache_res=int(np.load(os.path.join(*cache_files(a.cache, "eval")[:1], cache_files(a.cache, "eval")[1][0] + ".npy"), mmap_mode="r").shape[1]),
                        cache_gb_train_uint8=round(len(tr) * 128 * 128 * 3 / 1e9, 2))

    # ---- charts
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    for a_, (name, m, k) in zip(ax[:2], (("train", tr, ktr), ("eval", ev, kev))):
        vc = m[k].label.value_counts().sort_index()
        a_.bar([NAMES[i] for i in vc.index], vc.values, color=[C[i] for i in vc.index])
        for i, v in enumerate(vc.values): a_.text(i, v, f"{v:,}\n({pct(v, vc.sum())}%)", ha="center", va="bottom", fontsize=8)
        a_.set_title(f"{name}: class distribution (kept)"); a_.set_ylim(0, vc.max() * 1.25)
    rows = [("train", rtr), ("eval", rev)]
    ax[2].bar([r[0] for r in rows], [r[1]["dropped"] for r in rows], color="#6c757d")
    for i, (_, r) in enumerate(rows): ax[2].text(i, r["dropped"], f"{r['dropped']} ({pct(r['dropped'], r['n'])}%)", ha="center", va="bottom", fontsize=8)
    ax[2].set_title("records excluded by cleaning rule"); fig.tight_layout(); fig.savefig(os.path.join(a.out, "class_distribution.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 4, figsize=(16, 3.4))
    for c in (0, 1):
        d = tr[ktr & (tr.label == c)]
        ax[0].hist(d.orig_w.clip(upper=1500), bins=50, alpha=.6, color=C[c], label=NAMES[c]); ax[1].hist(d.orig_h.clip(upper=2000), bins=50, alpha=.6, color=C[c])
        ax[2].hist(np.log10(d.orig_bytes.clip(lower=1)), bins=50, alpha=.6, color=C[c]); ax[3].hist(d.bbox_score.dropna(), bins=50, alpha=.6, color=C[c])
    for a_, t in zip(ax, ["original width (px, clipped)", "original height (px, clipped)", "log10 original JPEG bytes", "face-detector bbox score"]): a_.set_title(t, fontsize=9)
    ax[0].legend(); fig.tight_layout(); fig.savefig(os.path.join(a.out, "image_stats_by_class.png"), dpi=120); plt.close(fig)

    fig, ax = plt.subplots(1, 3, figsize=(13, 3.4))
    for a_, (name, m, k) in zip(ax[:2], (("train", tr, ktr), ("eval", ev, kev))):
        a_.hist(m[k].groupby("subject").size(), bins=40, color="#457b9d"); a_.set_title(f"{name}: images per subject"); a_.set_xlabel("images"); a_.set_ylabel("subjects")
    ax[2].hist(tr[ktr].subject, bins=60, alpha=.6, label="train", color="#457b9d"); ax[2].hist(ev[kev].subject, bins=60, alpha=.6, label="eval", color="#e9c46a")
    ax[2].set_title("subject-ID ranges (disjoint?)"); ax[2].legend(); fig.tight_layout(); fig.savefig(os.path.join(a.out, "subjects.png"), dpi=120); plt.close(fig)

    # ---- local-only visuals
    rng = np.random.RandomState(0)
    for c in (0, 1):
        grid(a.cache, "train", tr, rng.choice(np.flatnonzero((tr.label == c) & ktr), 16, replace=False).tolist(), os.path.join(a.out, f"grid_samples_{NAMES[c]}.png"), ncol=8, title=f"train samples: {NAMES[c]} (128x128 cache; local only)")
    mean_images(a.cache, "train", tr, ktr, os.path.join(a.out, "mean_images.png"))

    json.dump(S, open(os.path.join(a.out, "eda_summary.json"), "w"), indent=2, default=str)
    write_report(S, os.path.join(a.out, "eda_report.md"))
    print(json.dumps(S, indent=1, default=str)[:6000])


def write_report(S, path):
    L = ["# EDA report (auto-generated by src/eda.py from the prepared cache)\n"]
    for n in ("train", "eval"):
        s = S["splits"][n]
        L += [f"## Split `{n}`", f"- rows: **{s['n']:,}**; kept after cleaning rule: **{s['kept']:,}**; dropped: **{s['dropped']:,}**",
              f"- label != labels: {s['label_vs_labels']}; label != path-derived: {s['label_vs_path']}; undecodable/missing crop: {s['undecodable']}; unparsable path: {s['bad_path']}",
              f"- missing cropped_image: {s['missing_crop']}; missing original image: {s['missing_orig']}",
              f"- kept class counts: {s['class_counts_kept']} (spoof fraction {s['spoof_fraction_kept']})",
              f"- crop sizes: {s['crop_size_values']}; path split tokens: {s['path_split_values']}", ""]
    L += ["## Duplicates", "```", json.dumps(S["duplicates"], indent=1), "```", "## Subjects / leakage", "```", json.dumps(S["subjects"], indent=1), "```",
          "## Single-metadata-feature AUC (shortcut check; 0.5 = no signal)", "```", json.dumps(S["shortcut_metadata_auc"], indent=1), "```",
          "## Storage", "```", json.dumps(S["storage"], indent=1), "```"]
    open(path, "w").write("\n".join(L))


if __name__ == "__main__":
    main()
