#!/usr/bin/env python
"""Data utilities for the FAS baseline.

Two responsibilities
--------------------
1. `prepare`  : stream the approved HF dataset (nguyenkhoa/antispoofing-1) shard by shard,
                decode ONLY the supplied `cropped_image` (224x224 face crop), resize it to
                RES x RES, and store it as a uint8 .npy cache + a per-row metadata parquet.
                Each shard is downloaded, processed, then deleted, so peak raw-disk use is
                a few shards, and the job is resumable (finished shards are skipped).
2. helpers    : parse labels / subject IDs from `image_path`, load the cache into (GPU)
                memory, build subject-disjoint splits, and GPU-side augmentation.

Usage (on the Colab VM):
    python src/data.py prepare --split eval  --res 128 --out /content/cache
    python src/data.py prepare --split train --res 128 --out /content/cache --workers 2
"""
import argparse
import hashlib
import io
import os
import re
import sys
import time
from concurrent.futures import ProcessPoolExecutor

import numpy as np
import pandas as pd

REPO = "nguyenkhoa/antispoofing-1"
# Data/<split>/<subject_id>/<live|spoof>/<file>.jpg
PATH_RE = re.compile(r"^Data/(?P<psplit>[^/]+)/(?P<subject>\d+)/(?P<pcls>live|spoof)/(?P<file>[^/]+)$")
CLASS_FROM_PATH = {"live": 0, "spoof": 1}          # 0 = live/genuine, 1 = spoof/attack
READ_COLS = ["image_path", "label", "labels", "labelNames", "bbox", "cropped_image", "image"]


# --------------------------------------------------------------------------- prepare
def _img_header(b):
    """(w, h) from the JPEG header only (no pixel decode)."""
    from PIL import Image
    try:
        with Image.open(io.BytesIO(b)) as im:
            return im.size
    except Exception:
        return (-1, -1)


def _process_shard(job):
    """Download one parquet shard, build the uint8 cache + metadata, delete the raw shard."""
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download
    from PIL import Image

    split, fname, out_dir, raw_dir, res = job
    stem = os.path.splitext(os.path.basename(fname))[0]
    npy_path = os.path.join(out_dir, split, f"{stem}.npy")
    meta_path = os.path.join(out_dir, split, f"{stem}.meta.parquet")
    if os.path.exists(npy_path) and os.path.exists(meta_path):
        return stem, "skipped", 0, 0.0
    os.makedirs(os.path.dirname(npy_path), exist_ok=True)
    t0 = time.time()
    local = hf_hub_download(REPO, fname, repo_type="dataset", local_dir=raw_dir)
    t_dl = time.time() - t0
    pf = pq.ParquetFile(local)
    n = pf.metadata.num_rows
    arr = np.zeros((n, res, res, 3), dtype=np.uint8)
    recs, i = [], 0
    for batch in pf.iter_batches(batch_size=100, columns=READ_COLS):
        for r in batch.to_pylist():
            # missing/null image structs occur in the dataset: flag them, never crash or fabricate pixels
            cb = (r["cropped_image"] or {}).get("bytes") or b""
            ob = (r["image"] or {}).get("bytes") or b""
            miss_crop, miss_orig = int(len(cb) == 0), int(len(ob) == 0)
            ok = 1
            try:
                im = Image.open(io.BytesIO(cb)).convert("RGB")
                cw, ch = im.size
                if im.size != (res, res):
                    im = im.resize((res, res), Image.BILINEAR)   # PIL bilinear is antialiased
                arr[i] = np.asarray(im)
            except Exception:
                ok, cw, ch = 0, -1, -1
            ow, oh = _img_header(ob)
            bb = r["bbox"][0] if r["bbox"] else [np.nan] * 5
            recs.append(dict(
                shard=stem, row=i, image_path=r["image_path"], label=r["label"], labels=r["labels"],
                labelNames=r["labelNames"], bbox_x=bb[0], bbox_y=bb[1], bbox_w=bb[2], bbox_h=bb[3],
                bbox_score=bb[4] if len(bb) > 4 else np.nan, n_bbox=len(r["bbox"] or []),
                crop_w=cw, crop_h=ch, crop_bytes=len(cb), orig_w=ow, orig_h=oh, orig_bytes=len(ob),
                missing_crop=miss_crop, missing_orig=miss_orig,
                md5=hashlib.md5(cb).hexdigest(), ok=ok))
            i += 1
    assert i == n, (i, n)
    meta = pd.DataFrame(recs)
    # atomic writes: tmp + rename, so a killed run never leaves a half-written shard
    np.save(npy_path + ".tmp.npy", arr)
    meta.to_parquet(meta_path + ".tmp")
    os.replace(npy_path + ".tmp.npy", npy_path)
    os.replace(meta_path + ".tmp", meta_path)
    os.remove(local)
    return stem, "done", n, time.time() - t0 - t_dl


def prepare(split, res, out_dir, raw_dir, workers, limit):
    from huggingface_hub import HfApi
    files = sorted(f for f in HfApi().list_repo_files(REPO, repo_type="dataset")
                   if f.startswith(f"data/{split}-") and f.endswith(".parquet"))
    if limit:
        files = files[:limit]
    print(f"[prepare] split={split} shards={len(files)} res={res} workers={workers}", flush=True)
    jobs = [(split, f, out_dir, raw_dir, res) for f in files]
    t0, done_rows = time.time(), 0
    with ProcessPoolExecutor(workers) as ex:
        for k, (stem, status, n, dec_s) in enumerate(ex.map(_process_shard, jobs), 1):
            done_rows += n
            print(f"[prepare] {k}/{len(files)} {stem} {status} rows={n} decode_s={dec_s:.0f} "
                  f"elapsed={time.time() - t0:.0f}s", flush=True)
    print(f"[prepare] finished {split}: {done_rows} new rows in {time.time() - t0:.0f}s", flush=True)


# --------------------------------------------------------------------------- loading
def cache_files(cache_dir, split):
    d = os.path.join(cache_dir, split)
    stems = sorted(f[:-len(".meta.parquet")] for f in os.listdir(d) if f.endswith(".meta.parquet"))
    return d, stems


def load_meta(cache_dir, split):
    """Concatenate per-shard metadata (same order as images in `load_images`) and add path-derived fields."""
    d, stems = cache_files(cache_dir, split)
    meta = pd.concat([pd.read_parquet(os.path.join(d, s + ".meta.parquet")) for s in stems], ignore_index=True)
    m = meta["image_path"].str.extract(PATH_RE)
    meta["path_ok"] = m["subject"].notna()
    meta["subject"] = pd.to_numeric(m["subject"], errors="coerce").fillna(-1).astype(int)
    meta["path_split"] = m["psplit"]
    meta["path_label"] = m["pcls"].map(CLASS_FROM_PATH).fillna(-1).astype(int)
    return meta


def load_images(cache_dir, split, device="cpu", indices=None):
    """Load the uint8 cache as an [N,H,W,3] tensor on `device`, shard by shard (no big CPU copy).
    `indices` (optional, ascending global row ids) loads only those rows; output is aligned to `indices`."""
    import torch
    d, stems = cache_files(cache_dir, split)
    sizes = [np.load(os.path.join(d, s + ".npy"), mmap_mode="r").shape for s in stems]
    offs = np.concatenate([[0], np.cumsum([s[0] for s in sizes])])
    n_all, (_, h, w, c) = int(offs[-1]), sizes[0]
    sel = np.arange(n_all) if indices is None else np.asarray(indices)
    assert (np.diff(sel) > 0).all(), "indices must be strictly ascending"
    out = torch.empty((len(sel), h, w, c), dtype=torch.uint8, device=device)
    o = 0
    for k, s in enumerate(stems):
        lo, hi = np.searchsorted(sel, [offs[k], offs[k + 1]])
        if hi > lo:
            arr = np.load(os.path.join(d, s + ".npy"), mmap_mode="r")
            out[o:o + (hi - lo)] = torch.from_numpy(np.ascontiguousarray(arr[sel[lo:hi] - offs[k]])).to(device)
            o += hi - lo
    return out


def clean_labels(meta):
    """Return (keep_mask, conflict_report). Rule (documented in docs/experiment_notes.md):
    a record is kept iff the image decoded, the path parses, and ALL of label / labels /
    path-derived label agree. Everything else is excluded and counted - never silently relabelled."""
    agree = (meta["label"] == meta["labels"]) & (meta["label"] == meta["path_label"])
    keep = agree & (meta["ok"] == 1) & meta["path_ok"] & meta["label"].isin([0, 1])
    rep = dict(n=len(meta), kept=int(keep.sum()), dropped=int((~keep).sum()),
               label_vs_labels=int((meta["label"] != meta["labels"]).sum()),
               label_vs_path=int((meta["label"] != meta["path_label"]).sum()),
               undecodable=int((meta["ok"] != 1).sum()), bad_path=int((~meta["path_ok"]).sum()))
    return keep, rep


def make_splits(meta, keep, val_frac, test_frac, seed):
    """Subject-disjoint train / val / test_sd split of the (cleaned) training partition.
    Subjects are drawn once (seeded); val and test_sd rows whose crop is byte-identical (md5) to a training row
    are dropped so exact duplicates cannot leak across splits. Returns (tr_idx, va_idx, te_idx, report)."""
    subs = np.sort(meta.loc[keep, "subject"].unique())
    perm = np.random.RandomState(seed).permutation(subs)
    nv, nt = int(round(len(subs) * val_frac)), int(round(len(subs) * test_frac))
    val_s, te_s = set(perm[:nv].tolist()), set(perm[nv:nv + nt].tolist())
    is_val, is_te = keep & meta.subject.isin(val_s), keep & meta.subject.isin(te_s)
    is_tr = keep & ~is_val & ~is_te
    dup = meta.md5.isin(set(meta.md5[is_tr]))
    rep = dict(n_subjects=len(subs), n_val_subjects=nv, n_test_sd_subjects=nt, val_dropped_md5_dup=int((is_val & dup).sum()),
               test_sd_dropped_md5_dup=int((is_te & dup).sum()))
    is_val, is_te = is_val & ~dup, is_te & ~dup
    return np.flatnonzero(is_tr.values), np.flatnonzero(is_val.values), np.flatnonzero(is_te.values), rep


# --------------------------------------------------------------------------- GPU-side aug
def to_input(x_u8, mean, std):
    """uint8 NHWC -> normalised float32 NCHW (FP32 throughout)."""
    x = x_u8.permute(0, 3, 1, 2).float().div_(255.0)
    return (x - mean) / std


def augment(x, gen=None):
    """x: float32 NCHW in [0,1] (before normalisation). Random hflip + small affine (scale/translate)
    + brightness/contrast jitter. Pure tensor ops on the GPU, deterministic given the generator."""
    import torch
    import torch.nn.functional as F
    b, dev = x.shape[0], x.device
    flip = (torch.rand(b, device=dev, generator=gen) < 0.5).float() * 2 - 1          # -1 => flip
    scale = 1 + (torch.rand(b, device=dev, generator=gen) - 0.5) * 0.2                # 0.9..1.1
    tx = (torch.rand(b, device=dev, generator=gen) - 0.5) * 0.12
    ty = (torch.rand(b, device=dev, generator=gen) - 0.5) * 0.12
    theta = torch.zeros(b, 2, 3, device=dev)
    theta[:, 0, 0], theta[:, 1, 1] = flip / scale, 1 / scale
    theta[:, 0, 2], theta[:, 1, 2] = tx, ty
    grid = F.affine_grid(theta, list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="reflection", align_corners=False)
    br = 1 + (torch.rand(b, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.4
    ct = 1 + (torch.rand(b, 1, 1, 1, device=dev, generator=gen) - 0.5) * 0.4
    m = x.mean(dim=(1, 2, 3), keepdim=True)
    return ((x - m) * ct + m * br).clamp_(0, 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--split", choices=["train", "eval"], required=True)
    p.add_argument("--res", type=int, default=128)
    p.add_argument("--out", default="/content/cache")
    p.add_argument("--raw", default="/content/raw")
    p.add_argument("--workers", type=int, default=2)
    p.add_argument("--limit", type=int, default=0, help="only first N shards (smoke tests)")
    a = ap.parse_args()
    if a.cmd == "prepare":
        prepare(a.split, a.res, a.out, a.raw, a.workers, a.limit)
