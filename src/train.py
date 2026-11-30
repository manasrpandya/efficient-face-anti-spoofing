#!/usr/bin/env python
"""FP32 training of MobileNetV3-Small for live/spoof classification.

No AMP/autocast, no FP16/BF16/TF32, no pruning, no quantization. The test ('eval') split is NEVER touched here:
validation = subject-disjoint hold-out of the train partition; threshold + checkpoint selection use validation only.

    python src/train.py --config configs/baseline.yaml                 # full run
    python src/train.py --config configs/baseline.yaml --resume        # resume from last_fp32_resume.pth
    python src/train.py --config configs/baseline.yaml --smoke         # tiny end-to-end check
"""
import argparse
import hashlib
import json
import os
import platform
import random
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import augment, clean_labels, load_images, load_meta, make_splits, to_input
from metrics import best_threshold, summarize
from model import IMAGENET_MEAN, IMAGENET_STD, build_model, count_params, logits


def seed_everything(seed, deterministic):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed); torch.cuda.manual_seed_all(seed)
    # strict FP32: no TF32 shortcuts, no reduced-precision reductions
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest")
    torch.backends.cudnn.deterministic = bool(deterministic)
    torch.backends.cudnn.benchmark = not deterministic


def atomic_save(obj, path):
    tmp = path + ".tmp"
    torch.save(obj, tmp)
    with open(tmp, "rb") as f:
        os.fsync(f.fileno())
    os.replace(tmp, path)


def env_info():
    d = dict(python=platform.python_version(), platform=platform.platform(), torch=torch.__version__,
             torchvision=__import__("torchvision").__version__, numpy=np.__version__, pandas=pd.__version__,
             cuda_available=torch.cuda.is_available(), cudnn=torch.backends.cudnn.version())
    if torch.cuda.is_available():
        p = torch.cuda.get_device_properties(0)
        d.update(gpu=p.name, gpu_mem_gb=round(p.total_memory / 2**30, 2), cuda_runtime=torch.version.cuda,
                 compute_capability=f"{p.major}.{p.minor}")
    d["cpu_count"] = os.cpu_count()
    return d


@torch.no_grad()
def predict(model, imgs_u8, idx, mean, std, bs):
    """P(spoof) for imgs_u8[idx] (FP32 forward). Returns (scores np.float64, mean BCE inputs as raw logits)."""
    model.eval()
    out = []
    for i in range(0, len(idx), bs):
        x = to_input(imgs_u8[idx[i:i + bs]], mean, std)
        out.append(logits(model, x))
    return torch.cat(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/baseline.yaml")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny subset, few steps, own out_dir")
    ap.add_argument("--set", nargs="*", default=[], help="override, e.g. epochs=3 optim.lr=0.001")
    a = ap.parse_args()
    cfg = yaml.safe_load(open(a.config))
    if a.smoke:
        cfg.update(train_subset=6000, epochs=2, max_steps_per_epoch=20, out_dir=cfg["out_dir"] + "_smoke")
    for kv in a.set:
        k, v = kv.split("=", 1); d = cfg
        *ks, last = k.split(".")
        for kk in ks: d = d[kk]
        d[last] = yaml.safe_load(v)
    os.makedirs(cfg["out_dir"], exist_ok=True)
    out = cfg["out_dir"]
    dev = torch.device("cuda")
    seed_everything(cfg["seed"], cfg["deterministic"])
    log_f = open(os.path.join(out, "train_log.txt"), "a")

    def log(*m):
        s = time.strftime("%H:%M:%S ") + " ".join(str(x) for x in m)
        print(s, flush=True); log_f.write(s + "\n"); log_f.flush()

    # ---------------------------------------------------------------- data (train partition only)
    meta = load_meta(cfg["cache_dir"], "train")
    keep, rep = clean_labels(meta)
    tr_idx, va_idx, te_idx, split_rep = make_splits(meta, keep, cfg["val_frac"], cfg["test_frac"], cfg["seed"])
    if cfg["train_subset"]:
        rng = np.random.RandomState(cfg["seed"])
        tr_idx = np.sort(rng.choice(tr_idx, size=min(cfg["train_subset"], len(tr_idx)), replace=False))
        va_idx = np.sort(rng.choice(va_idx, size=min(cfg["train_subset"] // 4, len(va_idx)), replace=False))
    sel = np.sort(np.concatenate([tr_idx, va_idx]))
    t0 = time.time()
    imgs = load_images(cfg["cache_dir"], "train", dev, sel)
    tr_l, va_l = np.searchsorted(sel, tr_idx), np.searchsorted(sel, va_idx)      # local indices into `imgs`
    y_all = torch.as_tensor(meta.label.values[sel], device=dev).float()
    tr_t, va_t = torch.as_tensor(tr_l, device=dev), torch.as_tensor(va_l, device=dev)
    ds_bytes = imgs.numel()
    log(f"loaded {len(sel)} images to GPU in {time.time() - t0:.0f}s ({ds_bytes / 2**30:.2f} GiB); "
        f"train={len(tr_idx)} val={len(va_idx)} test_sd(not loaded)={len(te_idx)} cleaning={rep} split={split_rep}")
    n_live, n_spoof = int((meta.label.values[tr_idx] == 0).sum()), int((meta.label.values[tr_idx] == 1).sum())
    pos_weight = torch.tensor([n_live / n_spoof if cfg["class_weighting"] == "pos_weight" else 1.0], device=dev)
    log(f"train live={n_live} spoof={n_spoof} pos_weight={pos_weight.item():.4f}; "
        f"val live={(meta.label.values[va_idx] == 0).sum()} spoof={(meta.label.values[va_idx] == 1).sum()}")

    # split manifest (paths + labels + assignment only; no pixels)
    man = meta[["image_path", "subject", "label"]].copy()
    man["split"] = "excluded"; man.loc[tr_idx, "split"] = "train"; man.loc[va_idx, "split"] = "val"
    man.loc[te_idx, "split"] = "test_sd"      # subject-disjoint test: held out of training AND selection; evaluate.py only
    man.to_csv(os.path.join(out, "split_manifest_trainpartition.csv.gz"), index=False)
    sub_tr, sub_va, sub_te = (set(meta.subject.values[i]) for i in (tr_idx, va_idx, te_idx))
    assert not (sub_tr & sub_va) and not (sub_tr & sub_te) and not (sub_va & sub_te), "subject overlap between splits!"
    json.dump(dict(cleaning=rep, split=split_rep, n_train=len(tr_idx), n_val=len(va_idx), n_test_sd=len(te_idx), n_train_subjects=len(sub_tr),
                   n_val_subjects=len(sub_va), n_test_sd_subjects=len(sub_te), pairwise_subject_overlap=0, pos_weight=pos_weight.item(), manifest_sha256=hashlib.sha256(
                       "\n".join(man.image_path[tr_idx]).encode()).hexdigest()),
              open(os.path.join(out, "split_summary.json"), "w"), indent=1)
    mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)

    # ---------------------------------------------------------------- model / optim
    model = build_model(cfg["model"]["pretrained"], cfg["model"]["dropout"]).to(dev).float()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    opt = torch.optim.AdamW(model.parameters(), lr=cfg["optim"]["lr"], weight_decay=cfg["optim"]["weight_decay"])
    bs = cfg["batch_size"]
    spe = len(tr_idx) // bs if not cfg["max_steps_per_epoch"] else min(cfg["max_steps_per_epoch"], len(tr_idx) // bs)
    total, warm = cfg["epochs"] * spe, cfg["optim"]["warmup_steps"]
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / warm) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    gen = torch.Generator(device=dev); gen.manual_seed(cfg["seed"])
    start_ep, best, history = 0, dict(val_acer=1e9, val_loss=1e9, epoch=-1), []
    last_p, best_p = os.path.join(out, "last_fp32_resume.pth"), os.path.join(out, "best_fp32.pth")
    if a.resume and os.path.exists(last_p):
        ck = torch.load(last_p, map_location=dev, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["optimizer"]); sched.load_state_dict(ck["scheduler"])
        gen.set_state(ck["gen_state"].cpu()); start_ep, best, history = ck["epoch"] + 1, ck["best"], ck["history"]
        log(f"RESUMED from {last_p} at epoch {start_ep} (best so far {best})")
    json.dump(dict(config=cfg, env=env_info(), n_params=count_params(model)), open(os.path.join(out, "run_info.json"), "w"), indent=1)
    log(f"params={count_params(model):,} steps/epoch={spe} total_steps={total} env={env_info()}")
    torch.cuda.reset_peak_memory_stats()
    train_t0 = time.time() - sum(h["epoch_time_s"] for h in history)

    for ep in range(start_ep, cfg["epochs"]):
        model.train(); te = time.time()
        perm = tr_t[torch.randperm(len(tr_t), device=dev, generator=gen)]
        run_loss, n_seen = torch.zeros((), device=dev), 0
        for s in range(spe):
            bi = perm[s * bs:(s + 1) * bs]
            x = imgs[bi].permute(0, 3, 1, 2).float().div_(255.0)
            if cfg["augment"]:
                x = augment(x, gen)
            x = (x - mean) / std
            loss = F.binary_cross_entropy_with_logits(logits(model, x), y_all[bi], pos_weight=pos_weight)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            run_loss += loss.detach() * len(bi); n_seen += len(bi)
            if not torch.isfinite(loss):
                raise RuntimeError(f"non-finite loss at epoch {ep} step {s}")
        torch.cuda.synchronize(); ep_time = time.time() - te
        train_loss = (run_loss / n_seen).item()
        # ---- validation (subject-disjoint)
        lg = predict(model, imgs, va_t, mean, std, cfg["eval_batch_size"])
        yv = y_all[va_t]
        val_loss = F.binary_cross_entropy_with_logits(lg, yv, pos_weight=pos_weight).item()
        sc, yn = torch.sigmoid(lg).double().cpu().numpy(), yv.cpu().numpy().astype(int)
        thr, acer, eer = best_threshold(yn, sc)
        m = summarize(yn, sc, thr)
        h = dict(epoch=ep, train_loss=train_loss, val_loss=val_loss, val_auc=m["auc"], val_acer=m["acer"], val_apcer=m["apcer"],
                 val_bpcer=m["bpcer"], val_thr=thr, val_eer=eer, val_acer_at_0p5=summarize(yn, sc, 0.5)["acer"],
                 lr=sched.get_last_lr()[0], epoch_time_s=ep_time, peak_gpu_mem_gib=torch.cuda.max_memory_allocated() / 2**30,
                 img_per_s=n_seen / ep_time)
        history.append(h)
        improved = (h["val_acer"], h["val_loss"]) < (best["val_acer"], best["val_loss"])
        if improved:
            best = dict(val_acer=h["val_acer"], val_loss=h["val_loss"], epoch=ep, val_thr=thr, val_auc=h["val_auc"])
            atomic_save(dict(model_state_dict=model.state_dict(), arch="torchvision.mobilenet_v3_small (1-logit head)",
                             config=cfg, epoch=ep, val_metrics=m, val_threshold=thr, mean=IMAGENET_MEAN, std=IMAGENET_STD,
                             res=cfg["res"], positive_class="spoof(1)", note="own FP32 baseline; ImageNet-init only"), best_p)
        atomic_save(dict(model=model.state_dict(), optimizer=opt.state_dict(), scheduler=sched.state_dict(), epoch=ep, best=best,
                         history=history, config=cfg, gen_state=gen.get_state()), last_p)
        pd.DataFrame(history).to_csv(os.path.join(out, "history.csv"), index=False)
        log(f"ep {ep + 1}/{cfg['epochs']} train_loss {train_loss:.4f} val_loss {val_loss:.4f} val_auc {h['val_auc']:.4f} "
            f"val_acer {h['val_acer']:.4f} (apcer {h['val_apcer']:.4f} bpcer {h['val_bpcer']:.4f} thr {thr:.3f}) "
            f"{n_seen / ep_time:.0f} img/s {ep_time:.0f}s peak {h['peak_gpu_mem_gib']:.2f}GiB {'* best' if improved else ''}")

    summary = dict(best=best, epochs_run=len(history), train_time_s=time.time() - train_t0 if not a.resume else sum(h["epoch_time_s"] for h in history),
                   peak_gpu_mem_gib_total=torch.cuda.max_memory_allocated() / 2**30, dataset_on_gpu_gib=ds_bytes / 2**30,
                   images_processed_train=int(sum(spe * bs for _ in history)))
    json.dump(summary, open(os.path.join(out, "train_summary.json"), "w"), indent=1)
    log("DONE", summary)


if __name__ == "__main__":
    main()
