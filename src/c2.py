#!/usr/bin/env python
"""Checkpoint 2 experiments: Baseline B (pruning), C (FP16 / INT8 PTQ / INT8 QAT), D (coresets). One resumable driver.

    python src/c2.py run --exps prune_u50,prune_u75,... --cache /content/cache --manifest <manifest.csv.gz> --out /content/runs/c2
    python src/c2.py bench --out /content/runs/c2            # latency / memory per saved artifact (no dataset)
Each experiment writes <out>/<exp_id>/result.json (+ model.pth); finished experiments are skipped on re-run.
Partitions come ONLY from the Checkpoint-1 manifest (D_train / D_val / D_test = split train / val / test_sd).
Rules: D_train -> training, coreset features, calibration samples; D_val -> epoch/checkpoint selection and the decision threshold;
D_test -> evaluated once per finished experiment (final selected checkpoint), never used for any choice.
"""
import argparse
import copy
import hashlib
import json
import os
import resource
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import augment, load_images, load_meta, to_input
from metrics import best_threshold, summarize
from model import IMAGENET_MEAN, IMAGENET_STD, build_model, count_params

FP32_THR = 0.31832557916641235        # Baseline-A validation threshold (diagnostic only)
SEED = 42
RES = 128


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""): h.update(b)
    return h.hexdigest()


def seed_all(seed=SEED):
    import random
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    torch.set_float32_matmul_precision("highest"); torch.backends.cudnn.deterministic = True; torch.backends.cudnn.benchmark = False


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


# ----------------------------------------------------------------------------------------------- data
class Ctx:
    pass


def load_ctx(cache, manifest, device, synthetic=0):
    """GPU-resident uint8 images for D_train/D_val/D_test (model-independent data cache; excluded from model memory numbers)."""
    c = Ctx(); c.dev = torch.device(device)
    man = pd.read_csv(manifest)
    if synthetic:      # smoke test only: random pixels, same index structure
        rs = np.random.RandomState(0); man = man.iloc[:synthetic * 3].copy(); man["split"] = ["train"] * synthetic + ["val"] * synthetic + ["test_sd"] * synthetic
        man["label"] = rs.randint(0, 2, len(man)); man["subject"] = rs.randint(0, 50, len(man))
        meta = man.copy(); imgs = torch.from_numpy(rs.randint(0, 255, (len(man), RES, RES, 3), dtype=np.uint8)).to(c.dev); sel = np.arange(len(man))
    else:
        meta = load_meta(cache, "train")
        assert (man.image_path.values == meta.image_path.values).all(), "manifest/cache row order mismatch"
        assert (man.label.values == meta.label.values).all()
        sel = np.flatnonzero(man.split.isin(["train", "val", "test_sd"]).values)
        imgs = load_images(cache, "train", c.dev, sel)
    c.man, c.imgs, c.sel = man, imgs, sel
    c.idx = {}
    for s, k in (("train", "tr"), ("val", "va"), ("test_sd", "te")):
        rows = np.flatnonzero((man.split == s).values)
        c.idx[k] = torch.as_tensor(np.searchsorted(sel, rows), device=c.dev)
        c.idx[k + "_rows"] = rows
    c.y = torch.as_tensor(man.label.values[sel], device=c.dev).float()
    c.subject = man.subject.values[sel]
    c.dataset_bytes = imgs.numel()
    c.mean = torch.tensor(IMAGENET_MEAN, device=c.dev).view(1, 3, 1, 1); c.std = torch.tensor(IMAGENET_STD, device=c.dev).view(1, 3, 1, 1)
    log(f"ctx: D_train={len(c.idx['tr'])} D_val={len(c.idx['va'])} D_test={len(c.idx['te'])} dataset_on_device={c.dataset_bytes / 2**30:.2f} GiB")
    return c


@torch.no_grad()
def scores(model, c, idx_t, kind="gpu", bs=1024):
    """P(spoof) for images idx_t. kind: gpu fp32 | half (fp16 model) | cpu (any CPU model, incl. INT8)."""
    model.eval(); out = []
    for i in range(0, len(idx_t), bs):
        x = c.imgs[idx_t[i:i + bs]]
        if kind == "cpu":
            x = to_input(x.cpu(), c.mean.cpu(), c.std.cpu())
        else:
            x = to_input(x, c.mean, c.std)
            if kind == "half": x = x.half()
        out.append(model(x).reshape(-1).float().cpu())
    return torch.sigmoid(torch.cat(out)).double().numpy()


def full_eval(c, sv, st):
    """Threshold from D_val only; D_test at that threshold (primary) and at the FP32 Baseline-A threshold (diagnostic)."""
    yv, yt = c.y[c.idx["va"]].cpu().numpy().astype(int), c.y[c.idx["te"]].cpu().numpy().astype(int)
    thr, _, _ = best_threshold(yv, sv)
    return dict(threshold=thr, val=summarize(yv, sv, thr), test=summarize(yt, st, thr),
                val_at_fp32_thr=summarize(yv, sv, FP32_THR), test_at_fp32_thr=summarize(yt, st, FP32_THR))


def macs_of(model):
    from torch.utils.flop_counter import FlopCounterMode
    m = copy.deepcopy(model).float().cpu().eval()
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        m(torch.randn(1, 3, RES, RES))
    return int(fc.get_total_flops() // 2)


def macs_density(model):
    """THEORETICAL MACs if zero weights were skipped: per-layer MACs x (non-zero weights / weights). Not a hardware measurement."""
    m = copy.deepcopy(model).float().cpu().eval(); tot = [0.0]; hs = []
    def mk(kind):
        def h(mod, i, o):
            macs = (o.numel() // o.shape[0] * (mod.in_channels // mod.groups) * mod.kernel_size[0] * mod.kernel_size[1]) if kind == "conv" else mod.in_features * mod.out_features
            tot[0] += macs * float((mod.weight != 0).float().mean())
        return h
    for mod in m.modules():
        if isinstance(mod, nn.Conv2d): hs.append(mod.register_forward_hook(mk("conv")))
        elif isinstance(mod, nn.Linear): hs.append(mod.register_forward_hook(mk("lin")))
    with torch.no_grad(): m(torch.randn(1, 3, RES, RES))
    return int(tot[0])


def sparsity_report(model):
    tot = nz = 0
    for p in model.parameters(): tot += p.numel(); nz += int((p != 0).sum())
    return tot, nz


# ----------------------------------------------------------------------------------------------- training loop
def train_loop(model, c, tr_t, epochs, lr, wd, warmup, pos_weight, post_step=None, epoch_eval=None, seed=SEED, bs=256, tag=""):
    """Baseline-A recipe (AdamW, per-step warm-up + cosine, GPU aug, weighted BCE). Selection = lowest D_val ACER (tie: higher AUC).
    epoch_eval(model, ep) -> (val_scores, snapshot); default snapshot = state_dict copy."""
    dev = c.dev
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    bs = min(bs, len(tr_t)); spe = max(1, len(tr_t) // bs); total = epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warmup, 1)) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    yv = c.y[c.idx["va"]].cpu().numpy().astype(int)
    pw = torch.tensor(pos_weight, device=dev)
    best, hist, snap = None, [], None
    t_train = 0.0
    for ep in range(epochs):
        model.train(); t0 = time.time()
        perm = tr_t[torch.randperm(len(tr_t), device=dev, generator=gen)]
        run, n = torch.zeros((), device=dev), 0
        for s in range(spe):
            bi = perm[s * bs:(s + 1) * bs]
            x = c.imgs[bi].permute(0, 3, 1, 2).float().div_(255.0)
            x = augment(x, gen)
            x = (x - c.mean) / c.std
            loss = F.binary_cross_entropy_with_logits(model(x).reshape(-1), c.y[bi], pos_weight=pw)
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if post_step: post_step()
            run += loss.detach() * len(bi); n += len(bi)
        if dev.type == "cuda": torch.cuda.synchronize()
        dt = time.time() - t0; t_train += dt
        if not torch.isfinite(run): raise RuntimeError("non-finite loss")
        sv, sn = epoch_eval(model, ep) if epoch_eval else (scores(model, c, c.idx["va"]), None)
        thr, acer, _ = best_threshold(yv, sv); m = summarize(yv, sv, thr)
        h = dict(epoch=ep + 1, train_loss=(run / n).item(), val_acer=m["acer"], val_auc=m["auc"], val_thr=thr, epoch_time_s=dt, steps=spe)
        hist.append(h)
        key = (m["acer"], -m["auc"])
        if best is None or key < best:
            best = key; snap = sn if sn is not None else {k: v.detach().clone() for k, v in model.state_dict().items()}; h["best"] = True
        log(f"[{tag}] ep {ep + 1}/{epochs} loss {h['train_loss']:.4f} val_acer {m['acer']:.4f} auc {m['auc']:.5f} thr {thr:.3f} {dt:.0f}s {'*' if h.get('best') else ''}")
    return snap, hist, t_train


# ----------------------------------------------------------------------------------------------- common result plumbing
def load_A(device):
    ck = torch.load(os.environ.get("A_CKPT", "best_fp32.pth"), map_location="cpu", weights_only=False)
    m = build_model(pretrained=False, dropout=ck["config"]["model"]["dropout"]); m.load_state_dict(ck["model_state_dict"], strict=True)
    return m.float().to(device).eval(), ck


def finish(out, exp, model, res, c, extra, art_name="model.pth", save_model=True, size_from=None):
    d = os.path.join(out, exp)
    os.makedirs(d, exist_ok=True)
    if extra.get("int8"):          # quantized modules cannot be pickled: export a TorchScript INT8 artifact and reload-test it
        art_name = "model_int8_torchscript.pt"
    p = os.path.join(d, art_name)
    if save_model and extra.get("int8"):
        try: ts = torch.jit.script(model)
        except Exception: ts = torch.jit.trace(model, torch.randn(1, 3, RES, RES))
        ts.save(p); t2 = torch.jit.load(p, map_location="cpu")
        with torch.no_grad(): assert torch.isfinite(t2(torch.randn(2, 3, RES, RES))).all()
    elif save_model: torch.save(model, p)
    tot, nz = sparsity_report(model) if hasattr(model, "parameters") and not extra.get("int8") else (None, None)
    r = dict(exp_id=exp, status="completed", artifact=art_name, artifact_bytes=os.path.getsize(p) if save_model else None,
             artifact_sha256=sha256(p) if save_model else None, params_total=tot, params_nonzero=nz, seed=SEED, **res, **extra)
    json.dump(r, open(os.path.join(d, "result.json"), "w"), indent=1, default=float)
    log(f"DONE {exp}: val_acer {r['eval']['val']['acer']:.5f} test_acer {r['eval']['test']['acer']:.5f}")
    return r


def done(out, exp):
    return os.path.exists(os.path.join(out, exp, "result.json"))


# ----------------------------------------------------------------------------------------------- Baseline A (reference through the same evaluator)
def exp_A(c, out):
    model, ck = load_A(c.dev)
    ev = full_eval(c, scores(model, c, c.idx["va"]), scores(model, c, c.idx["te"]))
    return finish(out, "A_fp32", model, dict(eval=ev, method="baseline A re-evaluated with the Checkpoint-2 evaluator", precision="fp32", n_train=int(len(c.idx["tr"])),
                  macs=macs_of(model)), c, dict(baseline_id="A"), save_model=True)


# ----------------------------------------------------------------------------------------------- Baseline B: unstructured pruning
def prune_targets(model):
    """Eligible = Conv2d / Linear weights, excluding the first conv (432 weights, RGB stem) and the final 1-logit classifier. BN params and biases are not eligible."""
    skip = {id(model.features[0][0]), id(model.classifier[3])}
    return [(n, m) for n, m in model.named_modules() if isinstance(m, (nn.Conv2d, nn.Linear)) and id(m) not in skip]


def make_masks(model, sparsity, min_keep=0.02):
    layers = prune_targets(model)
    allw = torch.cat([m.weight.detach().abs().flatten() for _, m in layers])
    k = int(round(sparsity * allw.numel()))
    thr = torch.kthvalue(allw.cpu(), k).values.item()
    masks = {}
    for n, m in layers:
        w = m.weight.detach().abs()
        mk = (w > thr)
        if mk.float().mean() < min_keep:                       # layer safeguard: never keep < 2 % of a layer's weights
            kk = max(1, int(min_keep * w.numel())); t = torch.topk(w.flatten(), kk).values[-1]; mk = w >= t
        masks[n] = mk.float()
    return masks, allw.numel()


def sparse_storage(model, masks, path):
    """Real compressed storage: eligible weights as CSR (int32 indices) + all other tensors dense. Verified by exact round trip."""
    sd = {k: v.cpu() for k, v in model.state_dict().items()}
    pack = {}
    for n in masks:
        w = sd[n + ".weight"]; pack[n + ".weight"] = w.reshape(w.shape[0], -1).to_sparse_csr(); pack[n + ".shape"] = list(w.shape)
        del sd[n + ".weight"]
    for k, v in list(pack.items()):
        if v.__class__.__name__ == "Tensor" and v.layout == torch.sparse_csr:
            pack[k] = dict(crow=v.crow_indices().int(), col=v.col_indices().int(), val=v.values())
    torch.save(dict(dense=sd, sparse=pack), path)
    ck = torch.load(path, map_location="cpu", weights_only=False)
    for n in masks:
        s = ck["sparse"][n + ".weight"]
        dense = torch.sparse_csr_tensor(s["crow"].long(), s["col"].long(), s["val"], size=(ck["sparse"][n + ".shape"][0], int(np.prod(ck["sparse"][n + ".shape"][1:])))).to_dense().reshape(ck["sparse"][n + ".shape"])
        assert torch.equal(dense, model.state_dict()[n + ".weight"].cpu()), n
    return os.path.getsize(path)


def exp_prune_u(c, out, target):
    exp = f"B_unstructured_{int(target * 100)}"
    seed_all(); model, _ = load_A(c.dev)                         # fresh copy of Baseline A for every target (never cumulative)
    masks, n_elig = make_masks(model, target)
    layers = dict(prune_targets(model))
    for n, mk in masks.items(): layers[n].weight.data.mul_(mk)
    pairs = [(layers[n].weight, mk) for n, mk in masks.items()]
    zeros = sum(int((w == 0).sum()) for w, _ in pairs)
    actual = zeros / n_elig
    sv0 = scores(model, c, c.idx["va"]); yv = c.y[c.idx["va"]].cpu().numpy().astype(int)
    thr0, _, _ = best_threshold(yv, sv0); before = summarize(yv, sv0, thr0)
    log(f"{exp}: target {target} actual {actual:.4f} (eligible {n_elig:,}); val ACER before fine-tuning {before['acer']:.4f}")

    def post():
        for w, mk in pairs: w.data.mul_(mk)
    ytr = c.y[c.idx["tr"]]; pw = float((ytr == 0).sum() / (ytr == 1).sum())
    t0 = time.time(); snap, hist, t_train = train_loop(model, c, c.idx["tr"], epochs=FT_EPOCHS, lr=5e-4, wd=0.01, warmup=50, pos_weight=pw, post_step=post, tag=exp)
    model.load_state_dict(snap); post()
    assert sum(int((w == 0).sum()) for w, _ in pairs) >= zeros, "masked weights were restored!"
    ev = full_eval(c, scores(model, c, c.idx["va"]), scores(model, c, c.idx["te"]))
    d = os.path.join(out, exp); os.makedirs(d, exist_ok=True)
    sp_bytes = sparse_storage(model, masks, os.path.join(d, "sparse_csr.pth"))
    torch.save({n: mk.bool().cpu() for n, mk in masks.items()}, os.path.join(d, "masks.pth"))
    tot, nz = sparsity_report(model)
    return finish(out, exp, model.cpu(), dict(eval=ev, method="global L1 magnitude, unstructured, fine-tuned on D_train", precision="fp32", n_train=int(len(c.idx["tr"])),
                  macs=macs_of(model), val_before_finetune=before, eligible_params=n_elig, target_sparsity_eligible=target, actual_sparsity_eligible=actual,
                  actual_sparsity_all_params=1 - nz / tot, finetune_epochs=FT_EPOCHS, finetune_lr=5e-4, train_time_s=t_train, history=hist,
                  sparse_csr_bytes=sp_bytes, sparse_csr_note="CSR (int32 indices) for eligible weights, other tensors dense; round-trip verified; execution still uses dense kernels",
                  macs_nonzero_theoretical=macs_density(model)), c, dict(baseline_id="B", target=target))


# ----------------------------------------------------------------------------------------------- Baseline B: structured pruning (torch-pruning, dependency aware)
def exp_prune_s(c, out, ratio):
    import torch_pruning as tp
    exp = f"B_structured_{int(ratio * 100)}"
    seed_all(); model, _ = load_A(torch.device("cpu"))
    ex = torch.randn(1, 3, RES, RES)
    macs0, params0 = macs_of(model), count_params(model)
    convs0 = sum(m.out_channels for m in model.modules() if isinstance(m, nn.Conv2d))
    imp = tp.importance.MagnitudeImportance(p=2)
    pr = tp.pruner.MagnitudePruner(model, ex, importance=imp, pruning_ratio=ratio, ignored_layers=[model.classifier[3]], iterative_steps=1, round_to=None)
    pr.step()
    convs1 = sum(m.out_channels for m in model.modules() if isinstance(m, nn.Conv2d))
    macs1, params1 = macs_of(model), count_params(model)
    model = model.float().to(c.dev)
    model.train(); l = model(torch.randn(4, 3, RES, RES, device=c.dev)).sum(); l.backward(); model.zero_grad(); model.eval()   # forward+backward sanity
    sv0 = scores(model, c, c.idx["va"]); yv = c.y[c.idx["va"]].cpu().numpy().astype(int)
    thr0, _, _ = best_threshold(yv, sv0); before = summarize(yv, sv0, thr0)
    log(f"{exp}: params {params0:,}->{params1:,} MACs {macs0:,}->{macs1:,}; out-channels {convs0}->{convs1}; val ACER before ft {before['acer']:.4f}")
    ytr = c.y[c.idx["tr"]]; pw = float((ytr == 0).sum() / (ytr == 1).sum())
    snap, hist, t_train = train_loop(model, c, c.idx["tr"], epochs=FT_EPOCHS, lr=1e-3, wd=0.01, warmup=50, pos_weight=pw, tag=exp)
    model.load_state_dict(snap)
    ev = full_eval(c, scores(model, c, c.idx["va"]), scores(model, c, c.idx["te"]))
    model = model.cpu()
    r = finish(out, exp, model, dict(eval=ev, method="torch-pruning MagnitudePruner (L2 channel importance, dependency-aware, uniform per-layer ratio), fine-tuned on D_train",
               precision="fp32", n_train=int(len(c.idx["tr"])), macs=macs1, val_before_finetune=before, requested_ratio=ratio,
               achieved_out_channel_removal=1 - convs1 / convs0, params_reduction=1 - params1 / params0, macs_reduction=1 - macs1 / macs0,
               finetune_epochs=FT_EPOCHS, finetune_lr=1e-3, train_time_s=t_train, history=hist), c, dict(baseline_id="B", target=ratio))
    torch.save(model.state_dict(), os.path.join(out, exp, "state_dict.pth"))
    # independent reload test of the pickled architecture
    m2 = torch.load(os.path.join(out, exp, "model.pth"), map_location="cpu", weights_only=False).eval()
    with torch.no_grad(): assert torch.isfinite(m2(torch.randn(2, 3, RES, RES))).all()
    return r


# ----------------------------------------------------------------------------------------------- Baseline C: FP16 / INT8
def exp_fp16(c, out):
    seed_all(); model, _ = load_A(c.dev); fp32 = copy.deepcopy(model)
    model = model.half()
    dts = {str(p.dtype) for p in model.parameters()} | {str(b.dtype) for b in model.buffers() if b.is_floating_point()}
    assert dts == {"torch.float16"}, dts
    sv, st = scores(model, c, c.idx["va"], "half"), scores(model, c, c.idx["te"], "half")
    ref = scores(fp32, c, c.idx["va"])
    ev = full_eval(c, sv, st)
    diff = float(np.abs(sv - ref).max()); finite = bool(np.isfinite(sv).all() and np.isfinite(st).all())
    return finish(out, "C_fp16", model.cpu(), dict(eval=ev, method="post-hoc cast of Baseline A to FP16 (model.half(); weights, BN buffers, activations FP16; input cast to FP16; sigmoid in FP32); no retraining",
                  precision="fp16", n_train=0, macs=macs_of(model), param_dtypes=sorted(dts), max_abs_prob_diff_vs_fp32_on_val=diff, all_scores_finite=finite,
                  note="GPU (cuDNN) FP16 kernels; no op left in FP32 inside the network; not QAT/PTQ in the integer sense"), c, dict(baseline_id="C"))


def _q_modules(qm):
    import collections
    cnt = collections.Counter(type(m).__module__ + "." + type(m).__name__ for m in qm.modules())
    q = {k: v for k, v in cnt.items() if ".quantized." in k or "Quantize" in k}
    wd = set()
    for m in qm.modules():
        if hasattr(m, "weight") and callable(m.weight):
            try: wd.add(str(m.weight().dtype))
            except Exception: pass
    return q, sorted(wd)


def exp_ptq(c, out, n_calib=1024):
    n_calib = min(n_calib, len(c.idx['tr']))
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = "x86"
    seed_all(); model, _ = load_A(torch.device("cpu"))
    macs = macs_of(model)
    rs = np.random.RandomState(SEED); tr_rows = c.idx["tr"].cpu().numpy()
    calib = torch.as_tensor(np.sort(rs.choice(tr_rows, n_calib, replace=False)), device=c.dev)       # D_train only
    t0 = time.time()
    qmap = get_default_qconfig_mapping("x86")
    prepared = prepare_fx(model, qmap, (torch.randn(1, 3, RES, RES),))
    with torch.no_grad():
        for i in range(0, n_calib, 64):
            prepared(to_input(c.imgs[calib[i:i + 64]].cpu(), c.mean.cpu(), c.std.cpu()))
    qm = convert_fx(prepared); t_q = time.time() - t0
    qtypes, wdt = _q_modules(qm)
    assert any("Conv2d" in k for k in qtypes), f"no quantized conv found: {qtypes}"
    torch.set_num_threads(2)
    t1 = time.time(); sv, st = scores(qm, c, c.idx["va"], "cpu", 128), scores(qm, c, c.idx["te"], "cpu", 128)
    ev = full_eval(c, sv, st)
    fp_left = sorted({type(m).__name__ for m in qm.modules() if type(m).__name__ in ("Hardswish", "Hardsigmoid", "ReLU", "AdaptiveAvgPool2d", "Sigmoid", "Dropout", "Linear", "Conv2d")})
    return finish(out, "C_int8_ptq", qm, dict(eval=ev, method="INT8 static PTQ, PyTorch FX graph mode, x86 (fbgemm) backend, CPU", precision="int8 (weights qint8, activations quint8)",
                  n_train=0, macs=macs, macs_note="theoretical MACs of the FP32 graph (same multiply-accumulate count executed as INT8)", calibration=dict(n=n_calib, source="D_train, random, seed 42", batch=64),
                  quantized_module_types=qtypes, weight_dtypes=wdt, qconfig=str(qmap.to_dict() if hasattr(qmap, "to_dict") else "default x86 mapping")[:600],
                  float_module_types_remaining=fp_left, quantize_time_s=t_q, eval_time_cpu_s=time.time() - t1), c, dict(baseline_id="C", int8=True))


def exp_qat(c, out, epochs=None, exp="C_int8_qat", lr=2e-4):
    epochs = epochs or QAT_EPOCHS
    from torch.ao.quantization import get_default_qat_qconfig_mapping, disable_observer
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx
    torch.backends.quantized.engine = "x86"
    seed_all(); model, _ = load_A(torch.device("cpu")); macs = macs_of(model)
    model.train()
    prepared = prepare_qat_fx(model, get_default_qat_qconfig_mapping("x86"), (torch.randn(1, 3, RES, RES),)).to(c.dev)
    fq = sum(1 for m in prepared.modules() if "FakeQuantize" in type(m).__name__)
    assert fq > 0, "no fake-quant modules inserted"
    log(f"QAT: {fq} FakeQuantize modules")

    def epoch_eval(m, ep):
        if ep >= 0:                      # after the 1st epoch: freeze observers and BN statistics for the remaining epochs
            m.apply(disable_observer)
            m.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        cp = copy.deepcopy(m).cpu().eval()
        q = convert_fx(cp)
        torch.set_num_threads(2)
        return scores(q, c, c.idx["va"], "cpu", 128), q
    ytr = c.y[c.idx["tr"]]; pw = float((ytr == 0).sum() / (ytr == 1).sum())
    snap, hist, t_train = train_loop(prepared, c, c.idx["tr"], epochs=epochs, lr=lr, wd=0.01, warmup=50, pos_weight=pw, epoch_eval=epoch_eval, tag=exp)
    qm = snap
    qtypes, wdt = _q_modules(qm)
    assert any("Conv2d" in k for k in qtypes), qtypes
    ev = full_eval(c, scores(qm, c, c.idx["va"], "cpu", 128), scores(qm, c, c.idx["te"], "cpu", 128))
    return finish(out, exp, qm, dict(eval=ev, method=f"INT8 QAT (FX prepare_qat, fake-quant + straight-through estimator, x86 qconfig) from Baseline A, {epochs} epochs on D_train; observers + BN frozen after epoch 1; converted to real INT8 and selected on D_val",
                  precision="int8 (weights qint8, activations quint8)", n_train=int(len(c.idx["tr"])), macs=macs, fake_quant_modules=fq, quantized_module_types=qtypes, weight_dtypes=wdt,
                  finetune_epochs=epochs, finetune_lr=lr, train_time_s=t_train, history=hist), c, dict(baseline_id="C", int8=True))


# ----------------------------------------------------------------------------------------------- Baseline D: coresets
def coreset_features(c):
    enc = build_model(pretrained=True).to(c.dev).eval(); enc.classifier = nn.Identity()        # frozen ImageNet encoder (NOT Baseline A)
    out = []
    with torch.no_grad():
        for i in range(0, len(c.idx["tr"]), 1024):
            x = to_input(c.imgs[c.idx["tr"][i:i + 1024]], c.mean, c.std)
            out.append(F.normalize(enc(x).float(), dim=1))
    return torch.cat(out)


def kcenter_order(Fm, k, seed):
    """Exact greedy farthest-first K-center (Gonzalez) on L2-normalised features, O(N*d) memory, no N x N matrix."""
    n = Fm.shape[0]; dev = Fm.device
    g = torch.Generator(device=dev); g.manual_seed(seed)
    first = torch.randint(n, (1,), generator=g, device=dev)[0]
    order = torch.empty(k, dtype=torch.long, device=dev); order[0] = first
    md = torch.full((n,), float("inf"), device=dev); cur = Fm[first]
    for i in range(1, k):
        md = torch.minimum(md, 2 - 2 * (Fm @ cur))
        nxt = torch.argmax(md); order[i] = nxt; cur = Fm[nxt]
    return order


@torch.no_grad()
def coverage(Fm, sel, chunk=2048):
    """Distance from every point to its nearest selected point (euclid on unit sphere): mean and max."""
    S = Fm[sel]; mins = []
    for i in range(0, Fm.shape[0], chunk):
        mins.append((2 - 2 * (Fm[i:i + chunk] @ S.T).max(1).values).clamp_min(0).sqrt())
    m = torch.cat(mins); return float(m.mean()), float(m.max())


def exp_coreset_select(c, out):
    d = os.path.join(out, "D_coreset_selection"); os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "result.json")): return
    seed_all(); t0 = time.time()
    cu = c.dev.type == 'cuda'
    if cu: torch.cuda.reset_peak_memory_stats()
    base_mem = torch.cuda.memory_allocated() if cu else 0
    Fm = coreset_features(c)
    if cu: torch.cuda.synchronize()
    t_feat = time.time() - t0
    tr_rows = c.idx["tr_rows"]; ytr = c.y[c.idx["tr"]].cpu().numpy().astype(int); N = len(ytr)
    cls_pos = {k: np.flatnonzero(ytr == k) for k in (0, 1)}
    kmax = {}
    ratios = [0.1, 0.3, 0.5]
    counts = {}
    for r in ratios:
        n = int(round(r * N)); ns = int(round(r * len(cls_pos[1]))); counts[r] = {1: ns, 0: n - ns}
    t1 = time.time(); orders = {}
    for k in (0, 1):
        need = max(counts[r][k] for r in ratios)
        orders[k] = kcenter_order(Fm[torch.as_tensor(cls_pos[k], device=c.dev)], need, SEED).cpu().numpy()
        log(f"k-center class {k}: {need} centers from {len(cls_pos[k])} points")
    if cu: torch.cuda.synchronize()
    t_kc = time.time() - t1
    peak = (torch.cuda.max_memory_allocated() - base_mem) if cu else 0
    rs = np.random.RandomState(SEED); stats = {}
    subj_tr = c.subject[c.idx["tr"].cpu().numpy()]
    for r in ratios:
        for method in ("kcenter", "random"):
            loc = []
            for k in (0, 1):
                n_k = counts[r][k]
                pos = cls_pos[k][orders[k][:n_k]] if method == "kcenter" else cls_pos[k][rs.choice(len(cls_pos[k]), n_k, replace=False)]
                loc.append(pos)
            loc = np.sort(np.concatenate(loc))
            assert len(set(loc.tolist())) == len(loc) and loc.max() < N
            rows = tr_rows[loc]
            assert (c.man.split.values[rows] == "train").all()                    # D_train only
            df = pd.DataFrame(dict(image_path=c.man.image_path.values[rows], subject=c.man.subject.values[rows], label=c.man.label.values[rows], manifest_row=rows))
            fn = f"coreset_{method}_{int(r * 100)}.csv.gz"; df.to_csv(os.path.join(d, fn), index=False)
            cov = [coverage(Fm[torch.as_tensor(cls_pos[k], device=c.dev)], torch.as_tensor(np.searchsorted(cls_pos[k], loc[ytr[loc] == k]), device=c.dev)) for k in (0, 1)]
            stats[f"{method}_{int(r * 100)}"] = dict(n=int(len(loc)), frac=len(loc) / N, n_spoof=int((ytr[loc] == 1).sum()), n_live=int((ytr[loc] == 0).sum()),
                                                   spoof_frac=float((ytr[loc] == 1).mean()), n_subjects=int(len(set(subj_tr[loc].tolist()))), n_subjects_in_Dtrain=int(len(set(subj_tr.tolist()))),
                                                   coverage_mean_dist_live=cov[0][0], coverage_max_dist_live=cov[0][1], coverage_mean_dist_spoof=cov[1][0], coverage_max_dist_spoof=cov[1][1], manifest=fn)
    json.dump(dict(exp_id="D_coreset_selection", status="completed", encoder="ImageNet-1k MobileNetV3-Small (frozen, 576-d pooled features, L2-normalised); Baseline A not used",
                   algorithm="class-stratified exact greedy farthest-first K-center (Gonzalez) per class, nested prefixes for 10/30/50 %; random = class-stratified uniform (seed 42)",
                   rounding="n = round(ratio * N_train); spoof = round(ratio * N_spoof); live = n - spoof", counts={str(k): v for k, v in counts.items()}, feature_time_s=t_feat, kcenter_time_s=t_kc,
                   selection_total_time_s=time.time() - t0, selection_peak_gpu_mem_over_dataset_gib=peak / 2**30, N_train=int(N), stats=stats, source_partition="D_train only"),
              open(os.path.join(d, "result.json"), "w"), indent=1)
    log("coreset selection done", {k: v["n"] for k, v in stats.items()})


def exp_coreset_train(c, out, method, ratio):
    exp = f"D_{method}_{int(ratio * 100)}"
    sel = json.load(open(os.path.join(out, "D_coreset_selection", "result.json")))
    df = pd.read_csv(os.path.join(out, "D_coreset_selection", sel["stats"][f"{method}_{int(ratio * 100)}"]["manifest"]))
    rows = df.manifest_row.values; assert (c.man.split.values[rows] == "train").all()
    tr_t = torch.as_tensor(np.searchsorted(c.sel, rows), device=c.dev)
    seed_all(); model = build_model(pretrained=True, dropout=0.2).to(c.dev).float()               # fresh ImageNet init, reproducible head (same seed as A)
    y = c.y[tr_t]; pw = float((y == 0).sum() / (y == 1).sum())
    warm = max(10, int(round(300 * ratio)))                                                    # A: 300 of 10,660 steps (2.8 %); scaled with the step count
    snap, hist, t_train = train_loop(model, c, tr_t, epochs=20, lr=2e-3, wd=0.01, warmup=warm, pos_weight=pw, tag=exp)
    model.load_state_dict(snap)
    ev = full_eval(c, scores(model, c, c.idx["va"]), scores(model, c, c.idx["te"]))
    steps = (len(tr_t) // 256) * 20
    return finish(out, exp, model.cpu(), dict(eval=ev, method=f"{method} coreset {int(ratio * 100)} % of D_train; FP32 from ImageNet init (NOT from Baseline A); 20 epochs, same recipe",
                  precision="fp32", n_train=int(len(tr_t)), train_fraction=len(tr_t) / len(c.idx["tr"]), coreset_ratio=ratio, warmup_steps=warm, optimizer_steps=steps,
                  images_processed=steps * 256, macs=macs_of(model), train_time_s=t_train, history=hist, selection_time_s=sel["selection_total_time_s"] if method == "kcenter" else 0.0,
                  init="torchvision IMAGENET1K_V1, head Linear(1024,1) seeded 42"), c, dict(baseline_id="D", coreset_method=method))


# ----------------------------------------------------------------------------------------------- benchmark (no dataset)
def bench_one(art, device, threads):
    torch.manual_seed(0)
    m = (torch.jit.load(art, map_location="cpu") if art.endswith(".pt") else torch.load(art, map_location="cpu", weights_only=False)).eval()
    is_half = any(p.dtype == torch.float16 for p in m.parameters()) if hasattr(m, "parameters") else False
    res = {}
    if device == "cpu":
        torch.set_num_threads(threads)
        rss0 = int(open("/proc/self/status").read().split("VmRSS:")[1].split()[0]) / 1024
    else:
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats(); base = torch.cuda.memory_allocated(); m = m.cuda()
    for bs, reps in ((1, 200 if device == "cuda" else 100), (32, 100 if device == "cuda" else 30)):
        x = torch.randn(bs, 3, RES, RES)
        if device == "cuda": x = x.cuda().half() if is_half else x.cuda(); torch.cuda.reset_peak_memory_stats()
        with torch.inference_mode():
            for _ in range(20): m(x)
            ts = []
            for _ in range(reps):
                if device == "cuda": torch.cuda.synchronize()
                t = time.perf_counter(); m(x)
                if device == "cuda": torch.cuda.synchronize()
                ts.append((time.perf_counter() - t) * 1000)
        ts = np.array(ts)
        r = dict(total_ms_mean=float(ts.mean()), total_ms_median=float(np.median(ts)), total_ms_p95=float(np.percentile(ts, 95)), per_image_ms_mean=float(ts.mean() / bs), throughput_img_s=float(bs / (ts.mean() / 1000)), reps=reps)
        if device == "cuda": r["peak_alloc_mib_incl_weights_excl_dataset"] = (torch.cuda.max_memory_allocated() - base) / 2**20
        res[f"batch{bs}"] = r
    if device == "cpu":
        res["process_rss_mib_before_inference"] = rss0
        res["process_peak_rss_mib_after"] = int(open("/proc/self/status").read().split("VmHWM:")[1].split()[0]) / 1024
    res.update(device=device, threads=threads if device == "cpu" else None, torch=torch.__version__, cpu=[l.split(":")[1].strip() for l in open("/proc/cpuinfo") if l.startswith("model name")][0],
               gpu=torch.cuda.get_device_name(0) if device == "cuda" else None, method="forward only, random input, warm-up 20, inference_mode, cuda synchronize; peak memory excludes the dataset cache")
    return res


def run_bench(out, include_cuda=True):
    exps = sorted(d for d in os.listdir(out) if os.path.exists(os.path.join(out, d, "result.json")))
    skip = [e for e in exps if e.startswith("D_")]            # coreset models share A's architecture: not re-benchmarked
    for e in exps:
        if e in skip: continue
        art = os.path.join(out, e, json.load(open(os.path.join(out, e, "result.json")))["artifact"]); bj = os.path.join(out, e, "bench.json")
        if os.path.exists(bj): continue
        b = {}
        def go(dev):
            r = subprocess.run([sys.executable, __file__, "bench_one", "--art", art, "--device", dev, "--threads", "2"], capture_output=True, text=True)
            try: return json.loads(r.stdout.strip().splitlines()[-1])
            except Exception: return dict(error=(r.stderr or "no output")[-300:])
        if e != "C_fp16": b["cpu_2threads"] = go("cpu")        # FP16 CPU kernels are not a meaningful deployment path
        if include_cuda and not e.startswith("C_int8"): b["cuda"] = go("cuda")
        json.dump(b, open(bj, "w"), indent=1); log("bench", e)


# ----------------------------------------------------------------------------------------------- CLI
FT_EPOCHS, QAT_EPOCHS = 3, 2


def main():
    global FT_EPOCHS, QAT_EPOCHS
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "bench", "bench_one", "smoke"])
    ap.add_argument("--exps", default=""); ap.add_argument("--cache", default="/content/cache"); ap.add_argument("--manifest", default="/content/fas/results/baseline/split_manifest_trainpartition.csv.gz")
    ap.add_argument("--out", default="/content/runs/c2"); ap.add_argument("--art"); ap.add_argument("--device", default="cuda"); ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--ft-epochs", type=int, default=3); ap.add_argument("--qat-epochs", type=int, default=2)
    a = ap.parse_args(); FT_EPOCHS, QAT_EPOCHS = a.ft_epochs, a.qat_epochs
    if a.cmd == "bench_one":
        print(json.dumps(bench_one(a.art, a.device, a.threads))); return
    os.makedirs(a.out, exist_ok=True)
    if a.cmd == "bench":
        run_bench(a.out); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    c = load_ctx(a.cache, a.manifest, dev, synthetic=384 if a.cmd == "smoke" else 0)
    table = {"A": lambda: exp_A(c, a.out), "sel": lambda: exp_coreset_select(c, a.out), "fp16": lambda: exp_fp16(c, a.out), "ptq": lambda: exp_ptq(c, a.out), "qat": lambda: exp_qat(c, a.out), "qat5": lambda: exp_qat(c, a.out, 5, "C_int8_qat_5ep", 3e-4)}
    for t in (50, 75, 90):
        table[f"prune_u{t}"] = (lambda t=t: exp_prune_u(c, a.out, t / 100)); table[f"prune_s{t}"] = (lambda t=t: exp_prune_s(c, a.out, t / 100))
    for m in ("kcenter", "random"):
        for r in (10, 30, 50):
            table[f"{m}{r}"] = (lambda m=m, r=r: exp_coreset_train(c, a.out, m, r / 100))
    exps = a.exps.split(",") if a.exps else list(table)
    for e in exps:
        name = {"A": "A_fp32", "sel": "D_coreset_selection", "fp16": "C_fp16", "ptq": "C_int8_ptq", "qat": "C_int8_qat", "qat5": "C_int8_qat_5ep"}.get(e) or (
            f"B_unstructured_{e[7:]}" if e.startswith("prune_u") else f"B_structured_{e[7:]}" if e.startswith("prune_s") else f"D_{e[:-2] if e[-2:].isdigit() else e[:-3]}_{e[-2:] if e[-2:].isdigit() else e[-3:]}")
        if done(a.out, name): log("skip (done)", e); continue
        try:
            table[e]()
        except Exception as ex:                                                  # record the failure honestly, continue with the next experiment
            import traceback; traceback.print_exc()
            os.makedirs(os.path.join(a.out, name), exist_ok=True)
            json.dump(dict(exp_id=name, status="failed", error=f"{type(ex).__name__}: {ex}"[:500]), open(os.path.join(a.out, name, "failed.json"), "w"))
        if dev == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
