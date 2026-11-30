#!/usr/bin/env python
"""Checkpoint 3 experiments: Baselines E (prune+quant), F (prune+coreset), G (quant+coreset), H (naive combination), I (compression-sensitivity-weighted coreset learning).

    python src/c3.py run --exps E,Eint8,G,HI42 --cache /content/cache --manifest <manifest.csv.gz> --out /content/runs/c3 --c2 /content/runs/c2
    python src/c3.py bench --out /content/runs/c3 --c2 /content/runs/c2          # latency / memory of representative artifacts (no dataset)
Protocol (frozen before the first run): docs/experiment_protocol_checkpoint3.md.  Imports the Checkpoint-2 evaluator/utilities unchanged from c2.py.
Partitions = Checkpoint-1 manifest.  D_train rows (here: the coreset rows) -> training, masks, calibration, sensitivity scores, weights.  D_val -> epoch / threshold.  D_test -> evaluated once per finished model.
"""
import argparse
import copy
import json
import os
import subprocess
import sys
import time

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c2
from c2 import (RES, SEED, done, finish, full_eval, load_ctx, log, macs_density, macs_of, make_masks, prune_targets, scores, seed_all, sha256, sparsity_report)
from data import augment, to_input
from metrics import best_threshold, summarize
from model import build_model

FT_EPOCHS, FT_LR, FT_WD, FT_WARM, ALPHA = 5, 5e-4, 0.01, 20, 2.0      # frozen (protocol section 3 / 4)
Q_EPOCHS, Q_LR = 2, 2e-4
RATIOS, PRUNES = (10, 30, 50), (50, 75)
SMOKE = False
C2DIR = "/content/runs/c2"


# ----------------------------------------------------------------------------------------------- helpers
def coreset_rows(c, ratio):
    if SMOKE: return torch.as_tensor(c.idx["tr"][: int(len(c.idx["tr"]) * ratio / 100)].cpu().numpy(), device=c.dev)
    sel = json.load(open(os.path.join(C2DIR, "D_coreset_selection", "result.json")))
    df = pd.read_csv(os.path.join(C2DIR, "D_coreset_selection", sel["stats"][f"kcenter_{ratio}"]["manifest"]))
    rows = df.manifest_row.values; assert (c.man.split.values[rows] == "train").all(), "coreset must be D_train only"
    assert len(rows) == sel["stats"][f"kcenter_{ratio}"]["n"]
    return torch.as_tensor(np.searchsorted(c.sel, rows), device=c.dev)


def load_start(ratio, dev):
    m = torch.load(os.path.join(C2DIR, f"D_kcenter_{ratio}", "model.pth"), map_location="cpu", weights_only=False)
    return m.float().to(dev).eval()


def kc_selection_time():
    if SMOKE: return 0.0
    return json.load(open(os.path.join(C2DIR, "D_coreset_selection", "result.json")))["selection_total_time_s"]


@torch.no_grad()
def logits_of(model, c, idx_t, half=False, bs=1024):
    model.eval(); out = []
    for i in range(0, len(idx_t), bs):
        x = to_input(c.imgs[idx_t[i:i + bs]], c.mean, c.std)
        out.append(model(x.half() if half else x).reshape(-1).float())
    return torch.cat(out)


def pack_sparse(model, path):
    """Real compressed storage of every >=2-D weight that contains zeros. Two formats (both round-trip verified):
    csr16 = values + int16 column index + int32 row pointer; bitmap = 1 bit / weight presence map + values. All other tensors dense (same dtype)."""
    sd = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    out = {}
    for fmt in ("csr16", "bitmap"):
        dense, sp = {}, {}
        for k, v in sd.items():
            if k.endswith(".weight") and v.ndim >= 2 and bool((v == 0).any()):
                w = v.reshape(v.shape[0], -1); nz = w != 0
                if fmt == "csr16":
                    assert w.shape[1] < 32768
                    r, cidx = torch.nonzero(nz, as_tuple=True)
                    sp[k] = dict(shape=list(v.shape), val=w[nz], col=cidx.to(torch.int16), rowptr=torch.cat([torch.zeros(1, dtype=torch.long), nz.sum(1).cumsum(0)]).int())
                else:
                    sp[k] = dict(shape=list(v.shape), val=w[nz], bits=torch.from_numpy(np.packbits(nz.flatten().numpy())))
            else: dense[k] = v
        p = f"{path}_{fmt}.pth"; torch.save(dict(dense=dense, sparse=sp, fmt=fmt), p)
        ck = torch.load(p, map_location="cpu", weights_only=False)                 # verify bit-exact reconstruction
        for k, s in ck["sparse"].items():
            n = int(np.prod(s["shape"])); w = torch.zeros(n, dtype=s["val"].dtype)
            if fmt == "csr16":
                rows = torch.repeat_interleave(torch.arange(s["shape"][0]), (s["rowptr"][1:] - s["rowptr"][:-1]).long())
                w.view(s["shape"][0], -1)[rows, s["col"].long()] = s["val"]
            else:
                bits = torch.from_numpy(np.unpackbits(s["bits"].numpy())[:n].astype(bool)); w[bits] = s["val"]
            assert torch.equal(w.view(sd[k].shape), sd[k]), f"{fmt} round trip failed: {k}"
        out[fmt] = os.path.getsize(p)
    return out


def zero_stats(model):
    tot = nz = 0
    for n, m in model.named_modules():
        if isinstance(m, (nn.Conv2d, nn.Linear)): tot += m.weight.numel(); nz += int((m.weight != 0).sum())
    return tot, nz


def train_loop_w(model, c, tr_t, epochs, lr, wd, warmup, pos_weight, sample_w=None, post_step=None, epoch_eval=None, seed=SEED, bs=256, tag=""):
    """Checkpoint-2 recipe (identical to c2.train_loop) + optional per-example loss weights. sample_w=None => ordinary mean BCE (Baseline H);
    otherwise loss = mean_i(w_i * BCE_i). Same generators => identical data order / augmentation for H and I."""
    dev = c.dev
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=wd)
    bs = min(bs, len(tr_t)); spe = max(1, len(tr_t) // bs); total = epochs * spe
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / max(warmup, 1)) * 0.5 * (1 + np.cos(np.pi * min(s, total) / total)))
    gen = torch.Generator(device=dev); gen.manual_seed(seed)
    yv = c.y[c.idx["va"]].cpu().numpy().astype(int); pw = torch.tensor(pos_weight, device=dev)
    best, hist, snap, t_train = None, [], None, 0.0
    for ep in range(epochs):
        model.train(); t0 = time.time()
        perm = tr_t[torch.randperm(len(tr_t), device=dev, generator=gen)]
        run, n = torch.zeros((), device=dev), 0
        for s in range(spe):
            bi = perm[s * bs:(s + 1) * bs]
            x = c.imgs[bi].permute(0, 3, 1, 2).float().div_(255.0)
            x = augment(x, gen); x = (x - c.mean) / c.std
            if sample_w is None:
                loss = F.binary_cross_entropy_with_logits(model(x).reshape(-1), c.y[bi], pos_weight=pw)
            else:
                loss = (F.binary_cross_entropy_with_logits(model(x).reshape(-1), c.y[bi], pos_weight=pw, reduction="none") * sample_w[bi]).mean()
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step(); sched.step()
            if post_step: post_step()
            run += loss.detach() * len(bi); n += len(bi)
        if dev.type == "cuda": torch.cuda.synchronize()
        dt = time.time() - t0; t_train += dt
        if not torch.isfinite(run): raise RuntimeError("non-finite loss")
        sv, sn = epoch_eval(model, ep) if epoch_eval else (scores(model, c, c.idx["va"]), None)
        thr, acer, _ = best_threshold(yv, sv); m = summarize(yv, sv, thr)
        h = dict(epoch=ep + 1, train_loss=(run / n).item(), val_acer=m["acer"], val_auc=m["auc"], val_thr=thr, epoch_time_s=dt, steps=spe)
        hist.append(h); key = (m["acer"], -m["auc"])
        if best is None or key < best:
            best = key; snap = sn if sn is not None else {k: v.detach().clone() for k, v in model.state_dict().items()}; h["best"] = True
        log(f"[{tag}] ep {ep + 1}/{epochs} loss {h['train_loss']:.4f} val_acer {m['acer']:.4f} auc {m['auc']:.5f} {dt:.0f}s {'*' if h.get('best') else ''}")
    return snap, hist, t_train, spe * epochs


# ----------------------------------------------------------------------------------------------- Baseline I: compression-sensitivity weights
def sensitivity_weights(c, start, masks, tr_t, alpha, shuffle_seed=None):
    """w_i = 1 + alpha*min(Delta_i/q95_class,1), Delta_i = max(0, BCE(prune+FP16 model) - BCE(reference FP32 model)); mean w = 1 per class. D_train(coreset) only."""
    t0 = time.time(); y = c.y[tr_t]
    ref = logits_of(start, c, tr_t)
    comp = copy.deepcopy(start)
    layers = dict(prune_targets(comp))
    for n, mk in masks.items(): layers[n].weight.data.mul_(mk)
    comp = comp.half()
    lc = logits_of(comp, c, tr_t, half=True)
    l_ref = F.binary_cross_entropy_with_logits(ref, y, reduction="none"); l_c = F.binary_cross_entropy_with_logits(lc, y, reduction="none")
    delta = (l_c - l_ref).clamp_min(0); w = torch.ones_like(delta)
    stats = {}
    for k in (0, 1):
        sel = y == k
        d = delta[sel]; q = torch.quantile(d, 0.95) if d.numel() > 1 else d.max()
        dn = (d / (q + 1e-8)).clamp(max=1.0)
        if shuffle_seed is not None:
            g = torch.Generator(device="cpu"); g.manual_seed(shuffle_seed + k); dn = dn[torch.randperm(len(dn), generator=g).to(dn.device)]
        wk = 1 + alpha * dn; wk = wk / wk.mean(); w[sel] = wk
        stats[f"class{k}"] = dict(n=int(sel.sum()), delta_mean=float(d.mean()), delta_q95=float(q), delta_max=float(d.max()), frac_delta_gt0=float((d > 0).float().mean()),
                                  w_min=float(wk.min()), w_max=float(wk.max()), w_std=float(wk.std()))
    if c.dev.type == "cuda": torch.cuda.synchronize()
    sw = torch.ones(len(c.y), device=c.dev); sw[tr_t] = w
    stats["loss_ref_mean"] = float(l_ref.mean()); stats["loss_compressed_mean"] = float(l_c.mean())
    return sw, stats, time.time() - t0


def exp_hi(c, out, ratio, prune, seed, variant, alpha=ALPHA):
    """variant: H (ordinary fine-tuning), I (sensitivity-weighted), Ishuf (weights permuted within class). F = the same run's FP32 evaluation."""
    suffix = "" if variant == "H" else "_rho0.2" if variant in ("Iswap", "Hswaprand") else f"_a{alpha:g}" if variant == "I" and alpha != ALPHA else "_a2"
    exp = f"{variant}_kc{ratio}_u{prune}_s{seed}{suffix}"
    seed_all(seed); dev = c.dev
    tr_t = coreset_rows(c, ratio); start = load_start(ratio, dev)
    ev0 = full_eval(c, scores(start, c, c.idx["va"]), scores(start, c, c.idx["te"]))             # start model (Baseline D) through the same evaluator
    model = copy.deepcopy(start)
    masks, n_elig = make_masks(model, prune / 100)                                               # identical for H / I / Ishuf (deterministic from start weights)
    layers = dict(prune_targets(model))
    sw, wstats, t_score = (None, None, 0.0)
    tr_orig = tr_t
    if variant in ("Iswap", "Hswaprand"):
        masks_s, _ = make_masks(copy.deepcopy(start), prune / 100)
        tr_t, wstats, t_score = swap_membership(c, start, masks_s, tr_t, variant, seed)
    if variant in ("I", "Ishuf"):
        sw, wstats, t_score = sensitivity_weights(c, start, masks, tr_t, alpha, shuffle_seed=seed if variant == "Ishuf" else None)
    for n, mk in masks.items(): layers[n].weight.data.mul_(mk)
    pairs = [(layers[n].weight, mk) for n, mk in masks.items()]
    zeros0 = sum(int((w == 0).sum()) for w, _ in pairs); actual = zeros0 / n_elig
    yv = c.y[c.idx["va"]].cpu().numpy().astype(int)
    sv0 = scores(model, c, c.idx["va"]); thr0, _, _ = best_threshold(yv, sv0); before = summarize(yv, sv0, thr0)

    def post():
        for w, mk in pairs: w.data.mul_(mk)
    y = c.y[tr_t]; pw = float((y == 0).sum() / (y == 1).sum())
    snap, hist, t_train, steps = train_loop_w(model, c, tr_t, FT_EPOCHS, FT_LR, FT_WD, FT_WARM, pw, sample_w=sw, post_step=post, seed=seed, tag=exp)
    model.load_state_dict(snap); post()
    assert sum(int((w == 0).sum()) for w, _ in pairs) >= zeros0, "masked weights were restored"
    ev32 = full_eval(c, scores(model, c, c.idx["va"]), scores(model, c, c.idx["te"]))             # Baseline F (pruning + coreset), FP32
    d = os.path.join(out, exp); os.makedirs(d, exist_ok=True)
    m32 = copy.deepcopy(model).cpu(); torch.save(m32, os.path.join(d, "model_fp32.pth")); pk32 = pack_sparse(m32, os.path.join(d, "compressed_fp32"))      # Baseline F artifact (FP32 pruned coreset model)
    m16 = copy.deepcopy(model).half()
    dts = {str(p.dtype) for p in m16.parameters()} | {str(b.dtype) for b in m16.buffers() if b.is_floating_point()}; assert dts == {"torch.float16"}, dts
    sv, st = scores(m16, c, c.idx["va"], "half"), scores(m16, c, c.idx["te"], "half")
    assert np.isfinite(sv).all() and np.isfinite(st).all()
    ev16 = full_eval(c, sv, st)                                                                  # Baseline H / I deployed precision
    m16 = m16.cpu()
    zt, zn = zero_stats(m16); assert (zt - zn) / zt >= 0.0
    pk = pack_sparse(m16, os.path.join(d, "compressed"))
    tot, nz = sparsity_report(m16)
    extra = dict(baseline_id="I" if variant in ("I", "Iswap") else "H" if variant == "H" else "I-control", variant=variant, coreset_ratio=ratio / 100, prune_target=prune / 100, finetune_seed=seed)
    return finish(out, exp, m16, dict(
        eval=ev16, eval_fp32=ev32, eval_start_fp32_unpruned=ev0, val_before_finetune_fp32=before, precision="fp16",
        method=("H: " if variant == "H" else "I: compression-sensitivity-weighted " if variant == "I" else "I-swap (exploratory, membership swapped toward high-sensitivity pool rows, rho=0.2): " if variant == "Iswap" else "H-swap-random control (rho=0.2 random pool rows): " if variant == "Hswaprand" else "I-shuf control: permuted-weight ") + f"K-center {ratio}% coreset model (fresh ImageNet init, Checkpoint-2 D_kcenter_{ratio}) -> global-L1 unstructured prune {prune}% -> {FT_EPOCHS}-epoch fine-tune on the SAME coreset -> FP16 cast",
        n_train=int(len(tr_t)), train_fraction=len(tr_t) / len(c.idx["tr"]), eligible_params=n_elig, target_sparsity_eligible=prune / 100, actual_sparsity_eligible=actual,
        actual_sparsity_final_eligible=1 - zn / zt, finetune_epochs=FT_EPOCHS, finetune_lr=FT_LR, finetune_steps=steps, warmup_steps=FT_WARM, alpha=alpha if variant != "H" else None,
        train_time_s=t_train, score_time_s=t_score, swap_stats=wstats if variant in ("Iswap", "Hswaprand") else None, selection_time_s=kc_selection_time(), history=hist, sensitivity_stats=wstats, dtype_check=sorted(dts),
        csr16_bytes=pk["csr16"], bitmap_bytes=pk["bitmap"], runtime_weight_bytes_dense_fp16=2 * tot, macs=macs_of(m16), macs_nonzero_theoretical=macs_density(m16),
        fp32_artifact="model_fp32.pth", fp32_file_bytes=os.path.getsize(os.path.join(d, "model_fp32.pth")), fp32_csr16_bytes=pk32["csr16"], fp32_bitmap_bytes=pk32["bitmap"],
        init="Checkpoint-2 K-center coreset model (ImageNet init, trained only on the coreset); Baseline A not used"), c, extra)


# ----------------------------------------------------------------------------------------------- exploratory "stronger" I: membership swap (docs/experiment_protocol_checkpoint3_addendum2.md)
RHO = 0.2


@torch.no_grad()
def deltas_for(c, start, masks, idx_t):
    """Delta_i = max(0, BCE(prune+FP16 model) - BCE(reference FP32 model)) for the rows idx_t (D_train only)."""
    y = c.y[idx_t]; ref = logits_of(start, c, idx_t)
    comp = copy.deepcopy(start); layers = dict(prune_targets(comp))
    for n, mk in masks.items(): layers[n].weight.data.mul_(mk)
    lc = logits_of(comp.half(), c, idx_t, half=True)
    return (F.binary_cross_entropy_with_logits(lc, y, reduction="none") - F.binary_cross_entropy_with_logits(ref, y, reduction="none")).clamp_min(0)


def swap_membership(c, start, masks, tr_t, variant, seed, rho=RHO):
    t0 = time.time(); pool_mask = torch.ones(len(c.y), dtype=torch.bool, device=c.dev); pool_mask[:] = False; pool_mask[c.idx["tr"]] = True; pool_mask[tr_t] = False
    pool = torch.nonzero(pool_mask).flatten(); y_pool = c.y[pool]; y_s = c.y[tr_t]
    d_pool = deltas_for(c, start, masks, pool) if variant == "Iswap" else None
    g = torch.Generator(device="cpu"); g.manual_seed(seed); keep, add, st = [], [], {}
    for k in (0, 1):
        sk = tr_t[y_s == k]; m = int(round(rho * len(sk)))
        drop = torch.randperm(len(sk), generator=g)[:m].to(c.dev); kmask = torch.ones(len(sk), dtype=torch.bool, device=c.dev); kmask[drop] = False
        keep.append(sk[kmask]); pk = pool[y_pool == k]
        if variant == "Iswap": sel = pk[torch.topk(d_pool[y_pool == k], m).indices]; st[f"class{k}"] = dict(m=m, added_delta_mean=float(d_pool[y_pool == k][torch.topk(d_pool[y_pool == k], m).indices].mean()), pool_delta_mean=float(d_pool[y_pool == k].mean()))
        else: sel = pk[torch.randperm(len(pk), generator=g)[:m].to(c.dev)]; st[f"class{k}"] = dict(m=m)
        add.append(sel)
    new = torch.cat(keep + add); assert len(new) == len(tr_t) and len(torch.unique(new)) == len(new)
    assert bool((c.man.split.values[c.sel[new.cpu().numpy()]] == "train").all()), "swap must stay inside D_train"
    if c.dev.type == "cuda": torch.cuda.synchronize()
    st.update(pool_size=int(len(pool)), n_swapped=int(sum(len(a) for a in add)), frac_swapped=rho, overlap_with_original=float(torch.isin(new, tr_t).float().mean()))
    return new, st, time.time() - t0


# ----------------------------------------------------------------------------------------------- Baseline E / G: FP16 casts and INT8 (PTQ, QAT)
def _fp16_of(c, out, exp, src_model, extra_res, extra):
    model = copy.deepcopy(src_model).float().cpu(); zt0, zn0 = zero_stats(model)
    m16 = model.half().to(c.dev)
    dts = {str(p.dtype) for p in m16.parameters()} | {str(b.dtype) for b in m16.buffers() if b.is_floating_point()}; assert dts == {"torch.float16"}, dts
    sv, st = scores(m16, c, c.idx["va"], "half"), scores(m16, c, c.idx["te"], "half"); assert np.isfinite(sv).all() and np.isfinite(st).all()
    ev = full_eval(c, sv, st); m16 = m16.cpu(); zt, zn = zero_stats(m16)
    assert zn <= zn0, "FP16 cast created non-zero weights from zeros"; assert (zt - zn) >= (zt0 - zn0), "zeros disappeared"       # masks effective after the cast (a few more zeros from underflow are possible)
    d = os.path.join(out, exp); os.makedirs(d, exist_ok=True); tot, nz = sparsity_report(m16)
    res = dict(eval=ev, precision="fp16", macs=macs_of(m16), zero_weights_before_cast=zt0 - zn0, zero_weights_after_cast=zt - zn, dtype_check=sorted(dts), runtime_weight_bytes_dense_fp16=2 * tot, **extra_res)
    if zt - zn > 0: pk = pack_sparse(m16, os.path.join(d, "compressed")); res.update(csr16_bytes=pk["csr16"], bitmap_bytes=pk["bitmap"], macs_nonzero_theoretical=macs_density(m16))
    return finish(out, exp, m16, res, c, extra)


def exp_E_fp16(c, out, prune):
    exp = f"E_u{prune}_fp16"; seed_all()
    src = torch.load(os.path.join(C2DIR, f"B_unstructured_{prune}", "model.pth"), map_location="cpu", weights_only=False)
    b = json.load(open(os.path.join(C2DIR, f"B_unstructured_{prune}", "result.json")))
    return _fp16_of(c, out, exp, src, dict(method=f"E: Baseline A -> unstructured global-L1 {prune}% pruning + 3-epoch fine-tune on D_train (Checkpoint-2 B_unstructured_{prune}) -> FP16 cast",
                                             n_train=b["n_train"], actual_sparsity_eligible=b["actual_sparsity_eligible"], target_sparsity_eligible=prune / 100, source_exp=f"B_unstructured_{prune}", sparse_csr_bytes_fp32_int32=b.get("sparse_csr_bytes")),
                    dict(baseline_id="E", prune_target=prune / 100, coreset_ratio=1.0))


def exp_G_fp16(c, out, ratio):
    exp = f"G_fp16_kc{ratio}"; seed_all(); src = load_start(ratio, torch.device("cpu"))
    return _fp16_of(c, out, exp, src, dict(method=f"G: K-center {ratio}% coreset FP32 model (Checkpoint-2 D_kcenter_{ratio}) -> FP16 cast (no retraining; not PTQ/QAT)", n_train=int(len(coreset_rows(c, ratio))),
                                             source_exp=f"D_kcenter_{ratio}", train_fraction=ratio / 100), dict(baseline_id="G", coreset_ratio=ratio / 100))


def ptq_model(model_cpu, c, calib_t):
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    torch.backends.quantized.engine = "x86"
    prepared = prepare_fx(copy.deepcopy(model_cpu).float().cpu().eval(), get_default_qconfig_mapping("x86"), (torch.randn(1, 3, RES, RES),))
    with torch.no_grad():
        for i in range(0, len(calib_t), 64): prepared(to_input(c.imgs[calib_t[i:i + 64]].cpu(), c.mean.cpu(), c.std.cpu()))
    return convert_fx(prepared)


def int8_zero_frac(qm):
    z = t = 0
    for m in qm.modules():
        if hasattr(m, "weight") and callable(m.weight):
            try:
                w = m.weight()
                if w.is_quantized: z += int((w.int_repr().to(torch.int32) - (w.q_per_channel_zero_points().view(-1, *([1] * (w.dim() - 1))).to(torch.int32) if w.qscheme() in (torch.per_channel_affine,) else 0) == 0).sum()); t += w.numel()
            except Exception: pass
    return z, t


def _int8_result(c, out, exp, qm, res, extra):
    tq, wdt = c2._q_modules(qm); assert any("Conv2d" in k for k in tq), tq
    torch.set_num_threads(2); t1 = time.time()
    ev = full_eval(c, scores(qm, c, c.idx["va"], "cpu", 128), scores(qm, c, c.idx["te"], "cpu", 128))
    z, t = int8_zero_frac(qm)
    return finish(out, exp, qm, dict(eval=ev, precision="int8 (weights qint8 per-channel, activations quint8), PyTorch FX, x86 backend, CPU", quantized_module_types=tq, weight_dtypes=wdt, int8_zero_weight_frac=(z / t if t else None),
                                     eval_time_cpu_s=time.time() - t1, **res), c, dict(int8=True, **extra))


def calib_from(c, tr_t, n=1024):
    n = min(n, len(tr_t)); rs = np.random.RandomState(SEED)
    return torch.as_tensor(np.sort(rs.choice(tr_t.cpu().numpy(), n, replace=False)), device=c.dev)


def exp_ptq_on(c, out, exp, model_cpu, tr_t, meta, extra):
    seed_all(); t0 = time.time(); calib = calib_from(c, tr_t); qm = ptq_model(model_cpu, c, calib)
    return _int8_result(c, out, exp, qm, dict(method=meta + f"; INT8 static PTQ, calibration = {len(calib)} images from {extra.get('calib_source')}", n_calib=len(calib), macs=macs_of(model_cpu), quantize_time_s=time.time() - t0, n_train=0), extra)


def exp_qat_on(c, out, exp, model_cpu, tr_t, meta, extra, epochs=Q_EPOCHS, lr=Q_LR, keep_zeros=False):
    from torch.ao.quantization import disable_observer, get_default_qat_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_qat_fx
    torch.backends.quantized.engine = "x86"; seed_all(); macs = macs_of(model_cpu)
    m = copy.deepcopy(model_cpu).float().cpu(); m.train()
    prepared = prepare_qat_fx(m, get_default_qat_qconfig_mapping("x86"), (torch.randn(1, 3, RES, RES),)).to(c.dev)
    assert sum(1 for x in prepared.modules() if "FakeQuantize" in type(x).__name__) > 0
    wm = [(x.weight, (x.weight != 0).float()) for x in prepared.modules() if isinstance(getattr(x, "weight", None), nn.Parameter) and x.weight.ndim >= 2] if keep_zeros else []

    def post():
        for w, mk in wm: w.data.mul_(mk)

    def epoch_eval(mm, ep):
        mm.apply(disable_observer); mm.apply(torch.ao.nn.intrinsic.qat.freeze_bn_stats)
        q = convert_fx(copy.deepcopy(mm).cpu().eval()); torch.set_num_threads(2)
        return scores(q, c, c.idx["va"], "cpu", 128), q
    y = c.y[tr_t]; pw = float((y == 0).sum() / (y == 1).sum())
    snap, hist, t_train, steps = train_loop_w(prepared, c, tr_t, epochs, lr, 0.01, 20, pw, post_step=post if keep_zeros else None, epoch_eval=epoch_eval, tag=exp)
    return _int8_result(c, out, exp, snap, dict(method=meta + f"; INT8 QAT (FX prepare_qat, fake-quant + STE) {epochs} epochs on {extra.get('calib_source')}" + ("; masks re-applied after every step" if keep_zeros else ""),
                                              n_train=int(len(tr_t)), macs=macs, finetune_epochs=epochs, finetune_lr=lr, finetune_steps=steps, train_time_s=t_train, history=hist), extra)


def exp_E_int8(c, out, prune, kind):
    exp = f"E_u{prune}_int8{kind}"; src = torch.load(os.path.join(C2DIR, f"B_unstructured_{prune}", "model.pth"), map_location="cpu", weights_only=False)
    meta = f"E: Baseline A -> unstructured {prune}% pruning + fine-tune (Checkpoint-2 B_unstructured_{prune})"
    ex = dict(baseline_id="E", prune_target=prune / 100, coreset_ratio=1.0, calib_source="D_train (full)")
    return exp_ptq_on(c, out, exp, src, c.idx["tr"], meta, ex) if kind == "ptq" else exp_qat_on(c, out, exp, src, c.idx["tr"], meta, ex, keep_zeros=True)


def exp_G_int8(c, out, ratio, kind):
    exp = f"G_{kind}_kc{ratio}"; tr_t = coreset_rows(c, ratio); src = load_start(ratio, torch.device("cpu"))
    meta = f"G: K-center {ratio}% coreset FP32 model (Checkpoint-2 D_kcenter_{ratio})"
    ex = dict(baseline_id="G", coreset_ratio=ratio / 100, calib_source=f"the K-center {ratio}% coreset rows (D_train only)", train_fraction=ratio / 100)
    return exp_ptq_on(c, out, exp, src, tr_t, meta, ex) if kind == "ptq" else exp_qat_on(c, out, exp, src, tr_t, meta, ex)


# ----------------------------------------------------------------------------------------------- diagnostic: where does INT8 PTQ of Baseline A lose accuracy? (D_val only; no test data)
def exp_diag_ptq(c, out):
    """Leave-out / prefix PTQ variants of Baseline A. Each variant keeps some modules in FP32 (qconfig None) and quantizes the rest with the default x86 INT8 PTQ.
    Evaluated on D_val ONLY (AUROC, validation-optimal ACER). Purpose: localise the Checkpoint-2 PTQ collapse. Evidence is correlational (ablation), not a proof of mechanism."""
    from torch.ao.quantization import get_default_qconfig_mapping
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    exp = "DIAG_ptq_baseline_A"; torch.backends.quantized.engine = "x86"; torch.set_num_threads(2)
    base, _ = c2.load_A(torch.device("cpu"))
    yv = c.y[c.idx["va"]].cpu().numpy().astype(int)
    rest = lambda k: rf"features\.({'|'.join(str(i) for i in range(k + 1, 13))})(\..*)?|classifier(\..*)?"
    variants = {"default (all quantized)": ([], 1024), "calibration 4096 imgs": ([], 4096), "SE fc1/fc2 kept FP32": ([r".*\.fc[12]"], 1024), "stem conv kept FP32": ([r"features\.0(\..*)?"], 1024),
                "classifier (2 Linear) kept FP32": ([r"classifier(\..*)?"], 1024), "last conv (features.12) kept FP32": ([r"features\.12(\..*)?"], 1024),
                "stem+classifier+last conv FP32": ([r"features\.0(\..*)?", r"classifier(\..*)?", r"features\.12(\..*)?"], 1024)}
    for k in (1, 4, 8, 11): variants[f"only features[0..{k}] quantized, rest FP32"] = ([rest(k)], 1024)
    res = []; calib_all = calib_from(c, c.idx["tr"], 4096)
    for name, (regs, ncal) in variants.items():
        try:
            qmap = get_default_qconfig_mapping("x86")
            for r_ in regs: qmap.set_module_name_regex(r_, None)
            prepared = prepare_fx(copy.deepcopy(base).eval(), qmap, (torch.randn(1, 3, RES, RES),))
            cal = calib_all[:ncal]
            with torch.no_grad():
                for i in range(0, len(cal), 64): prepared(to_input(c.imgs[cal[i:i + 64]].cpu(), c.mean.cpu(), c.std.cpu()))
            qm = convert_fx(prepared); sv = scores(qm, c, c.idx["va"], "cpu", 128)
            thr, _, _ = best_threshold(yv, sv); m = summarize(yv, sv, thr)
            nq = sum(1 for x in qm.modules() if ".quantized." in type(x).__module__ and "Conv2d" in type(x).__name__)
            res.append(dict(variant=name, val_auc=m["auc"], val_acer=m["acer"], quantized_convs=nq, n_calib=ncal)); log("DIAG", res[-1])
        except Exception as ex:
            res.append(dict(variant=name, error=f"{type(ex).__name__}: {ex}"[:200])); log("DIAG fail", name, ex)
    os.makedirs(os.path.join(out, exp), exist_ok=True)
    json.dump(dict(exp_id=exp, status="completed", partition="D_val only", model="Baseline A (FP32)", variants=res), open(os.path.join(out, exp, "diag.json"), "w"), indent=1)
    json.dump(dict(exp_id=exp, status="diagnostic"), open(os.path.join(out, exp, "failed.json"), "w"))


def exp_diag_ptq2(c, out):
    """Second INT8 diagnostic on Baseline A (D_val ONLY): is the collapse caused by the 7-bit activation range of the default x86 qconfig (reduce_range=True) or by quantizing the input?"""
    from torch.ao.quantization import QConfig, QConfigMapping, get_default_qconfig_mapping
    from torch.ao.quantization.observer import HistogramObserver, MinMaxObserver, default_per_channel_weight_observer
    from torch.ao.quantization.quantize_fx import convert_fx, prepare_fx
    exp = "DIAG2_ptq_baseline_A"; torch.backends.quantized.engine = "x86"; torch.set_num_threads(2)
    base, _ = c2.load_A(torch.device("cpu")); yv = c.y[c.idx["va"]].cpu().numpy().astype(int); cal = calib_from(c, c.idx["tr"], 1024); res = []

    def rec(name, sv, extra=None):
        thr, _, _ = best_threshold(yv, sv); m = summarize(yv, sv, thr); res.append(dict(variant=name, val_auc=m["auc"], val_acer=m["acer"], **(extra or {}))); log("DIAG2", res[-1])

    def ptq(name, qmap, float_first=False):
        try:
            prepared = prepare_fx(copy.deepcopy(base).eval(), qmap, (torch.randn(1, 3, RES, RES),))
            with torch.no_grad():
                for i in range(0, len(cal), 64): prepared(to_input(c.imgs[cal[i:i + 64]].cpu(), c.mean.cpu(), c.std.cpu()))
            rec(name, scores(convert_fx(prepared), c, c.idx["va"], "cpu", 128))
        except Exception as ex: res.append(dict(variant=name, error=f"{type(ex).__name__}: {ex}"[:200]))
    w = default_per_channel_weight_observer
    for name, act in (("activations 8-bit (reduce_range=False), histogram observer", HistogramObserver.with_args(reduce_range=False)), ("activations 8-bit, MinMax observer", MinMaxObserver.with_args(reduce_range=False)),
                      ("activations 7-bit (reduce_range=True), MinMax observer", MinMaxObserver.with_args(reduce_range=True))):
        ptq(name, QConfigMapping().set_global(QConfig(activation=act, weight=w)))
    qm2 = QConfigMapping().set_global(QConfig(activation=HistogramObserver.with_args(reduce_range=False), weight=w)); qm2.set_module_name_regex(r"features\.0(\..*)?", None); ptq("8-bit activations + stem conv kept FP32", qm2)
    # input-only fake quantization on the FP32 network (isolates the effect of quantizing the normalised input image)
    for rr, lab in ((True, "7-bit"), (False, "8-bit")):
        obs = HistogramObserver(dtype=torch.quint8, reduce_range=rr)
        with torch.no_grad():
            for i in range(0, len(cal), 64): obs(to_input(c.imgs[cal[i:i + 64]].cpu(), c.mean.cpu(), c.std.cpu()))
        sc, zp = obs.calculate_qparams(); qmin, qmax = (0, 127) if rr else (0, 255); out_s = []
        with torch.no_grad():
            for i in range(0, len(c.idx["va"]), 256):
                x = to_input(c.imgs[c.idx["va"][i:i + 256]].cpu(), c.mean.cpu(), c.std.cpu()); x = torch.fake_quantize_per_tensor_affine(x, float(sc), int(zp), qmin, qmax)
                out_s.append(base(x).reshape(-1))
        rec(f"FP32 network, only the input image fake-quantized ({lab})", torch.sigmoid(torch.cat(out_s)).double().numpy(), dict(input_scale=float(sc), input_zero_point=int(zp)))
    os.makedirs(os.path.join(out, exp), exist_ok=True)
    json.dump(dict(exp_id=exp, status="completed", partition="D_val only", model="Baseline A (FP32)", variants=res), open(os.path.join(out, exp, "diag.json"), "w"), indent=1)
    json.dump(dict(exp_id=exp, status="diagnostic"), open(os.path.join(out, exp, "failed.json"), "w"))


def exp_diag_ptq3(c, out):
    """Third INT8 diagnostic on Baseline A (D_val ONLY): emulate INT8 with FakeQuantize modules (FX QAT graph, x86 qconfig; FP32 arithmetic) and enable weights / activations separately.
    Observers = moving-average min/max (not the histogram observer of real PTQ), so numbers are not identical to PTQ; they isolate which kind of quantization hurts."""
    from torch.ao.quantization import get_default_qat_qconfig_mapping
    from torch.ao.quantization.fake_quantize import FakeQuantizeBase
    from torch.ao.quantization.quantize_fx import prepare_qat_fx
    exp = "DIAG3_fakequant_baseline_A"; torch.set_num_threads(2)
    base, _ = c2.load_A(torch.device("cpu")); base.train()
    prepared = prepare_qat_fx(base, get_default_qat_qconfig_mapping("x86"), (torch.randn(1, 3, RES, RES),)); prepared.eval()
    fqs = [(n, m) for n, m in prepared.named_modules() if isinstance(m, FakeQuantizeBase)]
    isw = lambda n: "weight_fake_quant" in n
    yv = c.y[c.idx["va"]].cpu().numpy().astype(int); cal = calib_from(c, c.idx["tr"], 1024); res = []
    for n, m in fqs: m.enable_observer(); m.disable_fake_quant()
    with torch.no_grad():
        for i in range(0, len(cal), 64): prepared(to_input(c.imgs[cal[i:i + 64]].cpu(), c.mean.cpu(), c.std.cpu()))
    for n, m in fqs: m.disable_observer()
    for name, wq, aq in (("FP32 reference (all fake-quant off)", False, False), ("weights only fake-quantized (per-channel int8)", True, False), ("activations only fake-quantized (per-tensor uint8)", False, True), ("weights + activations", True, True)):
        for n, m in fqs:
            on = wq if isw(n) else aq
            m.enable_fake_quant() if on else m.disable_fake_quant()
        sv = scores(prepared, c, c.idx["va"], "cpu", 128); thr, _, _ = best_threshold(yv, sv); mm = summarize(yv, sv, thr)
        res.append(dict(variant=name, val_auc=mm["auc"], val_acer=mm["acer"], n_weight_fq=sum(1 for n, _ in fqs if isw(n)), n_activation_fq=sum(1 for n, _ in fqs if not isw(n)))); log("DIAG3", res[-1])
    os.makedirs(os.path.join(out, exp), exist_ok=True)
    json.dump(dict(exp_id=exp, status="completed", partition="D_val only", model="Baseline A (FP32)", variants=res), open(os.path.join(out, exp, "diag.json"), "w"), indent=1)
    json.dump(dict(exp_id=exp, status="diagnostic"), open(os.path.join(out, exp, "failed.json"), "w"))


# ----------------------------------------------------------------------------------------------- sanity check: I with alpha = 0 must equal H
def exp_check(c, out):
    exp = "CHECK_alpha0_equals_H"; ratio, prune = 10, 50
    if done(out, exp): return
    seed_all(); tr_t = coreset_rows(c, ratio); start = load_start(ratio, c.dev); res = {}
    for name, w in (("H", False), ("I_alpha0", True)):
        seed_all(); model = copy.deepcopy(start); masks, _ = make_masks(model, prune / 100); layers = dict(prune_targets(model))
        for n, mk in masks.items(): layers[n].weight.data.mul_(mk)
        pairs = [(layers[n].weight, mk) for n, mk in masks.items()]
        sw = torch.ones(len(c.y), device=c.dev) if w else None
        y = c.y[tr_t]; pw = float((y == 0).sum() / (y == 1).sum())
        _, hist, _, _ = train_loop_w(model, c, tr_t, 2, FT_LR, FT_WD, FT_WARM, pw, sample_w=sw, post_step=lambda: [p.data.mul_(m) for p, m in pairs], seed=SEED, tag=name)
        res[name] = [h["val_acer"] for h in hist] + [h["train_loss"] for h in hist]
    os.makedirs(os.path.join(out, exp), exist_ok=True)
    json.dump(dict(exp_id=exp, status="completed", note="weighted loss path with all weights = 1 reproduces ordinary fine-tuning (H) up to GPU float non-associativity", H=res["H"], I_alpha0=res["I_alpha0"],
                   max_abs_diff=float(np.max(np.abs(np.array(res["H"]) - np.array(res["I_alpha0"]))))), open(os.path.join(out, exp, "result.json"), "w"), indent=1)


# ----------------------------------------------------------------------------------------------- benchmark representative artifacts
def run_bench(out):
    reps = [(e, kinds) for e, kinds in (("E_u50_fp16", ("cuda",)), ("E_u75_fp16", ("cuda",)), ("H_kc10_u50_s42_a2", ("cuda",)), ("H_kc10_u50_s42", ("cuda",)), ("I_kc10_u50_s42_a2", ("cuda",)), ("G_fp16_kc10", ("cuda",)),
                                      ("G_ptq_kc10", ("cpu",)), ("G_qat_kc10", ("cpu",)), ("E_u50_int8ptq", ("cpu",)), ("E_u50_int8qat", ("cpu",)))]
    for e, kinds in reps:
        rj = os.path.join(out, e, "result.json")
        if not os.path.exists(rj): continue
        art = os.path.join(out, e, json.load(open(rj))["artifact"]); bj = os.path.join(out, e, "bench.json")
        if os.path.exists(bj): continue
        b = {}
        for dev in kinds:
            r = subprocess.run([sys.executable, os.path.join(os.path.dirname(os.path.abspath(__file__)), "c2.py"), "bench_one", "--art", art, "--device", dev, "--threads", "2"], capture_output=True, text=True)
            try: b["cpu_2threads" if dev == "cpu" else "cuda"] = json.loads(r.stdout.strip().splitlines()[-1])
            except Exception: b["cpu_2threads" if dev == "cpu" else "cuda"] = dict(error=(r.stderr or "no output")[-300:])
        json.dump(b, open(bj, "w"), indent=1); log("bench", e)


# ----------------------------------------------------------------------------------------------- CLI
def build_table(c, out):
    t = {}
    for p in (50, 75, 90): t[f"E_u{p}_fp16"] = (lambda p=p: exp_E_fp16(c, out, p))
    for p in (50, 75):
        for k in ("ptq", "qat"): t[f"E_u{p}_int8{k}"] = (lambda p=p, k=k: exp_E_int8(c, out, p, k))
    for r in RATIOS:
        t[f"G_fp16_kc{r}"] = (lambda r=r: exp_G_fp16(c, out, r))
        for k in ("ptq", "qat"): t[f"G_{k}_kc{r}"] = (lambda r=r, k=k: exp_G_int8(c, out, r, k))
    for s in (42, 43, 44):
        for r in RATIOS:
            for p in PRUNES:
                t[f"H_kc{r}_u{p}_s{s}"] = (lambda r=r, p=p, s=s: exp_hi(c, out, r, p, s, "H"))
                t[f"I_kc{r}_u{p}_s{s}_a2"] = (lambda r=r, p=p, s=s: exp_hi(c, out, r, p, s, "I"))
                t[f"Ishuf_kc{r}_u{p}_s{s}_a2"] = (lambda r=r, p=p, s=s: exp_hi(c, out, r, p, s, "Ishuf"))
    for r in RATIOS:
        for p in PRUNES:
            for v in ("Iswap", "Hswaprand"): t[f"{v}_kc{r}_u{p}_s42_rho0.2"] = (lambda r=r, p=p, v=v: exp_hi(c, out, r, p, 42, v))
    for r, p in ((30, 75), (10, 75)):
        for a in (0.5, 1.0, 4.0): t[f"I_kc{r}_u{p}_s42_a{a:g}"] = (lambda r=r, p=p, a=a: exp_hi(c, out, r, p, 42, "I", a))
    t["CHECK_alpha0_equals_H"] = lambda: exp_check(c, out)
    t["DIAG_ptq"] = lambda: exp_diag_ptq(c, out)
    t["DIAG2_ptq"] = lambda: exp_diag_ptq2(c, out)
    t["DIAG3_fq"] = lambda: exp_diag_ptq3(c, out)
    return t


def expand(spec, table):
    groups = {"E": [k for k in table if k.startswith("E_u") and "fp16" in k], "Eint8": [k for k in table if k.startswith("E_u") and "int8" in k], "G": [k for k in table if k.startswith("G_")],
              "check": ["CHECK_alpha0_equals_H"], "SW42": [k for k in table if k.startswith(("Iswap_", "Hswaprand_"))], "alpha": [k for k in table if k.startswith("I_") and not k.endswith("_a2") and "_s42_a" in k]}
    for s in (42, 43, 44): groups[f"HI{s}"] = [k for k in table if (k.startswith(("H_", "I_", "Ishuf_"))) and k.split("_s")[1].split("_")[0] == str(s) and (k.startswith("H_") or k.endswith("_a2"))]
    for s_ in (42, 43, 44): groups[f"HIo{s_}"] = [k for k in groups[f"HI{s_}"] if not k.startswith("Ishuf_")]      # H and I only (no shuffled-weight control)
    out = []
    for x in spec.split(","):
        out += groups.get(x, [x])
    return out


def smoke_prep(out, c):
    os.makedirs(out, exist_ok=True)
    for r in RATIOS:
        os.makedirs(os.path.join(C2DIR, f"D_kcenter_{r}"), exist_ok=True); torch.save(build_model(pretrained=False, dropout=0.2), os.path.join(C2DIR, f"D_kcenter_{r}", "model.pth"))
    for p in (50, 75, 90):
        m = build_model(pretrained=False, dropout=0.2); masks, _ = make_masks(m, p / 100); L = dict(prune_targets(m))
        for n, mk in masks.items(): L[n].weight.data.mul_(mk)
        os.makedirs(os.path.join(C2DIR, f"B_unstructured_{p}"), exist_ok=True); torch.save(m, os.path.join(C2DIR, f"B_unstructured_{p}", "model.pth"))
        json.dump(dict(n_train=1, actual_sparsity_eligible=p / 100, sparse_csr_bytes=0), open(os.path.join(C2DIR, f"B_unstructured_{p}", "result.json"), "w"))


def main():
    global FT_EPOCHS, C2DIR, SMOKE
    ap = argparse.ArgumentParser(); ap.add_argument("cmd", choices=["run", "bench", "smoke"]); ap.add_argument("--exps", default="")
    ap.add_argument("--cache", default="/content/cache"); ap.add_argument("--manifest", default="/content/fas/results/baseline/split_manifest_trainpartition.csv.gz")
    ap.add_argument("--out", default="/content/runs/c3"); ap.add_argument("--c2", default="/content/runs/c2"); a = ap.parse_args()
    C2DIR = a.c2; os.makedirs(a.out, exist_ok=True)
    if a.cmd == "bench": run_bench(a.out); return
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if a.cmd == "smoke":
        SMOKE = True; FT_EPOCHS = 1
    c = load_ctx(a.cache, a.manifest, dev, synthetic=600 if SMOKE else 0)
    if SMOKE: smoke_prep(a.out, c)
    table = build_table(c, a.out)
    exps = expand(a.exps, table) if a.exps else list(table)
    for e in exps:
        if done(a.out, e): log("skip (done)", e); continue
        if e == "DIAG_ptq" and os.path.exists(os.path.join(a.out, "DIAG_ptq_baseline_A", "diag.json")): log("skip (done)", e); continue
        if e == "DIAG3_fq" and os.path.exists(os.path.join(a.out, "DIAG3_fakequant_baseline_A", "diag.json")): log("skip (done)", e); continue
        if e == "DIAG2_ptq" and os.path.exists(os.path.join(a.out, "DIAG2_ptq_baseline_A", "diag.json")): log("skip (done)", e); continue
        try: table[e]()
        except Exception as ex:
            import traceback; traceback.print_exc()
            os.makedirs(os.path.join(a.out, e), exist_ok=True); json.dump(dict(exp_id=e, status="failed", error=f"{type(ex).__name__}: {ex}"[:500]), open(os.path.join(a.out, e, "failed.json"), "w"))
        if dev == "cuda": torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
