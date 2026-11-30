#!/usr/bin/env python
"""Theoretical complexity of the saved FP32 model: parameters, MACs and FLOPs per image (batch 1), CPU only.

Two independent counts of the exact architecture stored in the checkpoint (loaded strictly):
  (1) torch.utils.flop_counter.FlopCounterMode  -> FLOPs (it counts one multiply-accumulate as 2 FLOPs); MACs = FLOPs / 2.
  (2) forward hooks on every Conv2d / Linear     -> MACs directly (Cout*Hout*Wout*Cin/groups*kh*kw ; in*out).
Convention: 1 MAC = 1 multiply + 1 add; FLOPs ~= 2 x MACs.
NOT counted (both methods): BatchNorm, Hardswish/ReLU/Hardsigmoid, pooling, the squeeze-excite channel-wise multiply,
residual additions, bias additions and the sigmoid. These are a small fraction of the compute of this network.

    python src/profile_model.py --ckpt checkpoints/best_fp32.pth --out results/baseline/eval/profile_fp32.json
"""
import argparse
import json
import os
import sys

import torch
import torch.nn as nn
from torch.utils.flop_counter import FlopCounterMode

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model


def hook_macs(model, x):
    rows, hs = [], []

    def conv_hook(m, i, o):
        macs = o.numel() // o.shape[0] * (m.in_channels // m.groups) * m.kernel_size[0] * m.kernel_size[1]
        rows.append(("conv", macs))

    def lin_hook(m, i, o):
        rows.append(("linear", m.in_features * m.out_features))

    for m in model.modules():
        if isinstance(m, nn.Conv2d): hs.append(m.register_forward_hook(conv_hook))
        elif isinstance(m, nn.Linear): hs.append(m.register_forward_hook(lin_hook))
    with torch.no_grad(): model(x)
    for h in hs: h.remove()
    return {"conv": sum(r[1] for r in rows if r[0] == "conv"), "linear": sum(r[1] for r in rows if r[0] == "linear"),
            "n_conv": sum(r[0] == "conv" for r in rows), "n_linear": sum(r[0] == "linear" for r in rows)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best_fp32.pth")
    ap.add_argument("--out", default="results/baseline/eval/profile_fp32.json")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    res = int(ck["res"])
    model = build_model(pretrained=False, dropout=ck["config"]["model"]["dropout"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model.eval()
    x = torch.randn(1, 3, res, res)
    with FlopCounterMode(display=False) as fc, torch.no_grad():
        model(x)
    flops_fc = fc.get_total_flops()
    hm = hook_macs(model, x)
    macs_hooks = hm["conv"] + hm["linear"]
    sd = ck["model_state_dict"]
    params = sum(p.numel() for p in model.parameters())
    nonzero = sum(int((p != 0).sum()) for p in model.parameters())
    out = dict(
        checkpoint=os.path.basename(a.ckpt), input_shape=[1, 3, res, res], torch=torch.__version__,
        convention="1 MAC = 1 multiply + 1 add; FLOPs ~= 2 x MACs; batch size 1; forward pass only",
        flopcounter_flops=int(flops_fc), flopcounter_macs=int(flops_fc // 2), flopcounter_gmacs=round(flops_fc / 2 / 1e9, 5),
        flopcounter_gflops=round(flops_fc / 1e9, 5),
        hooks_macs=int(macs_hooks), hooks_gmacs=round(macs_hooks / 1e9, 5), hooks_breakdown=hm,
        flopcounter_vs_hooks_rel_diff=abs(flops_fc / 2 - macs_hooks) / macs_hooks,
        not_counted="BatchNorm, Hardswish/ReLU/Hardsigmoid, pooling, squeeze-excite channel-wise multiply, residual adds, bias adds, sigmoid",
        params_total=params, params_nonzero=nonzero, params_fp32_bytes=params * 4,
        params_fp32_mib=round(params * 4 / 2**20, 4),
        state_dict_tensors_bytes=sum(t.numel() * t.element_size() for t in sd.values()),
        checkpoint_file_bytes=os.path.getsize(a.ckpt), checkpoint_file_mib=round(os.path.getsize(a.ckpt) / 2**20, 4))
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(out, open(a.out, "w"), indent=2)
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
