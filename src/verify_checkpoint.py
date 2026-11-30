#!/usr/bin/env python
"""Independent verification of a recovered checkpoint (runs on any machine, CPU is fine).

Checks: file exists & non-empty, SHA-256, loads into a FRESH build_model(pretrained=False) with strict=True,
all floating parameters are FP32, parameter count, finite inference on random + (optional) real face crops,
checkpoint metadata shows it is our own run (config / epoch / val metrics), and that it differs from raw ImageNet init.

    python src/verify_checkpoint.py checkpoints/best_fp32.pth [--resume checkpoints/last_fp32_resume.pth]
"""
import argparse
import hashlib
import json
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import IMAGENET_MEAN, IMAGENET_STD, build_model, count_params, logits


def sha256(p):
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("ckpt")
    ap.add_argument("--resume", default=None)
    ap.add_argument("--json", default=None, help="write the verification record here")
    a = ap.parse_args()
    assert os.path.exists(a.ckpt) and os.path.getsize(a.ckpt) > 0, "checkpoint missing/empty"
    rec = dict(file=a.ckpt, bytes=os.path.getsize(a.ckpt), sha256=sha256(a.ckpt), torch=torch.__version__)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    sd = ck["model_state_dict"]
    model = build_model(pretrained=False, dropout=ck["config"]["model"]["dropout"])
    model.load_state_dict(sd, strict=True)
    model.eval()
    float_dtypes = {str(t.dtype) for t in sd.values() if t.is_floating_point()}
    assert float_dtypes == {"torch.float32"}, f"non-FP32 tensors in checkpoint: {float_dtypes}"
    assert all(p.dtype == torch.float32 for p in model.parameters())
    rec.update(float_dtypes=sorted(float_dtypes), params=count_params(model), arch=ck["arch"], res=ck["res"],
               best_epoch=ck["epoch"] + 1, val_threshold=ck["val_threshold"], positive_class=ck["positive_class"],
               val_metrics={k: round(v, 5) for k, v in ck["val_metrics"].items() if isinstance(v, float)},
               trained_with=dict(seed=ck["config"]["seed"], epochs=ck["config"]["epochs"], lr=ck["config"]["optim"]["lr"],
                                 batch_size=ck["config"]["batch_size"], train_subset=ck["config"]["train_subset"],
                                 note=ck.get("note")))
    # inference smoke test (fixed random input; real-image check happens in evaluate.py on the VM)
    torch.manual_seed(0)
    x = (torch.rand(8, 3, ck["res"], ck["res"]) - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
    with torch.no_grad():
        p = torch.sigmoid(logits(model, x))
    assert torch.isfinite(p).all() and p.shape == (8,)
    rec["smoke_inference_p_spoof"] = [round(float(v), 4) for v in p]
    # sanity: the weights are NOT the raw ImageNet-initialised network (they were trained by us)
    base = build_model(pretrained=True, dropout=0.2)
    diff = sum((a_ - b_).abs().sum().item() for (_, a_), (_, b_) in zip(model.state_dict().items(), base.state_dict().items()) if a_.is_floating_point() and a_.shape == b_.shape and a_.shape[0] != 1)
    rec["l1_distance_from_imagenet_init"] = round(diff, 2)
    assert diff > 1.0, "weights identical to ImageNet init?!"
    if a.resume:
        r = torch.load(a.resume, map_location="cpu", weights_only=False)
        rec["resume_ckpt"] = dict(bytes=os.path.getsize(a.resume), sha256=sha256(a.resume), epoch=r["epoch"] + 1,
                                  keys=sorted(r.keys()), has_optimizer=bool(r["optimizer"]), has_scheduler=bool(r["scheduler"]))
    print(json.dumps(rec, indent=2))
    if a.json:
        json.dump(rec, open(a.json, "w"), indent=2)
    print("VERIFY OK")


if __name__ == "__main__":
    main()
