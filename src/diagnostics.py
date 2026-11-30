#!/usr/bin/env python
"""Shortcut / leakage probes for the trained baseline (reporting only; thresholds stay the validation-selected one).
Perturbs the subject-disjoint test inputs and re-scores them:
  gray, blur, down64 (128->64->128), center64 (centre 64x64 crop upsampled), border_mask (outer 24px zeroed),
  shuffle_rows_test (sanity: scores on label-shuffled data must give AUC~0.5)
plus a CPU-vs-GPU parity number and VM-side score for a fixed seeded random input."""
import argparse, json, os, sys
import numpy as np, pandas as pd, torch, torch.nn.functional as F
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data import load_images, load_meta, clean_labels
from metrics import summarize
from model import IMAGENET_MEAN, IMAGENET_STD, build_model, logits

ap = argparse.ArgumentParser(); ap.add_argument("--run", default="/content/runs/baseline"); ap.add_argument("--cache", default="/content/cache")
a = ap.parse_args()
dev = torch.device("cuda")
ck = torch.load(os.path.join(a.run, "best_fp32.pth"), map_location="cpu", weights_only=False)
m = build_model(False, ck["config"]["model"]["dropout"]); m.load_state_dict(ck["model_state_dict"]); m = m.to(dev).eval()
thr = ck["val_threshold"]
mean = torch.tensor(IMAGENET_MEAN, device=dev).view(1, 3, 1, 1); std = torch.tensor(IMAGENET_STD, device=dev).view(1, 3, 1, 1)
man = pd.read_csv(os.path.join(a.run, "split_manifest_trainpartition.csv.gz")); meta = load_meta(a.cache, "train")
idx = np.flatnonzero((man.split == "test_sd").values); y = meta.label.values[idx].astype(int)
imgs = load_images(a.cache, "train", dev, idx)

def score(tf):
    out = []
    with torch.no_grad():
        for i in range(0, len(imgs), 1024):
            x = imgs[i:i + 1024].permute(0, 3, 1, 2).float() / 255.0
            out.append(torch.sigmoid(logits(m, (tf(x) - mean) / std)))
    return torch.cat(out).double().cpu().numpy()

def blur(x):
    k = torch.tensor([1, 4, 6, 4, 1], device=x.device, dtype=torch.float32); k = (k[:, None] * k[None]) / 256
    return F.conv2d(F.pad(x, (2, 2, 2, 2), mode="reflect"), k.expand(3, 1, 5, 5).contiguous(), groups=3)
def border(x): x = x.clone(); x[:, :, :24] = 0; x[:, :, -24:] = 0; x[:, :, :, :24] = 0; x[:, :, :, -24:] = 0; return x
T = dict(identity=lambda x: x,
         gray=lambda x: x.mean(1, keepdim=True).expand(-1, 3, -1, -1),
         blur5=blur,
         down64=lambda x: F.interpolate(F.interpolate(x, size=64, mode="bilinear", antialias=True), size=128, mode="bilinear"),
         center64=lambda x: F.interpolate(x[:, :, 32:96, 32:96], size=128, mode="bilinear"),
         border_mask24=border)
R = {}
for k, f in T.items():
    s = score(f); r = summarize(y, s, thr); R[k] = {q: round(r[q], 5) for q in ("auc", "acer", "apcer", "bpcer")}
    print(k, R[k], flush=True)
s = score(T["identity"]); rng = np.random.RandomState(0)
R["label_shuffled_sanity_auc"] = round(summarize(rng.permutation(y), s, thr)["auc"], 4)
torch.manual_seed(0)
x = (torch.rand(8, 3, 128, 128) - torch.tensor(IMAGENET_MEAN).view(1, 3, 1, 1)) / torch.tensor(IMAGENET_STD).view(1, 3, 1, 1)
with torch.no_grad():
    R["parity_random_input_p_spoof_cuda"] = [round(float(v), 4) for v in torch.sigmoid(logits(m, x.to(dev))).cpu()]
    R["parity_random_input_p_spoof_cpu"] = [round(float(v), 4) for v in torch.sigmoid(logits(m.cpu(), x)).cpu()]
os.makedirs(os.path.join(a.run, "eval"), exist_ok=True)
json.dump(R, open(os.path.join(a.run, "eval", "diagnostics.json"), "w"), indent=1)
print(json.dumps(R, indent=1))
