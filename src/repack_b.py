#!/usr/bin/env python
"""Measure real compressed sizes (CSR int16 and 1-bit bitmap, FP32 values) of the Checkpoint-2 unstructured models so that B rows use the same size definition as E-I. Local, no dataset.
    python src/repack_b.py --runs results/checkpoint2/runs --out results/checkpoint3/B_repacked_sizes.json"""
import argparse, json, os, sys, tempfile
import torch
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import c3
ap = argparse.ArgumentParser(); ap.add_argument("--runs", default="results/checkpoint2/runs"); ap.add_argument("--out", default="results/checkpoint3/B_repacked_sizes.json"); a = ap.parse_args()
out = {}
for p in (50, 75, 90):
    e = f"B_unstructured_{p}"; m = torch.load(os.path.join(a.runs, e, "model.pth"), map_location="cpu", weights_only=False)
    with tempfile.TemporaryDirectory() as t: out[e] = c3.pack_sparse(m, os.path.join(t, "pack")); out[e]["dense_bytes"] = os.path.getsize(os.path.join(a.runs, e, "model.pth"))
json.dump(out, open(a.out, "w"), indent=1); print(out)
