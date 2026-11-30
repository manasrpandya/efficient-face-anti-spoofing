#!/usr/bin/env python
"""Inference-only latency benchmark of the saved FP32 checkpoint (any device; no data, no training, no autocast).

Method: model.eval(), torch.inference_mode(), fixed random input (seed 0; the network's cost does not depend on pixel
values), FP32, warm-up iterations, then `reps` timed forward passes; on CUDA torch.cuda.synchronize() before and after each
timed call. Reported per batch size: TOTAL batch latency (mean/median/p5/p95/std, ms), PER-IMAGE latency (= total / batch,
ms) and throughput (images/s). Forward pass only: no image decoding, resizing, normalisation or host<->device copies.
Peak memory: CUDA -> torch.cuda.max_memory_allocated() (PyTorch allocator only; excludes the CUDA context);
CPU -> process peak RSS (high-water mark of the whole Python process, includes the PyTorch runtime; coarse).

    # local CPU (this is what the packaged results/baseline/eval/latency_local_cpu.json was made with)
    python src/benchmark_latency.py --ckpt checkpoints/best_fp32.pth --device cpu --threads 2 4 --batch-sizes 1 32 --out results/baseline/eval/latency_local_cpu.json
    # Tesla T4 (e.g. a free Colab T4 session) - NOT yet run, see README:
    python src/benchmark_latency.py --ckpt checkpoints/best_fp32.pth --device cuda --batch-sizes 1 32 256 --out latency_t4.json
"""
import argparse
import json
import os
import platform
import resource
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from model import build_model


def cpu_model_name():
    try:
        for l in open("/proc/cpuinfo"):
            if l.startswith("model name"): return l.split(":", 1)[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def bench(model, bs, res, device, reps, warm):
    torch.manual_seed(0)
    x = torch.randn(bs, 3, res, res, device=device)
    cuda = device.type == "cuda"
    if cuda: torch.cuda.reset_peak_memory_stats()
    with torch.inference_mode():
        for _ in range(warm): model(x)
        ts = []
        for _ in range(reps):
            if cuda: torch.cuda.synchronize()
            t = time.perf_counter(); model(x)
            if cuda: torch.cuda.synchronize()
            ts.append((time.perf_counter() - t) * 1000)
    ts = np.array(ts)
    r = dict(batch_size=bs, reps=reps, warmup=warm, total_ms=dict(mean=float(ts.mean()), median=float(np.median(ts)), p5=float(np.percentile(ts, 5)),
             p95=float(np.percentile(ts, 95)), std=float(ts.std()), min=float(ts.min())),
             per_image_ms_mean=float(ts.mean() / bs), per_image_ms_median=float(np.median(ts) / bs),
             throughput_img_per_s_mean=float(bs / (ts.mean() / 1000)))
    if cuda: r["peak_cuda_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    else: r["process_peak_rss_mib_so_far"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", default="checkpoints/best_fp32.pth")
    ap.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    ap.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 32])
    ap.add_argument("--threads", type=int, nargs="+", default=[0], help="CPU only; 0 = torch default")
    ap.add_argument("--reps", type=int, default=0, help="0 = auto (300 for batch 1, 100 for larger)")
    ap.add_argument("--warmup", type=int, default=30)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    torch.backends.cuda.matmul.allow_tf32 = False; torch.backends.cudnn.allow_tf32 = False
    device = torch.device(a.device)
    ck = torch.load(a.ckpt, map_location="cpu", weights_only=False)
    res = int(ck["res"])
    model = build_model(pretrained=False, dropout=ck["config"]["model"]["dropout"])
    model.load_state_dict(ck["model_state_dict"], strict=True)
    model = model.float().to(device).eval()
    assert all(p.dtype == torch.float32 for p in model.parameters())
    env = dict(device=a.device, torch=torch.__version__, python=platform.python_version(), os=platform.platform(),
               cpu=cpu_model_name(), logical_cpus=os.cpu_count(), loadavg_1_5_15min=list(os.getloadavg()),
               input_shape_per_image=[3, res, res], precision="fp32 (TF32 disabled, no autocast)", checkpoint=os.path.basename(a.ckpt),
               checkpoint_size_bytes=os.path.getsize(a.ckpt))
    if a.device == "cuda": env.update(gpu=torch.cuda.get_device_name(0), cuda=torch.version.cuda, cudnn=torch.backends.cudnn.version())
    runs = []
    for th in (a.threads if a.device == "cpu" else [0]):
        if a.device == "cpu" and th: torch.set_num_threads(th)
        for bs in sorted(a.batch_sizes):
            reps = a.reps or (300 if bs == 1 else 100)
            r = bench(model, bs, res, device, reps, a.warmup)
            r["torch_threads"] = torch.get_num_threads() if a.device == "cpu" else None
            runs.append(r)
            print(f"{a.device} threads={r['torch_threads']} bs={bs}: median {r['total_ms']['median']:.2f} ms/batch "
                  f"({r['per_image_ms_median']:.3f} ms/img), mean {r['total_ms']['mean']:.2f}, p95 {r['total_ms']['p95']:.2f}", flush=True)
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    json.dump(dict(environment=env, methodology=__doc__.split("Method:")[1].split("    #")[0].strip(), runs=runs), open(a.out, "w"), indent=2)


if __name__ == "__main__":
    main()
