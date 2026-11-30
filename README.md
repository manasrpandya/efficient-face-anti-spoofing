# Efficient Face Anti-Spoofing

MobileNetV3-Small experiments on CelebA-Spoof at 128 × 128. The study measures
how pruning, quantization, and coreset training affect anti-spoofing accuracy,
model size, and inference latency.

## Results

Each model's threshold minimizes ACER on a subject-disjoint validation set.
Test metrics use that threshold on a separate set of 16,921 images.

| Configuration | Training data | Test ACER | Deployed size |
|---|---:|---:|---:|
| FP32 baseline | 100% | 0.51% | 5.95 MiB |
| FP16 baseline | 100% | 0.52% | 3.02 MiB |
| 50% unstructured pruning + FP16 | 100% | 0.62% | 1.75 MiB |
| 30% K-center coreset + 50% unstructured pruning + FP16 (seed 42) | 30% | 0.77% | 1.75 MiB |

Sparse sizes measure storage. Inference expands the weights and uses dense
kernels. INT8 post-training quantization and quantization-aware training both
degraded accuracy. The paired coreset experiments did not establish an
improvement from sensitivity weighting.

See [aggregate results](results/master_results.csv) and the
[paired comparison](results/checkpoint3/paired_H_vs_I_summary.csv).
See the [experiment limitations](docs/checkpoint3_limitations.md) for details
on the dataset, tuning, and compute budget.

## Run the experiments

The dataset preparation command downloads shards from the
`nguyenkhoa/antispoofing-1` mirror. Training generates the subject-disjoint
split manifest and baseline weights locally. The experiments used a CUDA GPU.

```bash
python -m pip install -r requirements.txt
python src/data.py prepare --split train --res 128 --out cache --raw raw
python src/train.py --set cache_dir=cache out_dir=runs/baseline

export A_CKPT=runs/baseline/best_fp32.pth
manifest=runs/baseline/split_manifest_trainpartition.csv.gz
python src/c2.py run --cache cache --manifest "$manifest" --out runs/c2 \
  --exps A,prune_u50,prune_u75,prune_u90,prune_s50,prune_s75,fp16,ptq,qat,sel,kcenter10,kcenter30,kcenter50,random10,random30
python src/c3.py run --cache cache --manifest "$manifest" --c2 runs/c2 \
  --out runs/c3 --exps E,Eint8,G,HI42,HIo43
```
