# Checkpoint 2 — limitations, omissions, status labels
* Single seed (42) and single run per configuration; no confidence intervals. Baseline A has 84 test errors, so ACER differences below ≈0.1 pp are within noise.
* Short fine-tuning budgets (3 epochs pruning, 2/5 epochs QAT) because only ~2 h of free compute/time were available; structured-pruning and QAT results are therefore lower bounds of what longer fine-tuning could reach.
* The dataset is a non-official community mirror; D_test is a subject-disjoint hold-out of the mirror's training partition, not the official CelebA-Spoof test protocol. Dataset-specific shortcuts are possible (Checkpoint-1 probes: grayscale input collapses A).
* INT8 runs on CPU (PyTorch x86 backend). No GPU INT8/TensorRT or ONNX Runtime path was built, and no INT4. CPU and GPU latencies are in separate columns and must not be compared as if only precision differed.
* Unstructured sparsity executes on dense kernels: no latency/dense-size gain is claimed. Sparse-kernel latency was not measured (no deployed sparse path).
* Coreset models: epoch-matched only (fewer optimizer steps for smaller coresets); no compute-matched comparison; random coresets use one seed.
* Colab: the first T4 VM was reclaimed mid-run (its console log was lost; results mirrored per experiment survived); a second T4 VM re-ran what was unfinished. Dataset cache rebuilt twice (~12 min each). Peak-memory values for CPU are process RSS high-water marks (coarse).
* Status labels: see the `status` column in `results/master_results.csv` (completed / failed).
* Not completed: structured 90 % pruning, random-coreset 50 %, 5-epoch QAT, INT4 (unsupported), compute-matched coresets.
* INT8 PTQ collapsed (AUC 0.72). The cause was not isolated (outlier activations are a hypothesis); more calibration data, percentile/entropy calibration or excluding sensitive layers were not tried.
