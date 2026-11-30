# Literature review & baseline selection

Everything marked **(verified)** was read directly from the cloned repository
(`Inria-CENATAV-Tec/Assessing-Efficient-FAS-CVPR2024`, HEAD `38233cd`) during this project. Anything else is marked
**(unverified)**. I did not have the paper PDF; nothing below depends on numbers from the paper text.

## 1. What the linked repository actually is  (verified)

| Layer | Source |
|---|---|
| Linked repo | Luevano et al., *Assessing the Performance of Efficient Face Anti-Spoofing Detection Against Physical and Digital Presentation Attacks*, CVPRW 2024 (5th FAS Workshop & Challenge) |
| …is a fork of | `lluevano/Custom-Lightweight-Face-Anti-Spoofing` |
| …which is a fork of | `kprokofi/light-weight-face-anti-spoofing` (Prokofiev, Intel; MIT) — the **original source of the CelebA-Spoof results table** |

**Key point for our comparison:** the README results table (including the row we were asked to compare against)
is inherited unchanged from the upstream Prokofiev README. The CVPR 2024 *paper itself* evaluates on
**UniAttackData** (FAS Challenge 2024, physical + digital attacks), **not** on CelebA-Spoof.

## 2. The "MN3_small / CelebA-Spoof" row we were asked to compare against  (verified from README + `configs/config_small.py`)

| Metric | Reported |
|---|---|
| AUC | 0.994 |
| EER | 3.84 % |
| APCER | 1.47 % |
| BPCER | 8.63 % |
| ACER | 5.05 % |
| Params / GFLOPs | 1.0 M / 0.04 |

Training/eval setup visible in `configs/config_small.py` and code:

* **Architecture:** custom MobileNetV3 implementation (`models/mobilenetv3.py`), *not* torchvision's:
  PReLU activations in non-h-swish blocks (factory default `activation="prelu"`; `config_small.py` sets no `activation` key, so
  the exact value used for the published row is unverified), h-swish elsewhere, SE blocks per the standard MobileNetV3-Small
  table, optional channel dropout (`prob_dropout=0.1`), `conv_last` to a 1024-d embedding, head =
  `Dropout → BatchNorm1d → h-swish → Linear(1024, 2)`.
* **Multi-task learning** (`multi_task_learning=True`, CelebA-Spoof only): extra heads for illumination (5 classes),
  spoof type (11) and 40 real-face attributes, alongside the binary head.
* **Loss:** AM-Softmax (`m=0.5, s=1, margin_type='cross_entropy'`) with 2 logits.
* **Optimiser:** SGD, lr 0.005, momentum 0.9, wd 5e-4, MultiStep ×0.2 at epochs 20 and 50, **71 epochs**, batch 256.
* **Input:** **128×128**, face cropped from the *original* image using the dataset's bbox (`datasets/celeba_spoof.py`);
  mean/std `[0.5931,0.4690,0.4229]/[0.2471,0.2214,0.2157]`.
* **Initialisation:** ImageNet-pretrained MobileNetV3-Small file (`pretrained/mobilenetv3-small-55df8e1f.pth`, `pretrained=True`).
* **Test set:** CelebA-Spoof **official intra-test** list (`metas/intra_test/items_test.json`) — the full official test split.
* **Discrepancy to flag:** `config_small.py` contains `model_size = 'large'`, which `utils.py` maps to `mobilenetv3_large`.
  Whether the published "MN3_small" row was produced with a different config is unverifiable from the repo.
* **Metric code** (`eval_protocol.py`): decision = `argmax` (i.e. threshold ≈ 0.5), `APCER = FP/(TN+FP)`, `BPCER = FN/(FN+TP)`,
  `ACER = mean`. With label 1 as the positive class these formulas equal the ISO 30107-3 definitions only if label 1 means
  *bona fide*; we could not verify the label polarity used in their JSON (`labels[43]`). **We use spoof = positive** and the
  standard definitions (APCER = spoofs accepted as live; BPCER = live rejected as spoof), so the *names* are comparable but a
  polarity mismatch in the original cannot be excluded.
* **Threshold:** fixed at argmax; no validation-calibrated threshold.

### The CVPR 2024 paper's own configuration  (verified, `configs/config_cvpr2024_p1.py`)

MobileNetV3-**Large**, `width_mult=1.25`, ReLU, trained **from scratch** (`pretrained=False`), 224×224, SGD lr 0.1,
batch 1024, **500 epochs**, 3-GPU DataParallel, RetinaFace-R50 detection + alignment (`norm_crop`), AM-Softmax, dataset
UniAttackData. This is a different model, scale, dataset and training regime from the row quoted above.

## 3. What we can and cannot reproduce

| Aspect | Literature (MN3_small row) | Ours |
|---|---|---|
| Backbone | custom MobileNetV3-Small (PReLU/h-swish, BN-head) | **torchvision** MobileNetV3-Small, stock classifier (Linear 576→1024 → Hardswish → Dropout → Linear 1024→**1**) |
| Params | ~1.0 M (their count) | 1.52 M (our count; includes the 1024-d hidden FC) — *counted differently; not comparable one-to-one* |
| Init | ImageNet | ImageNet (torchvision `IMAGENET1K_V1`) |
| Loss | AM-Softmax, 2 logits, multi-task | `BCEWithLogitsLoss` (+`pos_weight`), 1 logit, single task |
| Optimiser | SGD 0.005, 71 ep | AdamW 2e-3 + warm-up + cosine, 20 ep |
| Input | 128×128 bbox-crop from the original image | 128×128 resize of the dataset-supplied 224×224 `cropped_image` |
| Train data | CelebA-Spoof official train (~hundreds of thousands) | HF subset (171 k rows, 170,276 after cleaning) minus 20 % of subjects held out |
| Test data | CelebA-Spoof official intra-test | (a) subject-disjoint hold-out of the HF train partition; (b) HF `eval` split — **which is not the official test split** (see `experiment_notes.md`) |
| Threshold | argmax | chosen on validation only |

Consequently **our numbers are not a reproduction of the published row** and must not be presented as one. The comparison
is informational only; differences in subset, split, resolution pipeline, head/loss, multi-task supervision and threshold policy
all confound any metric gap. Metric *directions* (APCER < BPCER pattern, AUC magnitude) can be discussed qualitatively.

## 4. Why torchvision MobileNetV3-Small

* The original code base targets Python 3.6 / OpenVINO 2020 and `attr_dict` — obsolete dependencies; the task says not to
  spend effort there.
* torchvision's `mobilenet_v3_small` has the same backbone topology and the same 1024-d pre-classifier width as the reference
  model, ships generic ImageNet weights, and is directly supported by PyTorch pruning (`torch.nn.utils.prune`, torch-pruning)
  and quantization (`torch.ao.quantization`) toolchains needed in later project phases.
* Only the last linear layer is replaced; the ImageNet weights are generic pre-training, **not** a face-anti-spoofing
  checkpoint. No pre-trained FAS checkpoint was downloaded or used anywhere in this project.
