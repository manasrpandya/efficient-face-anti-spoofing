"""FAS metrics. Convention (documented in README): spoof = POSITIVE class (label 1), live = negative.
  APCER = spoof accepted as live     = FN / (FN + TP)
  BPCER = live rejected as spoof     = FP / (FP + TN)
  ACER  = (APCER + BPCER) / 2
Prediction rule: spoof iff P(spoof) >= threshold.
NOTE: the reference repo (kprokofi) computes APCER = FP/(TN+FP), BPCER = FN/(FN+TP), i.e. it treats its label-1
class as 'bona fide'; the definitions above are the ISO/IEC 30107-3 ones and are used consistently here."""
import numpy as np
from sklearn.metrics import roc_auc_score, roc_curve


def confusion(y, score, thr):
    pred = (score >= thr).astype(int)
    tp = int(((pred == 1) & (y == 1)).sum()); tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum()); fn = int(((pred == 0) & (y == 1)).sum())
    return tp, tn, fp, fn


def metrics_at(y, score, thr):
    tp, tn, fp, fn = confusion(y, score, thr)
    apcer = fn / max(fn + tp, 1); bpcer = fp / max(fp + tn, 1)
    prec = tp / max(tp + fp, 1); rec = tp / max(tp + fn, 1)
    return dict(threshold=float(thr), accuracy=(tp + tn) / len(y), precision_spoof=prec, recall_spoof=rec,
                f1_spoof=2 * prec * rec / max(prec + rec, 1e-12), apcer=apcer, bpcer=bpcer, acer=(apcer + bpcer) / 2,
                tp=tp, tn=tn, fp=fp, fn=fn)


def best_threshold(y, score):
    """Threshold minimising ACER on the given (validation) data. Returns (thr, acer, eer)."""
    fpr, tpr, thr = roc_curve(y, score)            # fpr = BPCER, 1 - tpr = APCER
    acer = (fpr + (1 - tpr)) / 2
    k = int(np.argmin(acer))
    t = float(thr[k]) if np.isfinite(thr[k]) else 1.0
    eer_k = int(np.argmin(np.abs(fpr - (1 - tpr))))
    return t, float(acer[k]), float((fpr[eer_k] + (1 - tpr[eer_k])) / 2)


def summarize(y, score, thr):
    out = metrics_at(y, score, thr)
    out["auc"] = float(roc_auc_score(y, score))
    _, _, eer = best_threshold(y, score)
    out["eer_oracle"] = eer          # EER on this very set (reporting only, never used for selection)
    return out
