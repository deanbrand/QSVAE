"""Strong classical and deep anomaly-detection controls for HEP latents."""

from __future__ import annotations

import numpy as np
import pandas as pd


def write_ad_suite(Xtr_norm, Xte, yte, seed: int, out_dir, n_bootstrap: int = 200):
    """Fit a suite of STANDARD PyOD anomaly detectors on the (imputed) normal-train features and score
    the test set — the "did you try a strong/modern AD?" control for the 'simple statistics are hard to
    beat' thesis. Includes a DEEP one-class method (Deep SVDD) and a non-spiking AutoEncoder — paradigms
    distinct from our recon-VAE and the tree iForest. Writes ``ad_suite.csv`` (detector, auroc, CI,
    n_train); per-detector failures are recorded, not fatal. Inputs are the SAME one-class feature
    matrices the iForest is fit on (normal-train only fit; scores oriented larger = more anomalous)."""
    from pathlib import Path

    from sklearn.metrics import roc_auc_score
    from sklearn.preprocessing import StandardScaler

    Xtr = np.asarray(Xtr_norm, np.float64)
    Xte = np.asarray(Xte, np.float64)
    yte = (np.asarray(yte) != 0).astype(int)
    scaler = StandardScaler().fit(Xtr)  # LOF/kNN/deep methods need scaling; CDF/histogram ones are invariant
    Ztr = np.nan_to_num(scaler.transform(Xtr))
    Zte = np.nan_to_num(scaler.transform(Xte))
    rng = np.random.default_rng(seed)
    n = len(yte)

    def ci(s):
        a = float(roc_auc_score(yte, s))
        bs = []
        for _ in range(n_bootstrap):
            idx = rng.integers(0, n, n)
            if len(np.unique(yte[idx])) > 1:
                bs.append(roc_auc_score(yte[idx], s[idx]))
        return a, (float(np.percentile(bs, 2.5)) if bs else a), (float(np.percentile(bs, 97.5)) if bs else a)

    from pyod.models.auto_encoder import AutoEncoder
    from pyod.models.copod import COPOD
    from pyod.models.deep_svdd import DeepSVDD
    from pyod.models.ecod import ECOD
    from pyod.models.hbos import HBOS
    from pyod.models.knn import KNN
    from pyod.models.lof import LOF

    nf = Ztr.shape[1]
    k = int(max(5, min(50, len(Ztr) // 20)))
    detectors = {
        "ECOD": lambda: ECOD(),
        "COPOD": lambda: COPOD(),
        "HBOS": lambda: HBOS(),
        "LOF": lambda: LOF(n_neighbors=k),
        "kNN": lambda: KNN(n_neighbors=k),
        "DeepSVDD": lambda: DeepSVDD(n_features=nf, epochs=50, batch_size=64, verbose=0,
                                     preprocessing=False, random_state=seed),
        "AutoEncoder": lambda: AutoEncoder(epoch_num=40, batch_size=64, verbose=0,
                                           preprocessing=False, random_state=seed),
    }
    rows = []
    for name, make in detectors.items():
        try:
            m = make()
            m.fit(Ztr)
            s = np.asarray(m.decision_function(Zte), np.float64)
            a, lo, hi = ci(s)
            rows.append({"detector": name, "auroc": a, "auroc_lo": lo, "auroc_hi": hi,
                         "n_train": int(len(Ztr)), "error": ""})
        except Exception as e:  # a flaky detector must not sink the eval
            rows.append({"detector": name, "auroc": float("nan"), "auroc_lo": float("nan"),
                         "auroc_hi": float("nan"), "n_train": int(len(Ztr)), "error": str(e)[:100]})
    df = pd.DataFrame(rows)
    df.to_csv(Path(out_dir) / "ad_suite.csv", index=False)
    return df
