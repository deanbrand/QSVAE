#!/usr/bin/env python
"""Generate the manuscript Supplementary Material LaTeX tables from the run CSVs.

Reads versioned corrected comparisons at l={4,8} and the existing l={16,32} comparisons (per-signal AUROC,
low-FPR metric 1/eps_b@0.8) and emits tables/supplement_tables.tex, which the manuscript's supplement inputs.
Stdlib only:  python make_supplement_tables.py  (writes tables/supplement_tables.tex)

Reproducibility: the numbers are read straight from the authoritative comparison CSVs, so the supplement
cannot drift from the source results. Re-run after any re-aggregation.
"""
import csv
import os

DIMS = [4, 8, 16, 32]
_HERE = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(_HERE, "runs")
OUT = os.path.join(_HERE, "tables", "supplement_tables.tex")

# Ordered (raw method name, scale tag, LaTeX label, family-group) — the inclusion list for the tables.
ORDER = [
    ("Max|z| (one-liner)",        "fit-free", r"$\max|z|$",            "model-free"),
    ("Latent L2 (one-liner)",     "fit-free", r"$L_2$ energy",         "model-free"),
    ("kNN",                       "~25k",     r"$k$NN",                "classical"),
    ("Mahalanobis-to-bkg",        "~25k",     "Mahalanobis",           "classical"),
    ("IsolationForest",           "~25k",     "Isolation Forest",      "classical"),
    ("AutoEncoder (deep)",        "~25k",     "AutoEncoder",           "classical"),
    ("DeepSVDD (deep)",           "~25k",     "Deep SVDD",             "classical"),
    ("FSVAE (spiking)",           "~13k",     "FSVAE",                 "spiking"),
    ("QSVAE (spiking, QLIF)",     "~13k",     "QSVAE",                 "spiking"),
    ("FSVAE (spiking)",           "600",      "FSVAE (600)",           "spiking"),
    ("QSVAE (spiking, QLIF)",     "600",      "QSVAE (600)",           "spiking"),
    ("Q-kernel (entangled)",      "600",      "Q-kernel (Ent.)",       "quantum"),
    ("Q-kernel (no entangle)",    "600",      "Q-kernel (no ent.)",    "quantum"),
    ("QK-medians",                "600",      "QK-medians",            "quantum"),
    ("QK-means",                  "600",      "QK-means",              "quantum"),
    ("Classical RBF-OCSVM (ref)", "600",      "RBF-OCSVM (ref.)",      "quantum"),
    ("Hybrid QAE (non-ent)",      "400",      "Hybrid QAE (non-ent.)", "quantum-AE"),
    ("Hybrid QAE (entangled)",    "400",      "Hybrid QAE (Ent.)",     "quantum-AE"),
    ("PQAE (persistent)",         "400",      "PQAE",                  "quantum-AE"),
    ("BQAE (bottleneck)",         "400",      "BQAE",                  "quantum-AE"),
]
SIGNALS = ["NarrowG", "BroadG", "AtoHZ"]


def load(dim):
    """(signal, method, scale) -> dict(auroc, std, ibe80)."""
    directory = f"hep_comparison_v2_l{dim}" if dim in (4, 8) else f"hep_comparison_l{dim}"
    path = os.path.join(RUNS, directory, "comparison.csv")
    out = {}
    if not os.path.exists(path):
        if dim in (4, 8):
            raise FileNotFoundError(f"corrected comparison is missing for l={dim}: {path}")
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            std = r.get("auroc_std", "")
            out[(r["signal"], r["method"], r["scale"])] = {
                "auroc": float(r["auroc"]),
                "std": float(std) if std not in (None, "") else None,
                "ibe80": float(r["ibe80"]) if r.get("ibe80") not in (None, "") else None,
            }
    return out


def cell_compact(rec):
    """'0.877(5)' = 0.877 +/- 0.005; std shown in units of the last digit. '--' if absent."""
    if rec is None:
        return "--"
    s = f"{rec['auroc']:.3f}"
    if rec["std"] is not None and rec["std"] > 0:
        s += f"({round(rec['std'] * 1000)})"
    return s


def cell_pm(rec):
    if rec is None:
        return "--"
    if rec["std"] is not None and rec["std"] > 0:
        return f"{rec['auroc']:.3f}$\\pm${rec['std']:.3f}"
    return f"{rec['auroc']:.3f}"


def midrules(rows):
    """Yield (latex_label, group, key) with a marker for family changes."""
    prev = None
    for raw, scale, label, group in rows:
        yield (raw, scale, label, group, group != prev)
        prev = group


def table_overall(data):
    """Table S3: Overall AUROC compact(std) across all four latent dimensions."""
    lines = [
        r"\begin{table*}[!htb]",
        r"  \centering",
        r"  \caption{\textbf{Overall \auroc across latent dimension.} Compact uncertainty notation: "
        r"$0.877(5)$ denotes $0.877\pm0.005$, the across-seed standard deviation in units of the last "
        r"digit (five seeds for the spiking models; one or five for the quantum methods, depending on "
        r"dimension; and three for the quantum autoencoders); no parenthesis means a single fit. The matched-scale "
        r"rows FSVAE\,(600) and QSVAE\,(600) repeat the spiking models at the quantum kernel's "
        r"$\sim\!600$-event budget. ``--'' marks a configuration that is statevector-infeasible at that "
        r"dimension. Source: corrected \texttt{runs/hep\_comparison\_v2\_l\{4,8\}} and unchanged "
        r"\texttt{runs/hep\_comparison\_l\{16,32\}}.}",
        r"  \label{tab:supp-overall}",
        r"  \begin{tabular}{l l " + "c " * len(DIMS) + "}",
        r"    \toprule",
        r"    Family & Method & " + " & ".join(fr"$\ell={d}$" for d in DIMS) + r" \\",
        r"    \midrule",
    ]
    for raw, scale, label, group, newgrp in midrules(ORDER):
        if newgrp and not lines[-1].strip().endswith(r"\midrule"):
            lines.append(r"    \midrule")
        cells = [cell_compact(data[d].get(("Overall", raw, scale))) for d in DIMS]
        fam = group if newgrp else ""
        lines.append(f"    {fam} & {label} & " + " & ".join(cells) + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def table_persignal(data, dim=16):
    """Table S4: per-signal AUROC (+/- std) and the low-FPR metric 1/eps_b@0.8, at a fixed dimension."""
    d = data[dim]
    lines = [
        r"\begin{table*}[!htb]",
        r"  \centering",
        rf"  \caption{{\textbf{{Per-signal performance at $\ell={dim}$.}} \auroc ($\pm$ across-seed std "
        r"where multi-seed) for each signal, and the search-oriented inverse background efficiency "
        r"$1/\varepsilon_b$ at signal efficiency $\varepsilon_s=0.8$ (Overall). Narrow and broad denote the "
        r"narrow and broad Randall--Sundrum gravitons; $A\!\to\!HZ$ the scalar. Source: "
        rf"\texttt{{runs/hep\_comparison\_l{dim}}}.}}",
        rf"  \label{{tab:supp-persignal-l{dim}}}",
        r"  \begin{tabular}{l l c c c c}",
        r"    \toprule",
        r"    Family & Method & Narrow & Broad & $A\!\to\!HZ$ & $1/\varepsilon_b@0.8$ \\",
        r"    \midrule",
    ]
    for raw, scale, label, group, newgrp in midrules(ORDER):
        if newgrp and not lines[-1].strip().endswith(r"\midrule"):
            lines.append(r"    \midrule")
        sig_cells = [cell_pm(d.get((s, raw, scale))) for s in SIGNALS]
        ov = d.get(("Overall", raw, scale))
        ibe = "--" if (ov is None or ov["ibe80"] is None) else f"{ov['ibe80']:.1f}"
        fam = group if newgrp else ""
        lines.append(f"    {fam} & {label} & " + " & ".join(sig_cells) + f" & {ibe} " + r"\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def _rob(tag):
    """(method) -> {0.0: auroc, 0.3: auroc} at dim=16 from runs/hep_robustness_whiten_<tag>."""
    path = os.path.join(RUNS, f"hep_robustness_whiten_{tag}", "robustness_all.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if int(r["dim"]) == 16 and r["sigma"] in ("0.0", "0.3"):
                out.setdefault(r["method"], {})[float(r["sigma"])] = float(r["auroc"])
    return out


def _mech():
    path = os.path.join(RUNS, "hep_mechanism", "mechanism.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[r["method"]] = r
    return out


def _scorestats():
    path = os.path.join(RUNS, "hep_score_stats", "score_stats.csv")
    out = {}
    if not os.path.exists(path):
        return out
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            out[(r["method"], r["split"])] = r
    return out


def table_search(ss):
    """Table S5: uncertainty (bootstrap CI or across-seed std) + low-FPR search metrics, Overall, l=16."""
    rows = [("FSVAE", "spk"), ("QSVAE", "spk"), ("Clamped", "spk"), ("ClampedM", "spk"),
            ("IsolationForest", "sf"), ("Mahalanobis", "sf"), ("L2 energy", "sf"),
            ("Max|z| (one-liner)", "sf")]
    labels = {"FSVAE": "FSVAE", "QSVAE": "QSVAE", "Clamped": "Clamped", "ClampedM": "Clamped (matched)",
              "IsolationForest": "Isolation Forest", "Mahalanobis": "Mahalanobis",
              "L2 energy": r"$L_2$ energy", "Max|z| (one-liner)": r"$\max|z|$"}
    lines = [
        r"\begin{table*}[!htb]", r"  \centering",
        r"  \caption{\textbf{Uncertainty and low-false-positive search metrics ($\ell=16$, Overall).} "
        r"\auroc with, for the single-fit detectors, a bootstrap $95\%$ confidence interval over the test set "
        r"($1000$ resamples); for the spiking detectors, the across-seed standard deviation (five seeds). "
        r"$1/\varepsilon_b$ is the inverse background efficiency at signal efficiency $\varepsilon_s$; "
        r"$\mathrm{SIC}=\varepsilon_s/\sqrt{\varepsilon_b}$ is the significance improvement at background "
        r"efficiency $\varepsilon_b$. Computed from the saved per-event test scores. Source: "
        r"\texttt{runs/hep\_score\_stats}.}",
        r"  \label{tab:supp-search}",
        r"  \begin{tabular}{l l c c c c}",
        r"    \toprule",
        r"    Method & \auroc & $1/\varepsilon_b@0.6$ & $1/\varepsilon_b@0.8$ & $\mathrm{SIC}@10^{-2}$ & "
        r"$\mathrm{SIC}@10^{-3}$ \\",
        r"    \midrule",
    ]
    for m, kind in rows:
        r = ss.get((m, "Overall"))
        if r is None:
            continue
        au = float(r["auroc"])
        if kind == "spk" and r["seed_std"]:
            aus = f"${au:.3f}\\pm{float(r['seed_std']):.3f}$"
        elif r["ci_lo"]:
            aus = f"${au:.3f}\\,[{float(r['ci_lo']):.3f},{float(r['ci_hi']):.3f}]$"
        else:
            aus = f"${au:.3f}$"
        lines.append(f"    {labels.get(m, m)} & {aus} & {float(r['ibe_0.6']):.1f} & {float(r['ibe_0.8']):.1f} "
                     f"& {float(r['sic_1e-2']):.1f} & {float(r['sic_1e-3']):.1f} " + r"\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def _probe_sens():
    """(variant) -> dict(S, tau) at probe sigma=0.05, meaned over seeds, from the stress probes."""
    path = os.path.join(RUNS, "hep_stress_probes", "sensitivity.csv")
    acc = {}
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r["sigma_probe"] == "0.05":
                acc.setdefault(r["variant"], []).append((float(r["S_norm"]), float(r["kendall_tau"])))
    return {v: {"S": sum(x[0] for x in xs) / len(xs), "tau": sum(x[1] for x in xs) / len(xs)}
            for v, xs in acc.items()}


def _probe_persig():
    """(variant, signal) -> mean over seeds of auroc(0.3)/auroc(0.0), from the stress probes."""
    path = os.path.join(RUNS, "hep_stress_probes", "persignal.csv")
    acc = {}
    if not os.path.exists(path):
        return {}
    with open(path, newline="", encoding="utf-8") as f:
        for r in csv.DictReader(f):
            acc[(r["variant"], r["seed"], r["split"], float(r["sigma"]))] = float(r["auroc"])
    out = {}
    for (v, sd, sp, sg) in list(acc):
        if sg == 0.0 and (v, sd, sp, 0.3) in acc:
            out.setdefault((v, sp), []).append(acc[(v, sd, sp, 0.3)] / acc[(v, sd, sp, 0.0)])
    return {k: sum(xs) / len(xs) for k, xs in out.items()}


CONTROL_ROWS = [
    ("e5", "QSVAE", "qsvae", r"\textbf{\qsvae} ($\sin^2$)"),
    ("e5", "FSVAE", "fsvae", "FSVAE (LIF)"),
    ("e7", "Clamped", "clamped", "Clamped, bn 1.0"),
    ("e7", "clampbn80", "clampbn80", "Clamped, bn 0.80"),
    ("e7", "clampbn60", "clampbn60", "Clamped, bn 0.60"),
    ("e7", "Clamped (matched)", "clampedm", "Clamped, bn 0.45 (matched)"),
    ("e7", "clampbn30", "clampbn30", "Clamped, bn 0.30"),
    ("e5", "SmoothSat", "smoothsat", "Logistic, $g=4$"),
    ("e8", "smoothsat2", "smoothsat2", "Logistic, $g=2$ (slope-matched)"),
    ("e8", "smoothsatm", "smoothsatm", "Logistic, $g=4$ (firing-matched)"),
    ("e6", "fsvaeR1", "fsvaeR1", r"FSVAE, wd $10^{-2}$"),
    ("e6", "fsvaeR2", "fsvaeR2", r"FSVAE, wd $3{\times}10^{-2}$"),
    ("e6", "fsvaeR3", "fsvaeR3", r"FSVAE, wd $10^{-1}$"),
]


def table_controls(mech):
    """Table S6: the classical-spiking ablation controls -- clean AUROC, fair-noise retention, firing,
    normalised input-to-score sensitivity, and rank stability (l=16)."""
    robs = {t: _rob(t) for t in ("e5", "e6", "e7", "e8")}
    sens = _probe_sens()
    firing_key = {"qsvae": "QSVAE", "fsvae": "FSVAE", "clamped": "Clamped", "clampedm": "ClampedM",
                  "smoothsat": "SmoothSat"}
    lines = [
        r"\begin{table*}[!htb]", r"  \centering",
        r"  \caption{\textbf{Classical-spiking ablation controls ($\ell=16$).} Clean \auroc from the "
        r"robustness pipeline (its own evaluation split; values differ from \cref{tab:landscape} by at most "
        r"$0.010$, see \cref{sec:meth-noise}) and the fraction retained at $\sigma=0.3$ under "
        r"geometry-respecting noise; the trained mean firing rate (three-seed probe, where measured); the "
        r"normalised input-to-score sensitivity at probe scale $0.05$ (lower means scores more decoupled "
        r"from input); and the Kendall rank correlation $\tau$ between clean and perturbed score orderings "
        r"(higher means a more stable ranking). Every classical-spiking control retains $0.74$--$0.85$; the "
        r"\qsvae alone retains $0.95$, at a ${\sim}3.5\times$ lower sensitivity and a far more stable "
        r"ranking. Source: \texttt{runs/hep\_robustness\_whiten\_e\{5,6,7,8\}}, "
        r"\texttt{runs/hep\_stress\_probes}, \texttt{runs/hep\_mechanism}.}",
        r"  \label{tab:supp-controls}",
        r"  \begin{tabular}{l c c c c c}",
        r"    \toprule",
        r"    Variant & Clean \auroc & Retention$@0.3$ & Firing & Sensitivity & Kendall $\tau$ \\",
        r"    \midrule",
    ]
    for tag, rm, pv, label in CONTROL_ROWS:
        rec = robs[tag].get(rm)
        if rec is None or 0.0 not in rec or 0.3 not in rec:
            continue
        clean, retn = rec[0.0], rec[0.3] / rec[0.0]
        mk = firing_key.get(pv)
        fr = f"{float(mech[mk]['firing_mean']):.2f}" if (mk and mk in mech) else "--"
        s = sens.get(pv)
        se = f"{s['S']:.2f}" if s else "--"
        ta = f"{s['tau']:.2f}" if s else "--"
        lines.append(f"    {label} & {clean:.3f} & {retn:.3f} & {fr} & {se} & {ta} " + r"\\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def table_persignal_retention():
    """Table S7: per-signal retention at sigma=0.3 for the QSVAE and key controls."""
    ps = _probe_persig()
    if not ps:
        return ""
    rows = [("qsvae", r"\textbf{\qsvae}"), ("fsvae", "FSVAE"), ("clamped", "Clamped"),
            ("clampedm", "Clamped (matched)"), ("smoothsat", "Logistic, $g=4$"),
            ("smoothsat2", "Logistic, $g=2$"), ("smoothsatm", "Logistic (firing-matched)"),
            ("IsolationForest", "Isolation Forest")]
    lines = [
        r"\begin{table*}[!htb]", r"  \centering",
        r"  \caption{\textbf{Per-signal retention at $\sigma=0.3$ ($\ell=16$).} The fraction of clean "
        r"\auroc retained under geometry-respecting noise, computed separately against each signal "
        r"(three-seed mean for the spiking variants). The \qsvae's breakout is not an artefact of pooling: "
        r"it holds on each signal, with the caveat that the broad-graviton column sits on a near-chance "
        r"clean \auroc for the \qsvae and so carries little weight. Source: "
        r"\texttt{runs/hep\_stress\_probes/persignal.csv}.}",
        r"  \label{tab:supp-retention-persignal}",
        r"  \begin{tabular}{l c c c c}",
        r"    \toprule",
        r"    Variant & Overall & Narrow & Broad & $A\!\to\!HZ$ \\",
        r"    \midrule",
    ]
    for pv, label in rows:
        cells = [ps.get((pv, sp)) for sp in ("Overall", "NarrowG", "BroadG", "AtoHZ")]
        if cells[0] is None:
            continue
        lines.append(f"    {label} & " + " & ".join(f"{c:.3f}" if c is not None else "--" for c in cells)
                     + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def table_sigma_sweep():
    """Table S8: Overall AUROC vs sigma for the QSVAE and every classical-spiking control."""
    paths = {t: os.path.join(RUNS, f"hep_robustness_whiten_{t}", "robustness_all.csv")
             for t in ("e5", "e6", "e7", "e8", "e9")}
    data = {}
    sigmas = set()
    for t, p in paths.items():
        if not os.path.exists(p):
            continue
        with open(p, newline="", encoding="utf-8") as f:
            for r in csv.DictReader(f):
                if int(r["dim"]) == 16:
                    data[(t, r["method"], float(r["sigma"]))] = float(r["auroc"])
                    sigmas.add(float(r["sigma"]))
    sig = sorted(sigmas)
    lines = [
        r"\begin{table*}[!htb]", r"  \centering",
        r"  \caption{\textbf{Overall \auroc across the full noise sweep ($\ell=16$, geometry-respecting).} "
        r"Both periodic ($\sin^2$) variants, the \qsvae and the leak-outside-rotation periodic control, "
        r"separate from every classical-spiking control from $\sigma\approx0.1$ and the separation grows "
        r"monotonically, so the $\sigma=0.3$ point of \cref{fig:e4-capstone} is the endpoint of that trend "
        r"rather than a single-point artefact. The periodic control (\cref{sec:res-ablation}) is drawn from "
        r"\texttt{runs/hep\_robustness\_whiten\_e9}. Source: \texttt{runs/hep\_robustness\_whiten\_e\{5,6,7,8\}}.}",
        r"  \label{tab:supp-sigma-sweep}",
        r"  \begin{tabular}{l " + "c " * len(sig) + "}",
        r"    \toprule",
        r"    Variant & " + " & ".join(f"$\\sigma={s:g}$" for s in sig) + r" \\",
        r"    \midrule",
    ]
    rows = list(CONTROL_ROWS)
    # The periodic (leak-outside-rotation) control ran separately as e9 and appears
    # only in this sweep, directly after the QSVAE row.
    rows.insert(1, ("e9", "Periodic", "periodic", r"Periodic ($\sin^2$, ext.\ leak)"))
    for tag, rm, _pv, label in rows:
        cells = [data.get((tag, rm, s)) for s in sig]
        if cells[0] is None:
            continue
        lines.append(f"    {label} & " + " & ".join(f"{c:.3f}" if c is not None else "--" for c in cells)
                     + r" \\")
    lines += [r"    \bottomrule", r"  \end{tabular}", r"\end{table*}", ""]
    return "\n".join(lines)


def main():
    data = {d: load(d) for d in DIMS}
    n = {d: len(data[d]) for d in DIMS}
    print("rows per dim:", n)
    body = (
        "% AUTO-GENERATED by make_supplement_tables.py from corrected runs/hep_comparison_v2_l{4,8}/comparison.csv\n"
        "% plus runs/hep_comparison_l{16,32}, runs/hep_score_stats,\n"
        "% runs/hep_robustness_whiten_e{5,6,7,8,9}, and runs/hep_mechanism.\n"
        "% Do not edit by hand; re-run the script after any re-aggregation.\n\n"
        + table_overall(data)
        + "\n"
        + table_persignal(data, 16)
        + "\n"
        + table_search(_scorestats())
        + "\n"
        + table_controls(_mech())
        + "\n"
        + table_persignal_retention()
        + "\n"
        + table_sigma_sweep()
    )
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8") as f:
        f.write(body)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
