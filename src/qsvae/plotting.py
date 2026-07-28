"""Shared publication plotting style and colour palette."""

from __future__ import annotations

from io import BytesIO

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

# --------------------------------------------------------------------- palette
OKABE_ITO = {
    "black": "#000000",
    "orange": "#E69F00",
    "skyblue": "#56B4E9",
    "green": "#009E73",
    "yellow": "#F0E442",
    "blue": "#0072B2",
    "vermillion": "#D55E00",
    "purple": "#CC79A7",
    "grey": "#999999",
}

_TEX_OK: bool | None = None


# ----------------------------------------------------------------------- style
def _latex_available() -> bool:
    """Probe (once) whether a usable LaTeX toolchain is installed."""
    global _TEX_OK
    if _TEX_OK is not None:
        return _TEX_OK
    try:
        with plt.rc_context({"text.usetex": True, "font.family": "serif"}):
            fig = plt.figure()
            fig.text(0.5, 0.5, r"$\chi^2$ test")
            buf = BytesIO()
            fig.savefig(buf, format="png")
            plt.close(fig)
        _TEX_OK = True
    except Exception:
        _TEX_OK = False
    return _TEX_OK


def set_pub_style(use_tex: bool | None = None) -> bool:
    """Apply the publication style. Returns whether usetex is active."""
    if use_tex is None:
        use_tex = _latex_available()
    plt.style.use("seaborn-v0_8")
    plt.rcParams.update(
        {
            "text.usetex": bool(use_tex),
            "font.family": "serif",
            "font.serif": ["Computer Modern Roman"] if use_tex else ["DejaVu Serif"],
            "mathtext.fontset": "cm",
            "font.size": 20,
            "axes.titlesize": 20,
            "axes.labelsize": 20,
            "xtick.labelsize": 20,
            "ytick.labelsize": 20,
            "legend.fontsize": 20,
            "figure.titlesize": 20,
            "axes.linewidth": 0.9,
            "lines.linewidth": 2.0,
            "savefig.dpi": 300,
            "savefig.bbox": "tight",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )
    return bool(use_tex)
