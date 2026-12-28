"""Draw the Ramachandran plots of results.tex from data.npz: 100x100 histograms of (phi, psi), 10^4 samples each.

The counts were read back from the plots saved by the SCALLOP evaluation (test set). They are exact, except in
bins with more than about 60 samples, where neighbouring counts share a colour (off by 1 or 2).
Keys: <peptide>_<residue>_test and <peptide>_<residue>_<run>_<base|ft>_<proposal|resampled|relaxed-1024>, where
"weight" in the name of a run means that it was trained with exponential weights.

    python figures/results/plot.py
"""
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------- settings to tweak ----------
PANEL, GAP, SPLIT = 0.585, 0.04, 0.07      # size of a panel, space between panels, extra space between groups (inches)
LEFT, RIGHT, TOP, BOTTOM, HEAD = 1.36, 0.43, 0.38, 0.27, 0.19
FONT = 10
PEPTIDES = {"ace": 1, "aaa": 1, "acea": 3, "a6": 4}      # number of residues with both phi and psi
RUNS = ["square-no-cycle", "square-cycle", "triangle-no-cycle", "triangle-cycle"]
STAGES = [("proposal", "Proposal"), ("resampled", "Resampled"), ("relaxed-1024", "MALA")]
INK, MUTED = "#191919", "#666666"
HERE = Path(__file__).parent
WIDTH = LEFT + 7 * PANEL + 6 * GAP + 2 * SPLIT + RIGHT
HEIGHT = TOP + 8 * PANEL + 6 * GAP + 2 * HEAD + BOTTOM


def draw(job):
    peptide, residue, vmax = job
    d = np.load(HERE / "data.npz")
    plt.rcParams.update({
        "text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[varqu]{zi4}",
        "font.family": "serif", "font.size": FONT, "text.color": INK, "axes.labelcolor": INK, "axes.edgecolor": MUTED,
        "xtick.color": MUTED, "ytick.color": MUTED, "xtick.labelsize": FONT - 3, "ytick.labelsize": FONT - 3,
        "axes.linewidth": 0.5, "xtick.major.width": 0.5, "ytick.major.width": 0.5, "xtick.major.size": 2,
        "ytick.major.size": 2, "xtick.major.pad": 2, "ytick.major.pad": 2})
    fig = plt.figure(figsize=(WIDTH, HEIGHT))
    left = lambda j: LEFT + j * (PANEL + GAP) + SPLIT * ((j > 0) + (j > 3))
    ticks = [-np.pi, 0, np.pi], [r"$-\pi$", "$0$", r"$\pi$"]
    top = HEIGHT - TOP
    for title, a, b in (("Base run, 100k steps", 1, 3), ("Fine-tuned", 4, 6)):
        x0, x1 = left(a), left(b) + PANEL
        fig.text((x0 + x1) / 2 / WIDTH, 1 - 0.11 / HEIGHT, title, ha="center", va="center", fontsize=FONT - 1)
        fig.add_artist(plt.Line2D([x0 / WIDTH, x1 / WIDTH], [1 - 0.21 / HEIGHT] * 2, color=INK, lw=0.6))
    for j, name in enumerate(["Test set"] + [n for _, n in STAGES] * 2):
        fig.text((left(j) + PANEL / 2) / WIDTH, 1 - 0.30 / HEIGHT, name, ha="center", va="center", fontsize=FONT - 2)
    y = top
    for weights in (False, True):
        fig.text(0.01, (y - HEAD / 2) / HEIGHT, r"\emph{With%s exponential weights}" % ("" if weights else "out"),
                 va="center", fontsize=FONT - 2)
        y -= HEAD
        for i, run in enumerate(RUNS):
            y -= PANEL
            folder = run.replace("-", "-weight-", 1) if weights else run
            dagger = r"$^\dagger$" if weights and run == "triangle-no-cycle" else ""
            fig.text(0.01, (y + PANEL / 2) / HEIGHT, r"\texttt{%s}%s" % (run, dagger), va="center", fontsize=FONT - 2)
            keys = [f"{peptide}_{residue}_test"] + [f"{peptide}_{residue}_{folder}_{c}_{s}" for c in ("base", "ft") for s, _ in STAGES]
            for j, key in enumerate(keys):
                if key not in d:      # triangle-no-cycle is not invertible, so it was not fine-tuned
                    continue
                h = d[key].astype(float)
                ax = fig.add_axes([left(j) / WIDTH, y / HEIGHT, PANEL / WIDTH, PANEL / HEIGHT])
                free_energy = -np.log(np.where(h > 0, h, np.nan) / h.max())      # in units of k_B T, zero at the fullest bin
                im = ax.imshow(free_energy.T, origin="lower", extent=[-np.pi, np.pi] * 2, cmap="viridis_r",
                               vmin=0, vmax=vmax, interpolation="none", aspect="auto")
                ax.axvline(0, color=MUTED, lw=0.4, ls=(0, (3, 3)))
                ax.text(0.95, 0.06, r"$%.2f\%%$" % (100 * h[50:].sum() / h.sum()), transform=ax.transAxes, ha="right",
                        fontsize=FONT - 4, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
                ax.set_xticks(*ticks)
                ax.set_yticks(*ticks)
                for label, side in zip(ax.get_xticklabels(), ("left", "center", "right")):
                    label.set_ha(side)
                for label, side in zip(ax.get_yticklabels(), ("bottom", "center", "top")):
                    label.set_va(side)
                last = weights and i == 3
                ax.tick_params(labelbottom=last, labelleft=j == 0)
                if last:
                    ax.set_xlabel(r"$\varphi$", labelpad=-1, fontsize=FONT - 1)
                if j == 0:
                    ax.set_ylabel(r"$\psi$", labelpad=-1, fontsize=FONT - 1)
            y -= GAP if i < 3 else 0
    x = left(6) + PANEL + 0.07
    bar = fig.colorbar(im, cax=fig.add_axes([x / WIDTH, BOTTOM / HEIGHT, 0.08 / WIDTH, 1.6 / HEIGHT]), ticks=range(5))
    bar.set_label(r"Free energy ($k_BT$)", fontsize=FONT - 2, labelpad=2)
    bar.outline.set_linewidth(0.5)
    out = HERE / f"{peptide}-{residue + 2}.pdf"      # residues are numbered from 1, and the first has no phi
    full = out.with_suffix(".full.pdf")
    fig.savefig(full)
    plt.close(fig)
    # matplotlib embeds whole fonts: Ghostscript keeps only the characters used, and leaves the images untouched
    subprocess.run(["gs", "-q", "-dNOPAUSE", "-dBATCH", "-sDEVICE=pdfwrite", "-dDownsampleColorImages=false",
                    "-dAutoFilterColorImages=false", "-dColorImageFilter=/FlateEncode", f"-sOutputFile={out}", str(full)], check=True)
    full.unlink()


if __name__ == "__main__":
    data = np.load(HERE / "data.npz")
    vmax = np.log(max(data[k].max() for k in data.files))
    with ProcessPoolExecutor(4) as pool:
        list(pool.map(draw, [(p, r, vmax) for p, n in PEPTIDES.items() for r in range(n)]))
