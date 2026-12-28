"""Draw figures/ramachandran.pdf from data.npz: 100x100 histograms of (phi, psi) for the second residue, 10^4 samples each.

The "test", "original" and "fine_tuned" counts were read back from the plots saved by the SCALLOP evaluation
(test set, MALA-1024). They are exact, except in bins with more than about 60 samples, where neighbouring counts
share a colour (off by 1 or 2). "original" is triangle-no-cycle and "fine_tuned" is square-no-cycle after
fine-tuning, both with exponential weights. The "train" counts are computed from the training data by
tools/train_rama.py and tools/train_rama_big.py, which also check that the same recipe reproduces the test panels.

    python figures/ramachandran/plot.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# ---------- settings to tweak ----------
# Two blocks of panels side by side, as wide as the text of the report (6.30in). The figure is exactly as wide
# as its ink: LEFT of margin, a block, MID (the peptide names of the second block), a block, then the colour bar.
PANEL, GAP = 0.585, 0.05   # size of each panel and the space between them, in inches
LEFT, MID, TOP, BOTTOM = 0.58, 0.26, 0.15, 0.28
RIGHT = 6.30 - LEFT - MID - 8 * PANEL - 6 * GAP   # colour bar and its labels
FONT = 10
BLOCKS = [[("ace", "Ace-A-Nme"), ("aaa", "AAA")], [("acea", "Ace-AAA-Nme"), ("a6", "AAAAAA")]]
# Each title must fit in PANEL + GAP, or it runs into the next panel: "Original" is the original SCALLOP.
COLUMNS = [("train", "Training"), ("test", "Test"), ("original", "Original"), ("fine_tuned", "Fine-tuned")]
INK, MUTED = "#191919", "#666666"

HERE = Path(__file__).parent
d = np.load(HERE / "data.npz")
plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage[varqu]{zi4}",
    "font.family": "serif", "font.size": FONT, "axes.titlesize": FONT - 2, "axes.labelsize": FONT,
    "xtick.labelsize": FONT - 2, "ytick.labelsize": FONT - 2, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2, "ytick.major.size": 2, "xtick.major.pad": 2})

WIDTH, ROWS = 6.30, 2
HEIGHT = TOP + ROWS * PANEL + (ROWS - 1) * GAP + BOTTOM
fig = plt.figure(figsize=(WIDTH, HEIGHT))
vmax = np.log(max(h.max() for h in d.values()))
ticks = [-np.pi, 0, np.pi], [r"$-\pi$", "$0$", r"$\pi$"]
for b, block in enumerate(BLOCKS):
    left = LEFT + b * (4 * PANEL + 3 * GAP + MID)
    for i, (row, peptide) in enumerate(block):
        y = BOTTOM + (ROWS - 1 - i) * (PANEL + GAP)
        fig.text((left - (0.50 if b == 0 else 0.12)) / WIDTH, (y + PANEL / 2) / HEIGHT, peptide, rotation=90,
                 ha="center", va="center", fontsize=FONT - 3.8)   # must be shorter than a panel
        for j, (column, title) in enumerate(COLUMNS):
            ax = fig.add_axes([(left + j * (PANEL + GAP)) / WIDTH, y / HEIGHT, PANEL / WIDTH, PANEL / HEIGHT])
            h = d[f"{row}_{column}"].astype(float)
            free_energy = -np.log(np.where(h > 0, h, np.nan) / h.max())      # in units of k_B T, zero at the fullest bin
            im = ax.imshow(free_energy.T, origin="lower", extent=[-np.pi, np.pi] * 2, cmap="viridis_r",
                           vmin=0, vmax=vmax, interpolation="none", aspect="auto")
            ax.axvline(0, color=MUTED, lw=0.5, ls=(0, (3, 3)))
            ax.text(0.95, 0.06, r"$%.2f\%%$" % (100 * h[50:].sum() / h.sum()), transform=ax.transAxes, ha="right",
                    fontsize=FONT - 3, bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.8))
            ax.set_xticks(*ticks)
            ax.set_yticks(*ticks)
            for label, side in zip(ax.get_xticklabels(), ("left", "center", "right")):   # keep pi and -pi apart
                label.set_ha(side)
            for label, side in zip(ax.get_yticklabels(), ("bottom", "center", "top")):
                label.set_va(side)
            if i == 0:
                ax.set_title(title, pad=3)
            if i == ROWS - 1:
                ax.set_xlabel(r"$\varphi$", labelpad=-1)
            else:
                ax.tick_params(labelbottom=False)
            if b == 0 and j == 0:
                ax.set_ylabel(r"$\psi$", labelpad=-3)
            else:
                ax.tick_params(labelleft=False)
bar = fig.colorbar(im, cax=fig.add_axes([(WIDTH - RIGHT + GAP) / WIDTH, BOTTOM / HEIGHT, 0.08 / WIDTH,
                                         1 - (TOP + BOTTOM) / HEIGHT]), ticks=range(5))
bar.set_label(r"Free energy ($k_BT$)", fontsize=FONT - 2)
bar.outline.set_linewidth(0.6)
fig.savefig(HERE.parent / "ramachandran.pdf")
