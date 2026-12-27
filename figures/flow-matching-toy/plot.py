"""Draw figures/flow-matching.pdf from data.npz (written by train.py). Takes a few seconds, no training.

    python figures/flow-matching-toy/plot.py
"""
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.cm import ScalarMappable
from matplotlib.colors import LinearSegmentedColormap, Normalize

# ---------- settings to tweak ----------
SIZE = (6.30, 2.75)       # inches; 6.30 is the text width of the report, so 10pt here is 10pt on the page
FONT = 10
N_PATHS = 24              # paths start at evenly spaced quantiles of the noise: denser paths = more samples
VMAX = 5                  # velocities beyond +-VMAX get the end colours
YLIM = (-4.3, 5.0)        # range of positions shown
P_MIN = 0.012             # the field fades to white where the density of samples is below this
SCHEME = "teal-coral"     # one of the names below; each goes from down, through zero, to up
SCHEMES = {
    "blue-red":      ["#1757ac", "#519ced", "#b6d5f8", "#efefef", "#f9c3c0", "#ec4647", "#b32526"],
    "soft blue-red": ["#2f5d9b", "#7aa6d6", "#c9dcef", "#f2f1f0", "#f3cdc4", "#dc8472", "#a8443a"],
    "teal-coral":    ["#0b5563", "#2a8c9a", "#a5d3d6", "#f1efec", "#f6c4b0", "#e5775a", "#b0412c"],
    "blue-orange":   ["#1d4e89", "#5b94cf", "#bed6ee", "#f1f0ee", "#fbd0ab", "#f0904a", "#b9541a"],
    "indigo-amber":  ["#2f3a8f", "#6673c9", "#c0c6ec", "#f2f0ec", "#fbd9a0", "#eda138", "#b86e0b"],
    "purple-green":  ["#5b2a86", "#9467bd", "#d3bfe6", "#f1f0f0", "#bfe0c4", "#4fa56b", "#1f6b3a"],
}
INK, MUTED, FILL = "#191919", "#666666", "#dcdcdc"

HERE = Path(__file__).parent
d = np.load(HERE / "data.npz")
t, x, v, p = d["t"], d["x"], d["v"], d["p"]

plt.rcParams.update({
    "text.usetex": True, "text.latex.preamble": r"\usepackage[T1]{fontenc}\usepackage{lmodern}\usepackage{amsmath}",
    "font.family": "serif", "font.size": FONT, "axes.titlesize": FONT, "axes.labelsize": FONT,
    "xtick.labelsize": FONT - 1, "ytick.labelsize": FONT - 1, "text.color": INK, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "xtick.color": MUTED, "ytick.color": MUTED, "axes.linewidth": 0.6,
    "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5})


def draw(scheme, out):
    cmap, norm = LinearSegmentedColormap.from_list("velocity", SCHEMES[scheme]), Normalize(-VMAX, VMAX)
    fig, (left, mid, right) = plt.subplots(1, 3, figsize=SIZE, sharey=True, gridspec_kw=dict(
        width_ratios=[1, 5, 1], wspace=0.05, left=0.075, right=0.885, bottom=0.165, top=0.915))

    # ---------- learned velocity field, and the paths of samples that follow it ----------
    fade = np.clip(p.T / P_MIN, 0, 1)
    rgba = cmap(norm(v.T))
    rgba[..., 3] = fade**2 * (3 - 2 * fade)
    mid.imshow(rgba, extent=[0, 1, x[0], x[-1]], origin="lower", aspect="auto", interpolation="bilinear")

    starts = np.quantile(d["paths"][0], (np.arange(N_PATHS) + 0.5) / N_PATHS)
    paths = d["paths"][:, [np.abs(d["paths"][0] - s).argmin() for s in starts]]
    mid.plot(d["t_paths"], paths, color=INK, lw=0.55, alpha=0.8)
    for time, points in ((0, paths[0]), (1, paths[-1])):
        mid.plot(np.full(N_PATHS, time), points, "o", ms=2.4, mfc=INK, mec="white", mew=0.3, clip_on=False, zorder=5)
    mid.set(xlim=(0, 1), ylim=YLIM, title="Velocity field", xlabel=r"Time $t$")
    mid.set_xticks([0, 0.25, 0.5, 0.75, 1], ["0", "0.25", "0.5", "0.75", "1"])
    mid.tick_params(left=False)

    # ---------- noise and data densities ----------
    top = 1.08 * max(p[0].max(), p[-1].max())
    for ax, density, side, title, label in ((left, p[0], -1, "Noise", r"$x_0 \sim \mathcal{N}(0, 1)$"),
                                            (right, p[-1], 1, "Data", r"$x_1 \sim p_{\mathrm{data}}$")):
        ax.fill_betweenx(x, 0, side * density, color=FILL, lw=0)
        ax.plot(side * density, x, color=INK, lw=0.9)
        ax.set(xlim=sorted((0, side * top)), xticks=[], title=title, xlabel=label)
        ax.spines[:].set_visible(False)
        ax.xaxis.labelpad = mid.xaxis.labelpad + 12.5   # level with "Time t"
        ax.tick_params(left=False)
    left.set_yticks([-3, 0, 3], ["$-3$", "$0$", "$3$"])
    left.tick_params(left=True)
    left.set_ylabel(r"Position $x$", labelpad=2)

    # ---------- colour scale ----------
    bar = fig.colorbar(ScalarMappable(norm, cmap), cax=fig.add_axes([0.925, 0.30, 0.014, 0.48]), extend="both", ticks=[-VMAX, 0, VMAX])
    bar.outline.set_linewidth(0.4)
    bar.ax.tick_params(length=2, pad=2)
    bar.ax.set_yticklabels([f"$-{VMAX}$", "$0$", f"${VMAX}$"])
    bar.ax.text(0.5, 1.13, "Up", transform=bar.ax.transAxes, ha="center", va="bottom")
    bar.ax.text(0.5, -0.13, "Down", transform=bar.ax.transAxes, ha="center", va="top")

    fig.savefig(out, dpi=400)
    plt.close(fig)


if __name__ == "__main__":
    draw(SCHEME, HERE.parent / "flow-matching.pdf")
