"""Copied verbatim from the revision's figure code (figstyle.py), whole module."""
import matplotlib as mpl
import matplotlib.pyplot as plt

SURFACE = "#ffffff"
INK, INK2, MUTED = "#0b0b0b", "#52514e", "#898781"
GRID, AXIS = "#e1e0d9", "#c3c2b7"
FAM_COLOR = {"point": "#2a78d6", "distributional": "#eb6834", "nwp": "#1baf7a", "reference": INK}
FAM_LABEL = {"point": "Point-estimate objectives", "distributional": "Distributional objectives", "nwp": "NWP (GFS)", "reference": "ERA5"}
SERIES2 = ("#2a78d6", "#eb6834")        # two-series panels: slot 1, slot 2
NAME = {"aifs": "AIFS", "aurora": "Aurora", "aurora15": "Aurora 1.5", "fengwu": "FengWu", "fuxi": "FuXi", "graphcast": "GraphCast",
        "pangu": "Pangu", "sfno": "SFNO", "aifsens": "AIFS-ENS", "fcn3": "FCN3", "atlas": "Atlas", "atlascrps": "AtlasCRPS",
        "aurora15ens": "Aurora 1.5 Ens", "gfs": "GFS", "era5": "ERA5"}
POINT = ["aifs", "aurora", "aurora15", "fengwu", "fuxi", "graphcast", "pangu", "sfno"]
DISTRIB = ["aifsens", "fcn3", "atlas", "atlascrps", "aurora15ens"]
ORDER = POINT + DISTRIB + ["gfs"]
FAMILY = {m: "point" for m in POINT} | {m: "distributional" for m in DISTRIB} | {"gfs": "nwp"}


def apply():
    mpl.rcParams.update({
        "figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "savefig.facecolor": SURFACE,
        "font.family": "DejaVu Sans", "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9,
        "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
        "text.color": INK, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
        "axes.edgecolor": AXIS, "axes.linewidth": 0.8, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
        "grid.linestyle": "-", "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
        "lines.linewidth": 1.6, "lines.markersize": 6, "lines.solid_capstyle": "round",
        "legend.frameon": False, "pdf.fonttype": 42, "ps.fonttype": 42,
    })


def save(fig, path_stem):
    fig.savefig(f"{path_stem}.pdf", bbox_inches="tight", dpi=300)     # dpi only affects rasterized artists (map cells)
    fig.savefig(f"{path_stem}.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


# ------------------------------------------------------------------------------------------------ per-model identity (revision, user feedback 2026-10-23)
# 14 forecasts > 8 distinguishable hues, so identity is composite (dataviz rule: never generate a 9th hue):
#   colour  = model lineage, the 8 validated reference slots in fixed order (adjacent CVD dE >= 9.1, normal-vision >= 19.6);
#             two members of a lineage share its hue (AIFS/AIFS-ENS, Aurora/Aurora 1.5/Aurora 1.5 Ens, Atlas/AtlasCRPS,
#             SFNO/FCN3) and are told apart by fill and marker shape
#   fill    = training objective: filled marker + solid line = point-estimate; hollow marker + dashed line = distributional
#   marker  = unique per forecast; GFS = black, hexagon, thick line
#   every series is also direct-labelled or named on an axis (identity is never colour-alone; aqua/yellow/magenta are
#   < 3:1 on white, which the relief rule covers with these labels)
SLOT = {"blue": "#2a78d6", "orange": "#eb6834", "aqua": "#1baf7a", "yellow": "#eda100", "magenta": "#e87ba4",
        "green": "#008300", "violet": "#6250d6", "red": "#e34948"}
MODEL_STYLE = {
    "aifs":        dict(color=SLOT["blue"],    marker="o", filled=True),
    "aifsens":     dict(color=SLOT["blue"],    marker="o", filled=False),
    "aurora":      dict(color=SLOT["orange"],  marker="s", filled=True),
    "aurora15":    dict(color=SLOT["orange"],  marker="D", filled=True),
    "aurora15ens": dict(color=SLOT["orange"],  marker="D", filled=False),
    "pangu":       dict(color=SLOT["aqua"],    marker="^", filled=True),
    "fengwu":      dict(color=SLOT["yellow"],  marker="v", filled=True),
    "fuxi":        dict(color=SLOT["magenta"], marker="P", filled=True),
    "graphcast":   dict(color=SLOT["green"],   marker="X", filled=True),
    "atlas":       dict(color=SLOT["violet"],  marker="*", filled=False),
    "atlascrps":   dict(color=SLOT["violet"],  marker="p", filled=False),
    "sfno":        dict(color=SLOT["red"],     marker="<", filled=True),
    "fcn3":        dict(color=SLOT["red"],     marker=">", filled=False),
    "gfs":         dict(color=INK,             marker="h", filled=True),
}


def mstyle(m, size=6.0, line=True):
    """Keyword arguments for ax.plot giving model m its identity (line + marker)."""
    s = MODEL_STYLE[m]
    kw = dict(color=s["color"], marker=s["marker"], markersize=size * (1.35 if s["marker"] == "*" else 1.0),
              markeredgecolor=s["color"], markeredgewidth=1.1, markerfacecolor=s["color"] if s["filled"] else SURFACE)
    if line:
        kw.update(linestyle="-" if s["filled"] else (0, (4, 1.6)), linewidth=2.2 if m == "gfs" else 1.3)
    else:
        kw.update(linestyle="none")
    return kw


def scatter_kw(m, s=48):
    st = MODEL_STYLE[m]
    return dict(marker=st["marker"], s=s * (1.6 if st["marker"] == "*" else 1.0), facecolors=st["color"] if st["filled"] else SURFACE,
                edgecolors=st["color"], linewidths=1.2, zorder=3)


def model_legend(ax, models=None, loc="upper left", ncol=1, fontsize=7, **kw):
    """Named legend with each model's line + marker; families grouped by the order of `models`."""
    from matplotlib.lines import Line2D
    models = models or ORDER
    h = [Line2D([0], [0], **mstyle(m, 5.5)) for m in models]
    return ax.legend(h, [NAME[m] for m in models], loc=loc, ncol=ncol, fontsize=fontsize, handlelength=2.6, **kw)


def identity_key(fig, rect=(0.0, 0.0, 1.0, 0.06), ncol=7, fontsize=7.2):
    """A figure-level key: every forecast with its line+marker, grouped point | distributional | NWP."""
    from matplotlib.lines import Line2D
    ax = fig.add_axes(rect); ax.axis("off")
    h = [Line2D([0], [0], **mstyle(m, 5.5)) for m in ORDER]
    lab = [f"{NAME[m]}" for m in ORDER]
    ax.legend(h, lab, loc="center", ncol=ncol, fontsize=fontsize, handlelength=2.8, columnspacing=1.4, frameon=False,
              title="filled + solid = point-estimate objective   ·   hollow + dashed = distributional objective   ·   black hexagon = GFS (NWP)",
              title_fontsize=7.2)
    return ax
