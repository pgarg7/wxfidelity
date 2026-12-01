"""Copied verbatim from the revision's figure code (printstyle.py), whole module; FONT_DIR is set by
wxfidelity.figures.paper.configure."""
from __future__ import annotations

import glob

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib import font_manager as fm
from matplotlib.lines import Line2D

from . import _figstyle as S

FONT_DIR = ""                                # set by paper.configure (settings paths.fonts)
W2, W1 = 7.2, 3.46                     # double- and single-column widths (in)
FS = dict(letter=8.0, title=7.0, label=7.0, tick=7.0, data=6.6, key=7.0, small=6.3)   # nothing below 6.3 pt; 7 pt is the guide maximum
DPI = 600


def apply():
    for f in glob.glob(f"{FONT_DIR}/*.ttf"):
        fm.fontManager.addfont(f)
    S.apply()
    mpl.rcParams.update({
        "font.family": ["Liberation Sans", "DejaVu Sans", "STIXGeneral"],      # per-glyph fallback for ⟨⟩ℒ𝒟𝒯𝒜𝒫 etc.
        "mathtext.fontset": "custom", "mathtext.rm": "Liberation Sans", "mathtext.it": "Liberation Sans:italic",
        "mathtext.bf": "Liberation Sans:bold", "mathtext.sf": "Liberation Sans", "mathtext.fallback": "stixsans",
        "font.size": FS["label"], "axes.titlesize": FS["title"], "axes.labelsize": FS["label"], "xtick.labelsize": FS["tick"],
        "ytick.labelsize": FS["tick"], "legend.fontsize": FS["key"], "legend.title_fontsize": FS["key"],
        "axes.linewidth": 0.6, "grid.linewidth": 0.4, "lines.linewidth": 1.0, "lines.markersize": 3.2,
        "xtick.major.width": 0.6, "ytick.major.width": 0.6, "xtick.major.size": 2.5, "ytick.major.size": 2.5,
        "xtick.minor.width": 0.4, "ytick.minor.width": 0.4, "xtick.minor.size": 1.5, "ytick.minor.size": 1.5,
        "xtick.major.pad": 2.0, "ytick.major.pad": 2.0, "axes.labelpad": 2.5, "axes.titlepad": 4.0,
        "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": DPI, "figure.dpi": 100,
        "xtick.color": S.AXIS, "ytick.color": S.AXIS, "xtick.labelcolor": S.INK2, "ytick.labelcolor": S.INK2, "axes.labelcolor": S.INK,
        "legend.handlelength": 2.0, "legend.borderaxespad": 0.3, "legend.labelspacing": 0.35, "legend.columnspacing": 1.0,
    })


def mst(m, size=3.0, line=True, lw=None):
    """Model identity for print: S.mstyle with print line widths."""
    kw = S.mstyle(m, size, line)
    kw["markeredgewidth"] = 0.8
    if line:
        kw["linewidth"] = lw if lw is not None else (1.5 if m == "gfs" else 0.95)
        if not S.MODEL_STYLE[m]["filled"]:
            kw["linestyle"] = (0, (3.2, 1.3))
    return kw


def sct(m, s=20):
    kw = S.scatter_kw(m, s); kw["linewidths"] = 0.8
    return kw


def panel(ax, letter, text="", y=1.0, pad=3.5, x=0.0):
    """Panel label: bold lowercase letter (8 pt) followed by a short description (7 pt), top-left of the axes."""
    ax.set_title("")
    a = ax.annotate(letter, (x, y), xycoords="axes fraction", xytext=(0, pad), textcoords="offset points", fontsize=FS["letter"],
                    weight="bold", ha="left", va="bottom", annotation_clip=False)
    if text:
        from matplotlib.textpath import TextPath
        w = TextPath((0, 0), letter, size=FS["letter"], prop=fm.FontProperties(family="Liberation Sans", weight="bold")).get_extents().width
        ax.annotate(text, (x, y), xycoords="axes fraction", xytext=(w + 4.0, pad + 0.4), textcoords="offset points", fontsize=FS["title"],
                    ha="left", va="bottom", annotation_clip=False)
    return a


def key(fig, rect, groups=None, fs=None, rows=None):
    """Grouped model key drawn at rect (figure fraction): 'Point-estimate' / 'Distributional' / 'NWP' rows of line+marker+name.
    rows: list of lists of group indices per line (default: [[0], [1, 2]])."""
    from matplotlib.textpath import TextPath
    fs = fs or FS["key"]
    groups = groups or [("Point-estimate", S.POINT), ("Distributional", S.DISTRIB), ("NWP", ["gfs"])]
    rows = rows or [[0], [1, 2]]
    ax = fig.add_axes(rect); ax.axis("off"); ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    wpt = rect[2] * fig.get_figwidth() * 72
    tw = lambda s, bold=False: TextPath((0, 0), s, size=fs, prop=fm.FontProperties(family="Liberation Sans", weight="bold" if bold else "normal")).get_extents().width
    line_h = 1.0 / len(rows); hl = 16.0
    lines = []
    for r, gi in enumerate(rows):
        x = 0.0; items = []
        for g in gi:
            name, ms = groups[g]
            items.append(("label", name, x)); x += tw(name, True) + 6
            for m in ms:
                items.append(("model", m, x)); x += hl + 3 + tw(S.NAME[m]) + 9
            x += 8
        lines.append((items, x))
    total = max(x for _, x in lines)
    x0 = max(0.0, (wpt - total) / 2)
    for r, (items, _) in enumerate(lines):
        y = 1 - (r + 0.5) * line_h
        for kind, v, x in items:
            X = (x0 + x) / wpt
            if kind == "label":
                ax.text(X, y, v, fontsize=fs, weight="bold", va="center", ha="left", color=S.INK)
            else:
                kw = mst(v, 3.4); kw.update(marker=None)
                ax.add_line(Line2D([X, X + hl / wpt], [y, y], **kw))
                ax.add_line(Line2D([X + hl / (2 * wpt)], [y], **mst(v, 3.4, line=False)))
                ax.text(X + (hl + 3) / wpt, y, S.NAME[v], fontsize=fs, va="center", ha="left", color=S.INK)
    return ax


def key_vertical(fig, rect, fs=None, groups=None, cols=None, step=None):
    """The grouped model key as columns (for an empty corner of a figure). cols: list of lists of group indices per column
    (default: one column holding every group)."""
    fs = fs or FS["key"]
    groups = groups or [("Point-estimate", S.POINT), ("Distributional", S.DISTRIB), ("NWP", ["gfs"])]
    cols = cols or [list(range(len(groups)))]
    ax = fig.add_axes(rect); ax.axis("off")
    hpt = rect[3] * fig.get_figheight() * 72; wpt = rect[2] * fig.get_figwidth() * 72
    nmax = max(sum(1 + len(groups[g][1]) for g in c) + 0.5 * (len(c) - 1) for c in cols)
    step = step or min(fs * 1.5, hpt / nmax)
    ax.set_xlim(0, wpt); ax.set_ylim(hpt, 0); hl = 16.0; cw = wpt / len(cols)
    for ci, c in enumerate(cols):
        x0 = ci * cw; y = step / 2
        for g in c:
            name, ms = groups[g]
            ax.text(x0, y, name, fontsize=fs, weight="bold", va="center", ha="left", color=S.INK); y += step
            for m in ms:
                kw = mst(m, 3.4); kw.update(marker=None)
                ax.add_line(Line2D([x0 + 3, x0 + 3 + hl], [y, y], **kw)); ax.add_line(Line2D([x0 + 3 + hl / 2], [y], **mst(m, 3.4, line=False)))
                ax.text(x0 + 3 + hl + 4, y, S.NAME[m], fontsize=fs, va="center", ha="left", color=S.INK); y += step
            y += step * 0.5
    return ax


def check_bounds(fig, name=""):
    """Report any data drawn by lines or markers in data coordinates that falls outside its axes limits."""
    bad = []
    for ax in fig.axes:
        if not ax.axison:
            continue
        x0, x1 = sorted(ax.get_xlim()); y0, y1 = sorted(ax.get_ylim())
        tx = ax.transData
        def out(xs, ys):
            xs, ys = np.asarray(xs, float), np.asarray(ys, float); ok = np.isfinite(xs) & np.isfinite(ys)
            return int(np.sum(ok & ((xs < x0 - 1e-9 * abs(x0)) | (xs > x1 + 1e-9 * abs(x1)) | (ys < y0 - 1e-9 * abs(y0)) | (ys > y1 + 1e-9 * abs(y1)))))
        for ln in ax.get_lines():
            if ln.get_transform() != tx or not ln.get_visible():
                continue
            xd, yd = ln.get_xdata(), ln.get_ydata()
            if len(np.atleast_1d(xd)) == 0:
                continue
            n = out(np.atleast_1d(xd), np.atleast_1d(yd))
            if n:
                bad.append((ax.get_label() or id(ax), "line", ln.get_label(), n))
        for col in ax.collections:
            if col.get_transform() == tx and hasattr(col, "get_paths") and type(col).__name__ in ("PolyCollection", "FillBetweenPolyCollection"):
                for pth in col.get_paths():
                    v = pth.vertices
                    if len(v):
                        n = out(v[:, 0], v[:, 1])
                        if n:
                            bad.append((ax.get_label() or id(ax), "band", "", n))
                continue
            if col.get_gid() == "clipped":                                               # map lines: clipped to the frame on purpose
                continue
            if type(col).__name__ == "LineCollection" and col.get_transform() == tx:      # error bars
                segs = [sg for sg in col.get_segments() if len(sg)]
                if segs:
                    v = np.concatenate(segs); n = out(v[:, 0], v[:, 1])
                    if n:
                        bad.append((ax.get_label() or id(ax), "segments", "", n))
                continue
            if not hasattr(col, "get_offsets") or col.get_offset_transform() != tx:
                continue
            off = col.get_offsets()
            if len(off):
                n = out(off[:, 0], off[:, 1])
                if n:
                    bad.append((ax.get_label() or id(ax), "markers", "", n))
    if bad:
        print(f"[bounds] {name}: {len(bad)} artists with data outside the axes:", bad[:8])
    return bad


def check_text(fig, name="", tol=0.5):
    """Report text that runs off the canvas and pairs of visible texts whose boxes overlap (in points)."""
    fig.canvas.draw(); r = fig.canvas.get_renderer(); k = fig.dpi / 72.0
    W, H = fig.get_size_inches() * 72
    boxes = []
    ticklabels, drawn = set(), set()                  # tick labels outside the view interval are kept by matplotlib but never drawn
    for ax in fig.axes + [c for a in fig.axes for c in a.child_axes]:
        for axis in (ax.xaxis, ax.yaxis):
            for tk in axis.get_major_ticks() + axis.get_minor_ticks():
                ticklabels.update({id(tk.label1), id(tk.label2)})
            for tk in (axis._update_ticks() if ax.axison else []):
                if tk.label1.get_visible():
                    drawn.add(id(tk.label1))
                if tk.label2.get_visible():
                    drawn.add(id(tk.label2))
    for t in fig.findobj(lambda a: hasattr(a, "get_text") and hasattr(a, "get_window_extent")):
        if not t.get_visible() or not str(t.get_text()).strip() or (id(t) in ticklabels and id(t) not in drawn):
            continue
        try:
            from matplotlib.text import Text
            b = Text.get_window_extent(t, r)              # text box only (an Annotation's own extent includes its leader line)
        except Exception:
            continue
        x0, y0, x1, y1 = b.x0 / k, b.y0 / k, b.x1 / k, b.y1 / k
        if x1 - x0 <= 0:
            continue
        boxes.append((x0, y0, x1, y1, str(t.get_text())[:28], t.get_rotation() % 180 not in (0.0, 90.0)))
    off = [b[4] for b in boxes if b[0] < -tol or b[1] < -tol or b[2] > W + tol or b[3] > H + tol]
    ov = []
    for i in range(len(boxes)):
        for j in range(i + 1, len(boxes)):
            a, b = boxes[i], boxes[j]
            w = min(a[2], b[2]) - max(a[0], b[0]); h = min(a[3], b[3]) - max(a[1], b[1])
            if w > tol and h > tol and (a[:4] != b[:4]) and not (a[5] and b[5]):      # rotated pairs: axis-aligned boxes overlap by construction
                ov.append((a[4], b[4], round(w, 1), round(h, 1)))
    if off:
        print(f"[text] {name}: {len(off)} off canvas:", off[:8])
    if ov:
        print(f"[text] {name}: {len(ov)} overlapping pairs:", ov[:10])
    return off, ov


def save(fig, stem):
    """Vector PDF (fonts embedded, rasterised map cells at 600 dpi), 600-dpi PNG and LZW RGB TIFF at final size."""
    from PIL import Image
    check_bounds(fig, str(stem).split("/")[-1]); check_text(fig, str(stem).split("/")[-1])
    fig.savefig(f"{stem}.pdf", dpi=DPI)
    fig.savefig(f"{stem}.png", dpi=DPI)
    Image.open(f"{stem}.png").convert("RGB").save(f"{stem}.tif", compression="tiff_lzw", dpi=(DPI, DPI))
    plt.close(fig)
