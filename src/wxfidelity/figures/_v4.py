"""Copied verbatim from the revision's figure code (figures_v4.py): only the definitions the paper's figures use;
paths are module variables set by wxfidelity.figures.paper.configure."""
from __future__ import annotations

from __future__ import annotations
import collections
import csv
import glob
import json
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle
from . import _figstyle as S
from . import _v2 as V
from . import _v3 as V3
from . import _printstyle as P

CONSENSUS_DIR = MAPS_DIR = RUN_DIR = None              # set by paper.configure




OUT = None                                   # set by paper.configure: results/figures_e


FS = P.FS


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)


def save(fig, stem, rows=None):
    P.save(fig, OUT / stem)
    if rows is not None:
        write_csv(stem, rows)


def fig_in(h, w=P.W2):
    return plt.figure(figsize=(w, h))


def ax_in(fig, x, y, w, h, **kw):
    W, H = fig.get_size_inches()
    return fig.add_axes([x / W, y / H, w / W, h / H], **kw)


def fit(vals, pad=0.05, log=False, include=()):
    v = np.concatenate([np.ravel(np.asarray(x, float)) for x in vals] + [np.ravel(np.asarray(include, float))])
    v = v[np.isfinite(v)]
    if log:
        v = v[v > 0]; lo, hi = np.log10(v.min()), np.log10(v.max()); d = max((hi - lo) * pad, 0.02)
        return 10 ** (lo - d), 10 ** (hi + d)
    lo, hi = v.min(), v.max(); d = max((hi - lo) * pad, 1e-3)
    return lo - d, hi + d


def logticks(ax, axis="y", ticks=None):
    a = ax.yaxis if axis == "y" else ax.xaxis
    lo, hi = (ax.get_ylim() if axis == "y" else ax.get_xlim())
    ticks = ticks or [t for t in (0.003, 0.01, 0.03, 0.1, 0.2, 0.3, 0.5, 0.7, 1, 1.5, 2, 3, 5, 10, 20, 30) if lo <= t <= hi]
    a.set_major_locator(plt.FixedLocator(ticks)); a.set_major_formatter(plt.FuncFormatter(lambda v, _: f"{v:g}"))
    a.set_minor_formatter(plt.NullFormatter())


def ytick_id(ax, models, pad=9.5, off=-5.0, s=13):
    from matplotlib.transforms import offset_copy
    ax.tick_params(axis="y", pad=pad, length=0)
    tr = offset_copy(ax.get_yaxis_transform(), fig=ax.figure, x=off, units="points")
    for k_, m in enumerate(models):
        ax.scatter([0], [k_], transform=tr, clip_on=False, **P.sct(m, s))


def _smooth_l(y, l0=10, w=5):
    """Running mean over w degrees for l > l0 (display of per-degree spectra; the source CSV keeps the raw values)."""
    y = np.asarray(y, float); out = y.copy(); h = w // 2
    for i in range(l0 + 1, len(y)):
        out[i] = np.nanmean(y[max(0, i - h):min(len(y), i + h + 1)])
    return out


NE = None                                    # set by paper.configure (settings paths.natural_earth)


STATE_COUNTRIES = {"United States of America", "Canada", "Australia", "Argentina", "Brazil", "Mexico", "Chile"}


def _ne_lines(name, keep=None, polygons=False):
    """Natural Earth features as a list of (lon, lat) arrays (polygon rings for lakes)."""
    out = []
    for f in json.load(open(NE / f"{name}.geojson"))["features"]:
        g = f["geometry"]
        if g is None or (keep is not None and not keep(f["properties"])):
            continue
        if g["type"] == "LineString":
            parts = [g["coordinates"]]
        elif g["type"] == "MultiLineString":
            parts = g["coordinates"]
        elif g["type"] == "Polygon":
            parts = g["coordinates"]
        else:
            parts = [ring for poly in g["coordinates"] for ring in poly]
        out += [np.asarray(p_, float) for p_ in parts if len(p_) > 1]
    return out


def _clip_lines(lines, box, pad=2.0):
    """Lines shifted by 0/±360 deg into the crop's longitude frame, keeping only those that enter the (padded) crop."""
    lo0, lo1, la0, la1 = box; out = []
    for L in lines:
        for sh in (-360.0, 0.0, 360.0):
            x = L[:, 0] + sh
            if x.max() < lo0 - pad or x.min() > lo1 + pad or L[:, 1].max() < la0 - pad or L[:, 1].min() > la1 + pad:
                continue
            out.append(np.c_[x, L[:, 1]])
    return out


def _deg(v, axis):
    if axis == "lat":
        return "0°" if abs(v) < 1e-9 else f"{abs(v):g}°{'N' if v > 0 else 'S'}"
    w = ((v + 180) % 360) - 180
    return "0°" if abs(w) < 1e-9 else ("180°" if abs(abs(w) - 180) < 1e-9 else f"{abs(w):g}°{'E' if w > 0 else 'W'}")


def _lon_ticks(lo, hi, width_in, min_gap_in=0.36, edge_in=0.16):
    """Longitude labels for a narrow map panel: at least two where possible, spaced >= min_gap_in and kept edge_in from the frame
    (so labels of neighbouring panels never touch). Returns (labelled ticks, grid-line positions at the same spacing)."""
    deg_per_in = (hi - lo) / width_in; margin = edge_in * deg_per_in; best = None
    for step in (10, 20, 15, 30, 5):
        if step < min_gap_in * deg_per_in:
            continue
        for off in range(0, step, 5):
            t = [float(v) for v in np.arange(off - 360, 721, step) if lo + margin <= v <= hi - margin]
            sc = (min(len(t), 2), step % 10 == 0, -step, len(t))
            if best is None or sc > best[0]:
                best = (sc, t, step, off)
    _, t, step, off = best
    return t, [float(v) for v in np.arange(off - 360, 721, step) if lo < v < hi]


def supp_s16_maps():
    from matplotlib.colors import BoundaryNorm, ListedColormap
    from matplotlib.collections import LineCollection
    M = Path(MAPS_DIR); files = sorted(M.glob("*.npz"))
    cols = ["era5", "gfs", "aifs", "pangu", "fengwu", "fcn3", "aifsens"]
    cold = ["#0d366b", "#184f95", "#2a78d6", "#6da7ec", "#b7d3f6"]; warm = ["#f6c4c3", "#ee8f8e", "#e34948", "#b3302f", "#7a1d1c"]
    cmap = ListedColormap(cold + ["#f0efec", "#f0efec"] + warm); bounds = np.array([-5, -4, -3, -2, -1.5, -1, 0, 1, 1.5, 2, 3, 4, 5], float)
    norm = BoundaryNorm(bounds, cmap.N)
    coast = _ne_lines("ne_50m_coastline"); borders = _ne_lines("ne_50m_admin_0_boundary_lines_land")
    states = _ne_lines("ne_10m_admin_1_states_provinces_lines", keep=lambda p_: p_.get("ADM0_NAME") in STATE_COUNTRIES)
    lakes = _ne_lines("ne_50m_lakes", keep=lambda p_: (p_.get("scalerank") or 9) <= 2, polygons=True)
    data = []
    for f in files:
        with np.load(f) as z:
            data.append({k: z[k] for k in z.files})
    meta = [json.loads(str(d["meta"])) for d in data]
    # panel geometry: equal width, height from the true aspect of each crop (equirectangular, standard parallel = crop centre)
    W, gx, left, top_pad = 0.875, 0.055, 0.66, 0.3
    hs = []
    for d in data:
        lat, lon = d["lat"], d["lon"]; phi = np.deg2rad(np.mean(lat))
        hs.append(W * (lat.max() - lat.min()) / ((lon.max() - lon.min()) * np.cos(phi)))
    gap_row, cb_h = 0.2, 0.62
    FH = top_pad + sum(hs) + gap_row * len(hs) + cb_h
    fig = fig_in(FH); rows = []; y = FH - top_pad
    for i, (d, mt, h) in enumerate(zip(data, meta, hs)):
        y -= h
        lat, lon, sig, box = d["lat"], d["lon"], d["sigma"], mt["box"]
        ext = (lon.min(), lon.max(), lat.min(), lat.max())
        lat_t = [v for v in np.arange(-90, 91, 10) if ext[2] + 1 <= v <= ext[3] - 1]
        lon_t, lon_g = _lon_ticks(ext[0], ext[1], W)
        segs = {k: _clip_lines(v, ext) for k, v in (("coast", coast), ("borders", borders), ("states", states), ("lakes", lakes))}
        for jx, m in enumerate(cols):
            ax = ax_in(fig, left + jx * (W + gx), y, W, h)
            a = d[f"{m}_anom"] / sig
            ax.pcolormesh(lon, lat, a, cmap=cmap, norm=norm, shading="nearest", rasterized=True, zorder=1)
            for k, (c_, lw_) in {"states": (S.MUTED, 0.22), "lakes": (S.INK2, 0.3), "borders": (S.INK2, 0.38), "coast": (S.INK, 0.45)}.items():
                ax.add_collection(LineCollection(segs[k], colors=c_, linewidths=lw_, zorder=3, capstyle="round", gid="clipped"))
            for v in lon_g:
                ax.axvline(v, color=S.INK, alpha=0.35, linewidth=0.3, linestyle=(0, (2, 2)), zorder=4)
            ax.plot([box[2], box[3], box[3], box[2], box[2]], [box[0], box[0], box[1], box[1], box[0]], color=S.INK, linewidth=0.8, zorder=5)
            ax.set_xlim(ext[0], ext[1]); ax.set_ylim(ext[2], ext[3])
            ax.set_xticks(lon_t); ax.set_yticks(lat_t)
            ax.grid(False); ax.yaxis.grid(True, color=S.INK, alpha=0.35, linewidth=0.3, linestyle=(0, (2, 2)), zorder=4)
            ax.set_axisbelow(False)
            ax.set_xticklabels([_deg(v, "lon") for v in lon_t], fontsize=FS["small"])
            ax.set_yticklabels([_deg(v, "lat") for v in lat_t] if jx == 0 else [], fontsize=FS["small"])
            ax.tick_params(length=1.5, pad=1.2, width=0.4)
            for sp in ax.spines.values():
                sp.set_visible(True); sp.set_color(S.INK2); sp.set_linewidth(0.5)
            inbox = (lat[:, None] >= box[0]) & (lat[:, None] <= box[1]) & (lon[None, :] >= box[2]) & (lon[None, :] <= box[3]) & (d["lsm"] > 0.5)
            mean_in = float(np.mean(a[inbox])); rows.append({"case": files[i].stem, "forecast": m, "mean_sigma_in_box_land": round(mean_in, 3)})
            ax.text(0.04, 0.04, f"{mean_in:+.1f}σ".replace("-", "−"), transform=ax.transAxes, fontsize=FS["small"], color=S.INK, zorder=6, va="bottom", ha="left",
                    bbox=dict(boxstyle="square,pad=0.15", facecolor=S.SURFACE, edgecolor="none", alpha=0.85))
            if i == 0:
                if m == "era5":
                    ax.annotate("ERA5", (0.5, 1.0), xycoords="axes fraction", xytext=(0, 2.5), textcoords="offset points", fontsize=FS["title"],
                                ha="center", va="bottom", color=S.INK)
                else:
                    from matplotlib.textpath import TextPath
                    from matplotlib import font_manager as fm
                    tw = TextPath((0, 0), S.NAME[m], size=FS["title"], prop=fm.FontProperties(family="Liberation Sans")).get_extents().width
                    ax.annotate(S.NAME[m], (0.5, 1.0), xycoords="axes fraction", xytext=(5, 2.5), textcoords="offset points", fontsize=FS["title"],
                                ha="center", va="bottom", color=S.INK)
                    from matplotlib.transforms import offset_copy
                    tr = offset_copy(ax.transAxes, fig=fig, x=5 - tw / 2 - 5.5, y=2.5 + FS["title"] * 0.36, units="points")
                    ax.scatter([0.5], [1.0], transform=tr, clip_on=False, **P.sct(m, 12))
        peak = (dt_from(mt["init"]) + __import__("datetime").timedelta(hours=72)).strftime("%d %b %Y")
        name = {"pacific_northwest": "Pacific NW cold", "northern_europe": "N. Europe warm", "australia_southeast": "SE Australia warm",
                "texas_south_central_us": "S-central US cold", "southern_south_america": "S. South America cold",
                "canada_prairies": "Canadian Prairies warm"}[mt["region"]]
        lab = fig.add_axes([0.0, y / FH, 0.34 / P.W2, h / FH]); lab.axis("off"); lab.set_xlim(0, 1); lab.set_ylim(0, 1)
        lab.text(0.04, 1.0, "abcdef"[i], fontsize=FS["letter"], weight="bold", va="top", ha="left")
        lab.text(0.68, 0.5, f"{name}\n{peak}", fontsize=FS["small"], rotation=90, va="center", ha="center", linespacing=1.15)
        y -= gap_row
    cax = fig.add_axes([1.6 / P.W2, 0.36 / FH, 4.0 / P.W2, 0.09 / FH])
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=norm, cmap=cmap), cax=cax, orientation="horizontal", ticks=bounds)
    cb.ax.set_xticklabels([f"{b:g}".replace("-", "−") for b in bounds], fontsize=FS["tick"]); cb.outline.set_linewidth(0.4)
    cb.ax.tick_params(length=1.5, width=0.4, pad=1.5)
    cb.set_label("T2M anomaly on the observed peak day (σ)", fontsize=FS["label"], labelpad=2)
    save(fig, "supp_s16_extreme_maps", rows)


def dt_from(s_):
    import datetime
    return datetime.datetime.strptime(s_, "%Y%m%dT%H%M%SZ")


def _tw(txt, fs, bold=False):
    from matplotlib.textpath import TextPath
    from matplotlib import font_manager as fm
    return TextPath((0, 0), txt, size=fs, prop=fm.FontProperties(family="Liberation Sans", weight="bold" if bold else "normal")).get_extents().width
