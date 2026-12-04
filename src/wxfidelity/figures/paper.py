"""Revision figures, version 5 (author feedback 2026-10-26: "visually beautiful and legible for a Nature journal; far less
text; identify models with a legend, not a label on every line"). Same data and panel content as v4 (figures_v4.py), redrawn
for print elegance:
  - no direct labels, leaders or printed values on lines, markers or bars: one shared, grouped legend per figure
    (point-estimate | distributional | NWP, plus any reference line), so the plots carry only data;
  - reference lines and shadings are explained by legend entries, not by text in the plot;
  - no gridlines; thin dark axes with outward ticks; black text; panels sharing an axis show its label once;
  - panels are wider now that no label column is needed;
  - text 6.5-7 pt at the printed width (183 mm), panel letters 8 pt bold with a short label; no titles or notes.
Writes <results>/figures_e/ (vector PDF, 600-dpi PNG and TIFF, source-data CSV).

Copied from the revision's figure code (figures_v5.py); only paths, imports and the entry point differ."""
from __future__ import annotations

import collections
import csv
import glob
import json
from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Rectangle

from . import _figstyle as S
from . import _v2 as V
from . import _v3 as V3
from . import _v4 as V4
from . import _printstyle as P

OUT = None                                   # set by paper.configure: results/figures_e
A = G = None                                 # set by configure()
TC_DIR = RUN_DIR = None
W = P.W2
INK, AXC, GUIDE, BAND = "#141414", "#3d3d3d", "#ececec", "#e9e8e3"
FS = dict(letter=8.0, title=7.0, label=7.0, tick=6.5, key=6.5)
V5_RC = ({
    "axes.grid": False, "axes.edgecolor": AXC, "axes.linewidth": 0.6, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": AXC, "ytick.color": AXC, "xtick.labelcolor": INK, "ytick.labelcolor": INK,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.size": 2.5, "ytick.major.size": 2.5,
    "xtick.minor.size": 1.4, "ytick.minor.size": 1.4, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "xtick.labelsize": FS["tick"], "ytick.labelsize": FS["tick"], "axes.labelsize": FS["label"], "font.size": FS["label"],
    "legend.fontsize": FS["key"], "axes.labelpad": 2.0,
})
# Lineage colours re-stepped for v5: with no names on the lines, two forecasts drawn in the same panel must not share a colour.
# Second members of a lineage take a darker step (Aurora 1.5 rust, AtlasCRPS indigo); SFNO/FCN3 crimson (clear of Aurora orange);
# Atlas purple (clear of AIFS blue). Checked with the dataviz validator for every pair that shares a panel (v5 notes in FIGURE_PLAN.md).
V5_COLOR = {"aurora15": "#7a3510", "aurora15ens": "#7a3510", "atlas": "#7b3fbf", "atlascrps": "#2f2380", "sfno": "#d6264f", "fcn3": "#d6264f"}
for _m, _c in V5_COLOR.items():
    S.MODEL_STYLE[_m]["color"] = _c
V.INTENT["spectral"]["color"] = V5_COLOR["fcn3"]          # intent colour = lineage colour of its reference recipe
AI = [m for m in S.ORDER if m != "gfs"]
CLASSES = V3.CLASSES
COMP, CLAB, CNAME, W7, CCOL = V3.COMP, V3.CLAB, V3.CNAME, V3.W7, V3.CCOL
fit, logticks, ytick_id = V4.fit, V4.logticks, V4.ytick_id
LEADS = (1, 3, 5, 7, 10, 15)


def write_csv(name, rows):
    keys = list(dict.fromkeys(k for r in rows for k in r))
    with open(OUT / f"{name}.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=keys, restval=""); w.writeheader(); w.writerows(rows)


def save(fig, stem, rows=None):
    P.save(fig, OUT / stem)
    if rows is not None:
        write_csv(stem, rows)


# ------------------------------------------------------------------------------------------------ layout (inches)
def fig_in(h):
    return plt.figure(figsize=(W, h))


def ax_in(fig, x, y, w, h, **kw):
    Wf, Hf = fig.get_size_inches()
    return fig.add_axes([x / Wf, y / Hf, w / Wf, h / Hf], **kw)


def grid(fig, x0, y0, w, h, ncols, nrows, dx, dy):
    """Axes on a regular grid; y0 is the bottom of the lowest row; returned row-major from the top-left."""
    return [ax_in(fig, x0 + c * (w + dx), y0 + (nrows - 1 - r) * (h + dy), w, h) for r in range(nrows) for c in range(ncols)]


def lead(ax, days, ticks=LEADS, label=True):
    ax.set_xlim(days[0] - 0.4, days[-1] + 0.4); ax.set_xticks([t for t in ticks if days[0] <= t <= days[-1]])
    ax.set_xlabel("Lead time (days)" if label else "")


def no_x(ax):
    ax.tick_params(labelbottom=False); ax.set_xlabel("")


def no_y(ax):
    ax.tick_params(labelleft=False); ax.set_ylabel("")


def lines(ax, x, ser, models, ms=2.4, markevery=None, lw=None):
    for m in models:
        ax.plot(x, ser[m], **P.mst(m, ms, lw=lw), markevery=markevery)


def ref_line(ax, y, **kw):
    ax.axhline(y, **({"color": AXC, "linewidth": 0.6, "zorder": 1} | kw))


def pair(fig, y, h, x, get, ylabel, letters, titles=("Point-estimate objectives", "Distributional objectives"), extra=("gfs",),
         log=False, ylim=None, ref=None, x0=0.6, w=3.0, gap=0.3, rows=None, key="value", ms=2.4, markevery=None, under=None,
         xlabel="Lead time (days)", xticks=LEADS, xlim=None):
    """Point-estimate | distributional panels side by side on a shared y-axis (labelled once); GFS drawn in both."""
    sers = {m: np.asarray(get(m), float) for _, ms_ in CLASSES for m in list(ms_) + list(extra)}
    yl = ylim or fit(list(sers.values()), log=log, include=[ref] if ref is not None else [])
    axes = []
    for c, (cname, ms_) in enumerate(CLASSES):
        ax = ax_in(fig, x0 + c * (w + gap), y, w, h); models = list(ms_) + list(extra)
        if under:
            under(ax)
        if ref is not None:
            ref_line(ax, ref)
        lines(ax, x, sers, models, ms=ms, markevery=markevery)
        if log:
            ax.set_yscale("log")
        ax.set_ylim(*yl)
        if log:
            logticks(ax, "y")
        ax.set_xlim(*(xlim or (x[0] - 0.4, x[-1] + 0.4)))
        if xticks is not None:
            ax.set_xticks([t for t in xticks if x[0] <= t <= x[-1]])
        ax.set_xlabel(xlabel or "")
        if c == 0:
            ax.set_ylabel(ylabel)
        else:
            no_y(ax)
        if letters:
            P.panel(ax, letters[c], titles[c] if titles else "")
        if rows is not None:
            for m in models:
                if c == 0 or m not in extra:
                    for xx, v in zip(x, sers[m]):
                        rows.append({"model": m, "x": float(xx), key: None if not np.isfinite(v) else round(float(v), 5)})
        axes.append(ax)
    return axes


PD = None
DOT_S, DOT_A = 3.2, 0.38                       # individual start dates: small, light, in the forecast's colour
CENS = dict(marker=">", s=9, facecolors="none", linewidths=0.6)


def per_date():
    """Single-start-date values behind each summary with an error bar (analysis/per_date.py)."""
    global PD
    if PD is None:
        PD = json.load(open(A / "per_date_tables.json"))
    return PD


def jit(n, w=0.42):
    """Deterministic, evenly filled vertical offsets for n dots in a strip row."""
    return ((np.arange(n) * 0.6180339887) % 1.0 - 0.5) * w


def dots_row(ax, k, vals, m, cens_at=None):
    """Individual values in strip row k; non-finite values (never crossed the threshold) drawn as open triangles at cens_at."""
    v = np.asarray(vals, float); o = jit(len(v)); col = S.MODEL_STYLE[m]["color"]; f = np.isfinite(v)
    ax.scatter(v[f], k + o[f], s=DOT_S, color=col, alpha=DOT_A, linewidths=0, zorder=1.5)
    if cens_at is not None and (~f).any():
        ax.scatter(np.full((~f).sum(), cens_at), k + o[~f], edgecolors=col, zorder=1.6, **CENS)


def dots_xy(ax, xs, ys, m, s=DOT_S):
    ax.scatter(xs, ys, s=s, color=S.MODEL_STYLE[m]["color"], alpha=DOT_A, linewidths=0, zorder=1.5)


def strip(ax, order, vals, ci=None, s=18, names=True, pts=None, cens_at=None):
    """One row per forecast: individual values (pts) as light dots, interval as a pale bar, value as the forecast's marker;
    names (with marker) on the y-axis."""
    for k in range(len(order)):
        ax.axhline(k, color=GUIDE, linewidth=0.5, zorder=0)
    for k, m in enumerate(order):
        if pts is not None:
            dots_row(ax, k, pts[k], m, cens_at)
        if ci is not None:
            ax.plot(ci[k], [k, k], color=S.MODEL_STYLE[m]["color"], linewidth=1.1, alpha=0.6, solid_capstyle="round", zorder=2)
        ax.scatter([vals[k]], [k], **(P.sct(m, s) | {"zorder": 3}))
    ax.set_yticks(range(len(order)))
    if names:
        ax.set_yticklabels([S.NAME[m] for m in order]); ytick_id(ax, order)
    else:
        ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
    ax.set_ylim(len(order) - 0.4, -0.6); ax.spines["left"].set_visible(False)


# ------------------------------------------------------------------------------------------------ the shared legend
HL = 15.0                                       # handle length (pt)


def _w(e, fs):
    if e[0] == "head":
        return V4._tw(e[1], fs, True) + 5.0
    if e[0] == "gap":
        return 10.0
    lab = S.NAME[e[1]] if e[0] == "model" else e[2]
    return HL + 3.0 + V4._tw(lab, fs) + 8.0


def _draw(ax, e, x, y, fs):
    if e[0] == "head":
        ax.text(x, y, e[1], fontsize=fs, weight="bold", va="center", ha="left", color=INK); return
    if e[0] == "gap":
        return
    if e[0] == "model":
        m = e[1]; kw = P.mst(m, 3.0); kw.update(marker=None)
        ax.add_line(Line2D([x, x + HL], [y, y], **kw)); ax.add_line(Line2D([x + HL / 2], [y], **P.mst(m, 3.0, line=False)))
        lab = S.NAME[m]
    else:
        kind, st, lab = e
        if kind == "line":
            ax.add_line(Line2D([x, x + HL], [y, y], **st))
        elif kind == "patch":
            ax.add_patch(Rectangle((x, y - 3.2), HL, 6.4, **({"linewidth": 0} | st)))
        elif kind == "marker":
            ax.scatter([x + HL / 2], [y], **st)
    ax.text(x + HL + 3.0, y, lab, fontsize=fs, va="center", ha="left", color=INK)


def key(fig, y=0.06, extra=(), models=None, rows=None, fs=None, extra_rows=()):
    """Grouped legend across the foot of the figure (y = bottom, inches): point-estimate | distributional | NWP model entries,
    then `extra` entries ((kind, style, label) with kind line|patch|marker, ("model", m) or ("head", text)); each list in
    `extra_rows` is drawn as one more row below. Rows wrap to fit the width. Returns the legend height (inches)."""
    fs = fs or FS["key"]; ms = set(models if models is not None else S.ORDER)
    grp = {"point": [("head", "Point-estimate")] + [("model", m) for m in S.POINT if m in ms],
           "dist": [("head", "Distributional")] + [("model", m) for m in S.DISTRIB if m in ms],
           "nwp": [("head", "NWP"), ("model", "gfs")] if "gfs" in ms else [], "ref": list(extra)}
    for g in ("point", "dist"):
        if len(grp[g]) == 1:
            grp[g] = []
    for i, ex in enumerate(extra_rows):
        grp[f"x{i}"] = list(ex)
    if extra_rows and not rows:
        rows = [["point"], ["dist", "nwp", "ref"]] + [[f"x{i}"] for i in range(len(extra_rows))]
    Wpt = fig.get_figwidth() * 72
    def build(rws):
        out = []
        for r in rws:
            ents = []
            for g in r:
                if grp[g]:
                    ents += ([("gap",)] if ents else []) + grp[g]
            if ents:
                out.append(ents)
        return out
    cand = [rows] if rows else [[["point"], ["dist", "nwp", "ref"]], [["point"], ["dist", "nwp"], ["ref"]], [["point", "dist", "nwp", "ref"]]]
    lns = None
    for rws in (cand if not rows else [rows]):
        L = build(rws)
        if all(sum(_w(e, fs) for e in l) <= Wpt - 10 for l in L):
            lns = L; break
    lns = lns or build(cand[-1] if not rows else rows)
    step = fs * 1.75; h = len(lns) * step / 72
    Hf = fig.get_figheight(); ax = fig.add_axes([0, y / Hf, 1, h / Hf]); ax.axis("off")
    ax.set_xlim(0, Wpt); ax.set_ylim(0, h * 72)
    x0 = max(6.0, (Wpt - max(sum(_w(e, fs) for e in l) for l in lns)) / 2)
    for i, l in enumerate(lns):
        yy = h * 72 - (i + 0.5) * step; x = x0
        for e in l:
            _draw(ax, e, x, yy, fs); x += _w(e, fs)
    return h


def side_key(fig, x, y, w, h):
    """The model legend as two columns in an empty corner (inches)."""
    return P.key_vertical(fig, (x / W, y / fig.get_figheight(), w / W, h / fig.get_figheight()), fs=FS["key"], cols=[[0], [1, 2]])


# ================================================================================================ main Fig. 1
def fig1_activity_information(day=5, var="u500"):
    meta, T = V.tables(); days = meta["days"]; j = days.index(day); rows = []
    FH = 4.3; fig = fig_in(FH)
    ax = ax_in(fig, 0.55, 0.98, 3.0, 3.0); xs, ys, xe_all, ye_all = [], [], [], []
    pd_ = per_date(); dI = pd_["inits"]
    for m in S.ORDER:
        px = [d[j] for d in pd_["tables"][m][f"SFI_{var}"]]; py = [d[j] for d in pd_["tables"][m][f"SII_{var}"]]
        dots_xy(ax, px, py, m); xe_all.append(px); ye_all.append(py)
        for dt_, a_, b_ in zip(dI, px, py):
            rows.append({"panel": "a_per_date", "model": m, "start_date": dt_[:8], "SFI": round(a_, 4), "SII": round(b_, 4)})
    for m in S.ORDER:
        t = T[f"{m}/m000"]; x, y = t[f"SFI_{var}"][j], t[f"SII_{var}"][j]
        xe, ye = np.array(t[f"SFI_{var}_ci"])[:, j], np.array(t[f"SII_{var}_ci"])[:, j]
        col = S.MODEL_STYLE[m]["color"]
        ax.plot(xe, [y, y], color=col, linewidth=0.7, alpha=0.5, zorder=2, solid_capstyle="butt")
        ax.plot([x, x], ye, color=col, linewidth=0.7, alpha=0.5, zorder=2, solid_capstyle="butt")
        ax.scatter([x], [y], **(P.sct(m, 30) | {"zorder": 4})); xs.append(x); ys.append(y); xe_all.append(xe); ye_all.append(ye)
        rows.append({"panel": "a", "model": m, "SFI": round(x, 4), "SFI_ci90_lo": round(xe[0], 4), "SFI_ci90_hi": round(xe[1], 4),
                     "SII": round(y, 4), "SII_ci90_lo": round(ye[0], 4), "SII_ci90_hi": round(ye[1], 4)})
    ax.set_xlim(*fit(xe_all + [xs], pad=0.04)); ax.set_ylim(*fit(ye_all + [ys], pad=0.04))
    ax.set_xlabel("Activity, SFI"); ax.set_ylabel("Information, SII")
    P.panel(ax, "a", f"{var.upper()}, day {day}")
    for r_, q in enumerate(("SFI", "SII")):                 # by lead, split by objective class so no panel carries more than 9 lines
        ser = {m: np.array(T[f"{m}/m000"][f"{q}_{var}"]) for m in S.ORDER}
        Y = np.array([ser[m] for m in S.ORDER])
        for m in S.ORDER:
            for d, v in zip(days, ser[m]):
                rows.append({"panel": "bcde"[2 * r_] + "/" + "bcde"[2 * r_ + 1], "model": m, "index": q, "day": d, "value": round(float(v), 4)})
        for c, (cname, ms_) in enumerate(CLASSES):
            ax = ax_in(fig, 4.12 + c * 1.55, 2.68 - r_ * 1.7, 1.43, 1.3)
            if q == "SII":
                ax.fill_between(days, Y.min(0), Y.max(0), color=BAND, zorder=0, linewidth=0)
            lines(ax, days, ser, list(ms_) + ["gfs"], ms=2.2)
            ax.set_ylim(-0.03, 1.03); lead(ax, days, label=r_ == 1); ax.set_xticks([1, 5, 10, 15])
            if r_ == 0:
                no_x(ax)
            if c == 0:
                ax.set_ylabel(q)
            else:
                no_y(ax)
            P.panel(ax, "bcde"[2 * r_ + c], ("Point-estimate", "Distributional")[c])
    key(fig, extra=[("patch", dict(facecolor=BAND), "Range of the 14 forecasts (SII)"), ("marker", dict(marker="o", s=5, color="#777777", alpha=0.6, linewidths=0), "Single start date")])
    save(fig, f"main_fig1_activity_information_day{day}", rows)


# ================================================================================================ main Fig. 2 / Supp. S1
def fig2_ratio_information(day=5, var="u500", stem=None):
    meta, T = V.tables(); j = meta["days"].index(day); rows = []
    Ea = np.array(json.load(open(A / "era5_spectra.json"))[var])[j]; l = np.arange(len(Ea)); sl = slice(1, 301)
    l_noise = int(np.argmax((Ea < 1e-4 * Ea[1:].max()) & (l > 1))) or 400
    floor = 0.004
    Rall = np.concatenate([V4._smooth_l(np.array(T[f"{m}/m000"][f"R_{var}"])[j])[sl] for m in S.ORDER])
    ylim = (0.003, 10 ** (np.log10(Rall.max()) + 0.08))
    FH = 4.4; fig = fig_in(FH)
    axes = grid(fig, 0.55, 0.42, 1.23, 0.98, 5, 3, 0.12, 0.42)
    RCOL, FCOL, NCOL = INK, "#8f8e88", "#d4d3cd"
    for k_, m in enumerate(S.ORDER + [None]):
        r_, c = divmod(k_, 5); ax = axes[k_]
        if m is None:
            ax.axis("off")
            h = [Line2D([0], [0], color=RCOL, linewidth=1.1), Line2D([0], [0], color=FCOL, linewidth=1.1), Patch(facecolor=NCOL),
                 Line2D([0], [0], color=AXC, linewidth=0.6)]
            lab = ["Activity R(ℓ)", "Information FI(ℓ)", "Non-informative\nactivity, R − FI", "ERA5, R = 1"]
            if l_noise < 300:
                h.append(Patch(facecolor="none", edgecolor=S.AXIS, hatch="////", linewidth=0.4)); lab.append(f"ERA5 energy < 10⁻⁴\nof its peak (ℓ ≥ {l_noise})")
            ax.legend(h, lab, loc="center left", fontsize=FS["key"], handlelength=1.8, borderaxespad=0.0, labelspacing=0.7, frameon=False)
            continue
        t = T[f"{m}/m000"]; R = np.array(t[f"R_{var}"])[j]; FI = np.array(t[f"FI_{var}"])[j]
        Rs, FIs = V4._smooth_l(R), V4._smooth_l(FI)
        FIp = np.where(FIs > floor, FIs, np.nan)
        ax.fill_between(l[sl], np.where(np.isfinite(FIp[sl]), FIp[sl], floor), Rs[sl], where=Rs[sl] > np.nan_to_num(FIp[sl], nan=floor),
                        color=NCOL, linewidth=0)
        ax.plot(l[sl], Rs[sl], color=RCOL, linewidth=1.0); ax.plot(l[sl], FIp[sl], color=FCOL, linewidth=1.0)
        ref_line(ax, 1.0)
        if l_noise < 300:
            ax.axvspan(l_noise, 300, facecolor="none", edgecolor=S.AXIS, hatch="////", linewidth=0, zorder=0)
        ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 300); ax.set_ylim(*ylim)
        logticks(ax, "y", [0.01, 0.1, 1] + ([10] if ylim[1] > 10 else []))
        bottom = r_ == 2 or (r_ == 1 and c == 4)
        ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"] if bottom else [])
        if bottom:
            ax.set_xlabel("Degree ℓ")
        if c:
            no_y(ax)
        else:
            ax.set_ylabel("Ratio to ERA5")
        ax.text(0.0, 1.1, "abcdefghijklmn"[k_], transform=ax.transAxes, fontsize=FS["letter"], weight="bold", va="center", ha="left")
        ax.scatter([0.135], [1.1], transform=ax.transAxes, clip_on=False, **P.sct(m, 15))
        ax.text(0.2, 1.1, S.NAME[m], transform=ax.transAxes, fontsize=FS["title"], va="center", ha="left")
        for kk in (2, 5, 10, 20, 50, 100, 150, 200, 300):
            rows.append({"model": m, "degree": kk, "R": round(float(R[kk]), 5), "FI": round(float(FI[kk]), 5)})
    save(fig, stem or f"main_fig2_ratio_information_{var}_day{day}", rows)


def supp_s1_ratio_information_z500():
    fig2_ratio_information(var="z500", stem="supp_s1_ratio_information_z500_day5")


# ================================================================================================ main Fig. 3
def fig3_skill():
    sk = json.load(open(A / "skill_daily.json")); days = np.array(sk["days"]); rows = []
    FH = 6.15; fig = fig_in(FH)
    pair(fig, 3.95, 1.85, days, lambda m: sk["rmse/z500/global"][m]["rel_gfs_pct"], "Z500 RMSE relative to GFS (%)", "ab",
         extra=(), ref=0.0, rows=rows, key="rmse_rel_gfs_pct", markevery=[0, 2, 4, 6, 9, 14], x0=0.6, w=3.05, gap=0.3)
    vars_ = [("z500", "Z500"), ("t850", "T850"), ("t2m", "T2M")]
    Hh = {v: {m: V3._horizon(sk[f"acc/{v}/nhx"][m]["mean"]) for m in S.ORDER} for v, _ in vars_}
    CI = {v: {m: [V3._horizon(np.array(sk[f"acc/{v}/nhx"][m]["ci"])[q]) for q in (0, 1)] for m in S.ORDER} for v, _ in vars_}
    order = sorted(S.ORDER, key=lambda m: Hh["z500"][m])
    pd_ = per_date()["tables"]; PT = {v: {m: pd_[m][f"acc06_{v}"] for m in S.ORDER} for v, _ in vars_}
    allv = [x for v, _ in vars_ for m in S.ORDER for x in CI[v][m] + [Hh[v][m]] + list(PT[v][m]) if np.isfinite(x)]
    xl = (np.floor(min(allv)) - 0.3, 15.4)
    for c, (v, lab) in enumerate(vars_):
        ax = ax_in(fig, 1.15 + c * 2.03, 0.95, 1.85, 2.2)
        strip(ax, order, [Hh[v][m] for m in order], ci=[CI[v][m] for m in order], names=c == 0, pts=[PT[v][m] for m in order], cens_at=15.0)
        ax.axvline(Hh[v]["gfs"], color=INK, linewidth=0.6, linestyle=(0, (2, 2)), zorder=1)
        ax.set_xlim(*xl); ax.set_xticks([t for t in (5, 7, 9, 11, 13, 15) if xl[0] <= t <= xl[1]])
        if c == 1:
            ax.set_xlabel("Lead time at which anomaly correlation falls to 0.6 (days)")
        P.panel(ax, "cde"[c], lab, x=-0.62 if c == 0 else 0.0)
        for m in order:
            rows.append({"panel": "cde"[c], "variable": v, "model": m, "acc06_horizon_days": round(Hh[v][m], 3),
                         "ci90_lo": round(CI[v][m][0], 3), "ci90_hi": round(CI[v][m][1], 3)})
            for dt_, x in zip(per_date()["inits"], PT[v][m]):
                rows.append({"panel": "cde"[c] + "_per_date", "variable": v, "model": m, "start_date": dt_[:8],
                             "acc06_horizon_days": round(x, 3) if np.isfinite(x) else "above 0.6 through day 15"})
    key(fig, extra=[("line", dict(color=INK, linewidth=0.6, linestyle=(0, (2, 2))), "GFS horizon"), ("marker", dict(marker="o", s=5, color="#777777", alpha=0.6, linewidths=0), "Single start date"),
                    ("marker", dict(edgecolors="#777777", **CENS), "Above 0.6 through day 15")])
    save(fig, "main_fig3_skill", rows)


# ================================================================================================ main Fig. 4
FLOOR = dict(color="#bdbcb6", linewidth=2.2, solid_capstyle="butt")


def fig4_energy():
    meta, T = V.tables(); days = meta["days"]; rows = []
    e = T["era5"]; floor = np.array(e["KE_climmean"]) / np.array(e["KE"])
    allv = [np.array(T[f"{m}/m000"]["KE_ratio_era5"]) for m in S.ORDER] + [floor, [1.0]]
    FH = 3.25; fig = fig_in(FH)
    pair(fig, 0.98, 1.95, days, lambda m: T[f"{m}/m000"]["KE_ratio_era5"], "500 hPa kinetic energy ÷ ERA5", "ab", ylim=fit(allv),
         ref=1.0, rows=rows, key="KE_ratio_era5", x0=0.55, w=1.9, gap=0.2, under=lambda ax: ax.plot(days, floor, zorder=1, **FLOOR))
    ax = ax_in(fig, 6.05, 0.98, 1.05, 1.95)
    order = sorted(S.ORDER, key=lambda m: T[f"{m}/m000"]["ASI"])
    vals = [T[f"{m}/m000"]["ASI"] for m in order]; ci = [T[f"{m}/m000"]["ASI_ci"] for m in order]
    pts = [per_date()["tables"][m]["ASI"] for m in order]
    strip(ax, order, vals, ci=ci, pts=pts); xl_ = fit([vals, ci, pts], pad=0.04); ax.set_xlim(min(xl_[0], -0.14), xl_[1])
    ax.set_xticks([0, 0.5, 1.0]); ax.set_xlabel("ASI")
    for m, v, c_ in zip(order, vals, ci):
        rows.append({"panel": "c", "model": m, "ASI": round(v, 4), "ci90_lo": round(c_[0], 4), "ci90_hi": round(c_[1], 4)})
    for m, p_ in zip(order, pts):
        for dt_, x in zip(per_date()["inits"], p_):
            rows.append({"panel": "c_per_date", "model": m, "start_date": dt_[:8], "ASI": round(x, 4)})
    P.panel(ax, "c", "Stability", x=-0.75)
    key(fig, extra=[("line", FLOOR, "Climatological-mean (regression) floor"), ("marker", dict(marker="o", s=5, color="#777777", alpha=0.6, linewidths=0), "Single start date")])
    save(fig, "main_fig4_energy", rows)


# ================================================================================================ main Fig. 5
OVER = "#eaf1fa"


def _bal(ax, xs, ys, models, xe=None, ye=None, pts=None):
    for i, m in enumerate(models):
        if pts is not None:
            dots_xy(ax, pts[i][0], pts[i][1], m)
        if xe is not None:
            col = S.MODEL_STYLE[m]["color"]
            ax.plot(xe[i], [ys[i]] * 2, color=col, linewidth=0.7, alpha=0.5, solid_capstyle="butt")
            ax.plot([xs[i]] * 2, ye[i], color=col, linewidth=0.7, alpha=0.5, solid_capstyle="butt")
        ax.scatter([xs[i]], [ys[i]], **(P.sct(m, 30) | {"zorder": 4}))
    ax.scatter([1.0], [1.0], marker="+", s=60, color=INK, linewidths=1.1, zorder=5)
    ax.set_xscale("log"); ax.set_yscale("log")
    px = [np.ravel([p_[0] for p_ in pts])] if pts is not None else []; py = [np.ravel([p_[1] for p_ in pts])] if pts is not None else []
    ax.set_xlim(*fit([xs, [1.0]] + ([np.ravel(xe)] if xe is not None else []) + px, log=True, pad=0.06))
    ax.set_ylim(*fit([ys, [1.0]] + ([np.ravel(ye)] if ye is not None else []) + py, log=True, pad=0.08))
    ax.axvspan(ax.get_xlim()[0], 1.0, color=OVER, zorder=0, linewidth=0)
    ax.axvline(1.0, color=AXC, linewidth=0.5, zorder=1); ax.axhline(1.0, color=AXC, linewidth=0.5, zorder=1)
    logticks(ax, "x"); logticks(ax, "y")


def fig5_balance(day=5):
    meta, T = V.tables(); days = meta["days"]; j = days.index(day); rows = []; ms = S.ORDER
    FH = 6.05; fig = fig_in(FH)
    dv = [T[f"{m}/m000"]["bal_divergence_rel_era5"][j] for m in ms]; gv = [T[f"{m}/m000"]["bal_geostrophy_rel_era5"][j] for m in ms]
    dci = [np.array(T[f"{m}/m000"]["bal_divergence_rel_era5_ci"])[:, j] for m in ms]; gci = [np.array(T[f"{m}/m000"]["bal_geostrophy_rel_era5_ci"])[:, j] for m in ms]
    pd_ = per_date(); dI = pd_["inits"]
    pa = [([d[j] for d in pd_["tables"][m]["div"]], [d[j] for d in pd_["tables"][m]["geo"]]) for m in ms]
    pb = [(pd_["tables"][m]["div120"], pd_["tables"][m]["tw120"]) for m in ms]
    ax = ax_in(fig, 0.6, 3.55, 2.85, 2.2); _bal(ax, dv, gv, ms, dci, gci, pts=pa)
    ax.set_xlabel("Divergence / vorticity ÷ ERA5"); ax.set_ylabel("Ageostrophic residual ÷ ERA5"); P.panel(ax, "a", f"Geostrophy, day {day}")
    tw = [T[f"{m}/m000"]["bal_snap_120_rel_era5"][2] for m in ms]; d120 = [T[f"{m}/m000"]["bal_snap_120_rel_era5"][1] for m in ms]
    ax = ax_in(fig, 4.25, 3.55, 2.85, 2.2); _bal(ax, d120, tw, ms, pts=pb)
    ax.set_xlabel("Divergence / vorticity ÷ ERA5"); ax.set_ylabel("Thermal-wind residual ÷ ERA5"); P.panel(ax, "b", "Thermal wind, day 5")
    for i, m in enumerate(ms):
        rows.append({"model": m, f"divergence_day{day}": round(dv[i], 4), "div_ci90": dci[i].round(4).tolist(), f"geostrophy_day{day}": round(gv[i], 4),
                     "geo_ci90": gci[i].round(4).tolist(), "divergence_120h": round(d120[i], 4), "thermal_wind_120h": round(tw[i], 4)})
        for q, dt_ in enumerate(dI):
            rows.append({"model": m, "start_date": dt_[:8], f"divergence_day{day}": round(pa[i][0][q], 4), f"geostrophy_day{day}": round(pa[i][1][q], 4),
                         "divergence_120h": round(pb[i][0][q], 4), "thermal_wind_120h": round(pb[i][1][q], 4)})
    pair(fig, 1.0, 1.75, days, lambda m: T[f"{m}/m000"]["bal_divergence_rel_era5"], "Divergence / vorticity ÷ ERA5", "cd", log=True, ref=1.0,
         rows=rows, key="divergence_rel_era5", x0=0.6, w=3.05, gap=0.3)
    key(fig, extra=[("marker", dict(marker="+", s=36, color=INK, linewidths=1.0), "ERA5"),
                    ("patch", dict(facecolor=OVER), "More balanced than ERA5"), ("marker", dict(marker="o", s=5, color="#777777", alpha=0.6, linewidths=0), "Single start date")])
    save(fig, f"main_fig5_balance_day{day}", rows)


# ================================================================================================ main Fig. 6 + Supp. S5
CONS = {  # pair classes are not models: neutral ink, one dash pattern each, named in the legend
    "point-point": dict(color=INK, linestyle="-", linewidth=1.3, name="Point ↔ point"),
    "point-dist": dict(color="#555555", linestyle=(0, (6, 1.6, 1.2, 1.6)), linewidth=1.0, name="Point ↔ distributional"),
    "dist-dist": dict(color="#555555", linestyle=(0, (3.2, 1.6)), linewidth=1.0, name="Distributional ↔ distributional"),
    "AI-GFS": dict(color=INK, linestyle=(0, (1, 1.3)), linewidth=1.3, name="AI ↔ GFS"),
    "AI-AI": dict(color=INK, linestyle=(0, (5, 1.2, 1, 1.2, 1, 1.2)), linewidth=1.0, name="AI ↔ AI"),
    "within-model (m000-m001)": dict(color="#a9a8a2", linestyle="-", linewidth=2.4, name="Two members of one model"),
}
LINE_KW = lambda k: {kk: v for kk, v in CONS[k].items() if kk != "name"}


def _classes(ax, r, days, rows, var):
    allv = []
    for lab in ("point-point", "point-dist", "dist-dist", "AI-GFS", "within-model (m000-m001)"):
        y = np.array(r[f"r_{lab}"]); ci = np.array(r[f"r_{lab}_ci"]); allv += [y, ci]
        ax.fill_between(days, ci[0], ci[1], color=CONS[lab]["color"], alpha=0.2 if lab.startswith("within") else 0.08, linewidth=0)
        ax.plot(days, y, solid_capstyle="butt", **LINE_KW(lab))
        for d, v, lo, hi in zip(days, y, ci[0], ci[1]):
            rows.append({"variable": var, "pair_class": lab, "day": int(d), "mean_error_correlation": round(float(v), 4),
                         "ci90_lo": round(float(lo), 4), "ci90_hi": round(float(hi), 4)})
    ax.set_ylim(*fit(allv, pad=0.06)); lead(ax, days)


def _partners(ax, var, r, days, rows):
    Mr, nd = V._pair_matrix(var, "global", 5); ix = {m: i for i, m in enumerate(S.ORDER)}; xs_, ys_ = [], []
    for m in S.ORDER:
        rp = np.mean([Mr[ix[m], ix[n]] for n in S.POINT if n != m]); rd = np.mean([Mr[ix[m], ix[n]] for n in S.DISTRIB if n != m])
        ax.scatter([rp], [rd], **(P.sct(m, 28) | {"zorder": 4})); xs_.append(rp); ys_.append(rd)
        rows.append({"panel": "partners", "variable": var, "model": m, "mean_r_with_point_models": round(float(rp), 4),
                     "mean_r_with_distributional_models": round(float(rd), 4)})
    nul = r["r_within-model (m000-m001)"][list(days).index(5)]
    ax.set_xlim(*fit([xs_, [nul]], pad=0.07)); ax.set_ylim(*fit([ys_, [nul]], pad=0.08))
    nk = {kk: v for kk, v in LINE_KW("within-model (m000-m001)").items() if kk != "linestyle"}
    ax.axvline(nul, zorder=1, **nk); ax.axhline(nul, zorder=1, **nk)
    lo = max(ax.get_xlim()[0], ax.get_ylim()[0]); hi = min(ax.get_xlim()[1], ax.get_ylim()[1])
    ax.plot([lo, hi], [lo, hi], color=AXC, linewidth=0.5, linestyle=(0, (2, 2)), zorder=1)
    ax.set_xlabel("Error correlation with point-estimate models"); ax.set_ylabel("Error correlation with distributional models")


def _class_key(fig, y, labs):
    key(fig, y=y, models=[], rows=[["ref"]], extra=[("line", LINE_KW(k), CONS[k]["name"]) for k in labs])


WITHIN = "within-model (m000-m001)"
BUDGET = {"shared": dict(facecolor="#55544f"), "own": dict(facecolor="#a9a8a2"), "noise": dict(facecolor="#e4e3dd")}
BUDGET_NAME = {"shared": "Shared with the other AI models", "own": "The model's own systematic error", "noise": "Member noise"}


def _shared_energy(ax, r, days, rows, var):
    """Shared error energy of each pair class relative to that of two members of one model (shared_error.py): the error two
    forecasts share, in the variable's units squared, which noise does not dilute."""
    allv = [[1.0]]
    for lab in ("point-point", "point-dist", "dist-dist", "AI-GFS"):
        y = np.array(r[f"rel_within_{lab}"]); ci = np.array(r[f"rel_within_{lab}_ci"]); allv += [y, ci]
        ax.fill_between(days, ci[0], ci[1], color=CONS[lab]["color"], alpha=0.08, linewidth=0)
        ax.plot(days, y, solid_capstyle="butt", **LINE_KW(lab))
        for d, v, lo, hi, c in zip(days, y, ci[0], ci[1], r[f"cov_{lab}"]):
            rows.append({"panel": "b", "variable": var, "pair_class": lab, "day": int(d), "shared_error_energy": round(float(c), 4),
                         "relative_to_two_members": round(float(v), 4), "ci90_lo": round(float(lo), 4), "ci90_hi": round(float(hi), 4)})
    for d, c in zip(days, r[f"cov_{WITHIN}"]):
        rows.append({"panel": "b", "variable": var, "pair_class": WITHIN, "day": int(d), "shared_error_energy": round(float(c), 4), "relative_to_two_members": 1.0})
    ax.axhline(1.0, zorder=1, **LINE_KW(WITHIN))
    ax.set_ylim(*fit(allv, pad=0.06)); lead(ax, days)


def _error_budget(ax, r, rows, var, day=5):
    """Each forecast's error energy split into what it shares with the other AI models, the rest of its deterministic error
    (for a stochastic model the part its two members share) and, for members, sampling noise (shared_error.py)."""
    pf = r["per_forecast"][str(day)]; order = S.ORDER; tot = []
    for k, m in enumerate(order):
        b = pf[m]; parts = [("shared", b["shared_with_ai"]), ("own", b["own_systematic"] if "own_systematic" in b else b["specific"]), ("noise", b.get("member_noise", 0.0))]
        left = 0.0
        for name, v in parts:
            if v > 0:
                ax.barh([k], [v], left=left, height=0.66, edgecolor="white", linewidth=0.6, **BUDGET[name])
            left += max(v, 0.0)
        tot.append(left)
        rows.append({"panel": "d", "variable": var, "model": m, "day": day, "error_energy": round(b["error_energy"], 4), "shared_with_ai_models": round(parts[0][1], 4),
                     "own_error": round(parts[1][1], 4), "member_noise": round(parts[2][1], 4), "n_dates": b.get("n_dates", "")})
    ax.set_yticks(range(len(order))); ax.set_yticklabels([S.NAME[m] for m in order]); ytick_id(ax, order)
    ax.set_ylim(len(order) - 0.35, -0.6); ax.spines["left"].set_visible(False); ax.set_xlim(0, max(tot) * 1.03)


DATE_KW = dict(color="#8f8e88", linewidth=0.4, alpha=0.5, solid_capstyle="round", zorder=1)       # one start date
PAIR_SHORT = {"point-point": "Point ↔ point", "point-dist": "Point ↔ distrib.", "dist-dist": "Distrib. ↔ distrib.", "AI-GFS": "AI ↔ GFS"}


def _pair_panels(fig, y0, h, classes, dates, pooled, ci, days, ylabel, letter, title, ref, xlabel=True):
    """One small panel per pair class on a shared y-axis: every start date as a thin grey line, the 90% interval as a band
    and the pooled curve on top (on a white outline, so that it stays legible over the single dates); the reference (two
    members of one model) is repeated in every panel as the thick grey line. With one panel per class the thirty lines
    of one class do not hide another class."""
    x0, w, gap = 0.6, 1.49, 0.18
    allv = [np.asarray(x[c], float) for x in (pooled, ci, dates) for c in classes] + [np.atleast_1d(np.asarray(ref, float))]
    yl = fit(allv, pad=0.03); axes = []
    for k, c in enumerate(classes):
        ax = ax_in(fig, x0 + k * (w + gap), y0, w, h); kw = LINE_KW(c); axes.append(ax); lw = max(kw["linewidth"], 1.2)
        for y in dates[c]:
            ax.plot(days, np.asarray(y, float), **DATE_KW)
        lo, hi = np.asarray(ci[c], float); ax.fill_between(days, lo, hi, color=kw["color"], alpha=0.25, linewidth=0, zorder=2)
        if np.ndim(ref):
            ax.plot(days, ref, solid_capstyle="butt", zorder=2.5, **LINE_KW(WITHIN))
        else:
            ax.axhline(ref, zorder=2.5, **LINE_KW(WITHIN))
        ax.plot(days, pooled[c], color="white", linewidth=lw + 1.6, solid_capstyle="butt", zorder=2.8)
        ax.plot(days, pooled[c], solid_capstyle="butt", zorder=3, **(kw | {"linewidth": lw}))
        ax.set_ylim(*yl); lead(ax, days, label=xlabel); ax.set_xticks([1, 5, 10, 15])
        if k:
            no_y(ax)
        else:
            ax.set_ylabel(ylabel)
        ax.annotate(PAIR_SHORT[c], (0.5, 1.0), xycoords="axes fraction", xytext=(0, 3.0), textcoords="offset points", fontsize=FS["title"],
                    ha="center", va="bottom", annotation_clip=False)
    P.panel(axes[0], letter, title, pad=14.5)
    return axes


def fig6_consensus(var="z500"):
    """a: error correlation by pair class; b: the same pairs measured as shared error energy, relative to two members of one
    model; c: that ratio per spherical-harmonic degree at day 5; d: the error budget of every forecast. In a and b every
    start date is drawn behind the pooled curve and its interval (journal display-item policy), one pair class per panel."""
    Cc = json.load(open(A / "consensus_tables.json")); days = np.array(Cc["days"]); r = Cc[f"{var}/global"]; rows = []
    SE = json.load(open(A.parent / "aggregate_b" / "shared_error.json")); se = SE[f"{var}/global"]
    if "per_date_rel_within" not in se or "inits" not in SE:
        raise KeyError("shared_error.json holds no values for single start dates: build the shared-error table again (shared_error.py; `wxfidelity aggregate shared-error`)")
    PDc = per_date()["consensus"]
    if PDc["inits"] != SE["inits"]:
        raise ValueError("per_date_tables.json and shared_error.json list different start dates; build both tables again")
    labs = ["point-point", "point-dist", "dist-dist", "AI-GFS"]; inits = [i[:8] for i in SE["inits"]]
    FH = 6.4; fig = fig_in(FH); PH = 1.12            # low enough for the figure and its legend to share a page
    # ---- a: error correlation, every start date behind the pooled curve
    for lab in labs + [WITHIN]:
        y = np.array(r[f"r_{lab}"]); ci = np.array(r[f"r_{lab}_ci"])
        for d, v, lo, hi in zip(days, y, ci[0], ci[1]):
            rows.append({"variable": var, "pair_class": lab, "day": int(d), "mean_error_correlation": round(float(v), 4),
                         "ci90_lo": round(float(lo), 4), "ci90_hi": round(float(hi), 4)})
    _pair_panels(fig, 4.88, PH, labs, PDc[var], {c: r[f"r_{c}"] for c in labs}, {c: r[f"r_{c}_ci"] for c in labs}, days,
                 "Mean pairwise\nerror correlation", "a", f"Error correlation by pair class, {var.upper()}", np.array(r[f"r_{WITHIN}"]), xlabel=False)
    # ---- b: shared error energy relative to two members of one model
    for lab in labs:
        y = np.array(se[f"rel_within_{lab}"]); ci = np.array(se[f"rel_within_{lab}_ci"])
        for d, v, lo, hi, c in zip(days, y, ci[0], ci[1], se[f"cov_{lab}"]):
            rows.append({"panel": "b", "variable": var, "pair_class": lab, "day": int(d), "shared_error_energy": round(float(c), 4),
                         "relative_to_two_members": round(float(v), 4), "ci90_lo": round(float(lo), 4), "ci90_hi": round(float(hi), 4)})
    for d, c in zip(days, se[f"cov_{WITHIN}"]):
        rows.append({"panel": "b", "variable": var, "pair_class": WITHIN, "day": int(d), "shared_error_energy": round(float(c), 4), "relative_to_two_members": 1.0})
    _pair_panels(fig, 3.13, PH, labs, se["per_date_rel_within"], {c: se[f"rel_within_{c}"] for c in labs}, {c: se[f"rel_within_{c}_ci"] for c in labs}, days,
                 "Shared error ÷\ntwo members of one model", "b", "Shared error energy by pair class", 1.0)
    key(fig, y=2.58, models=[], rows=[["ref"]], extra=[("line", {k: v for k, v in DATE_KW.items() if k != "zorder"}, "Single start date"),
                                                        ("line", dict(color=INK, linewidth=1.2), "Pooled over the 30 start dates"),
                                                        ("patch", dict(facecolor="#c9c9c9"), "90% interval"),
                                                        ("line", LINE_KW(WITHIN), CONS[WITHIN]["name"])])
    # ---- the single start dates that are drawn, for the source data
    for pan, src, col in (("a_per_date", PDc[var], "mean_error_correlation"), ("b_per_date", se["per_date_rel_within"], "relative_to_two_members")):
        for c in labs:
            for q, y in enumerate(src[c]):
                for d, v in zip(days, np.asarray(y, float)):
                    if np.isfinite(v):
                        rows.append({"panel": pan, "variable": var, "pair_class": c, "start_date": inits[q], "day": int(d), col: round(float(v), 4)})
    # ---- c: per degree at day 5
    ax = ax_in(fig, 0.6, 0.78, 2.95, 1.45); X = SE[f"xspec/{var}"]; t = X["days"].index(5); l = np.arange(1, 201); allv = [[1.0]]
    wth = np.array(X[f"cov_{WITHIN}"])[t]
    def band_ratio(c):                              # ratio of sums over degrees l/1.2 .. 1.2 l: smooth, and a ratio of means like every other score
        return np.array([c[max(1, int(np.floor(k / 1.2))):int(np.ceil(k * 1.2)) + 1].sum() / wth[max(1, int(np.floor(k / 1.2))):int(np.ceil(k * 1.2)) + 1].sum() for k in l])
    for lab in ("point-point", "dist-dist", "AI-GFS"):
        y = band_ratio(np.array(X[f"cov_{lab}"])[t]); allv.append(y); ax.plot(l, y, **LINE_KW(lab))
        for k in (2, 5, 10, 20, 30, 60, 100, 150, 200):
            rows.append({"panel": "c", "pair_class": lab, "degree": k, "shared_error_relative_to_two_members": round(float(y[k - 1]), 4)})
    ax.axhline(1.0, zorder=1, **LINE_KW(WITHIN))
    ax.set_xscale("log"); ax.set_xlim(1, 200); ax.set_ylim(*fit(allv, pad=0.06)); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("Spherical-harmonic degree ℓ"); ax.set_ylabel("Shared error ÷\ntwo members of one model"); P.panel(ax, "c", "Scale-resolved, day 5")
    ax = ax_in(fig, 4.95, 0.78, 2.15, 1.45); _error_budget(ax, se, rows, var)
    ax.set_xlabel(f"{var.upper()} error energy ({V.VAR_UNIT[var]}²)"); P.panel(ax, "d", "Error budget, day 5", x=-0.42)
    key(fig, models=[], rows=[["ref"], ["x0"]], extra=[("line", LINE_KW(k), CONS[k]["name"]) for k in ("point-point", "dist-dist", "AI-GFS")],
        extra_rows=[[("patch", BUDGET[k], BUDGET_NAME[k]) for k in ("shared", "own", "noise")]])
    save(fig, f"main_fig6_consensus_{var}", rows)


def supp_s19_consensus_dates():
    """Every start date behind the shared-error curves of Fig. 6a and Supp. Fig. S5 (journal display-item policy): for each pair
    class and variable, the 30 single-date mean error correlations as thin lines, with the summary curve on top."""
    Cc = json.load(open(A / "consensus_tables.json")); days = np.array(Cc["days"]); PDc = per_date()["consensus"]; rows = []
    labs = ["point-point", "point-dist", "dist-dist", "AI-GFS", "within-model (m000-m001)"]
    short = {"point-point": "Point ↔ point", "point-dist": "Point ↔ distrib.", "dist-dist": "Distrib. ↔ distrib.", "AI-GFS": "AI ↔ GFS",
             "within-model (m000-m001)": "Two members, one model"}
    vars_ = [("z500", "Z500"), ("t850", "T850"), ("t2m", "T2M")]
    FH = 5.25; fig = fig_in(FH); W5, H5 = 1.22, 1.1
    for r_, (v, vl) in enumerate(vars_):
        Y = {c: np.array(PDc[v][c]) for c in labs}; yl = fit(list(Y.values()), pad=0.03)
        for c_, c in enumerate(labs):
            ax = ax_in(fig, 0.62 + c_ * (W5 + 0.1), 0.98 + (2 - r_) * (H5 + 0.32), W5, H5)
            kw = LINE_KW(c); col = kw["color"]
            for q, y in enumerate(Y[c]):
                ax.plot(days, y, color=col, linewidth=0.4, alpha=0.28, solid_capstyle="round", zorder=1)
                for d_, x in zip(days, y):
                    rows.append({"variable": v, "pair_class": c, "start_date": PDc["inits"][q][:8], "day": int(d_), "mean_error_correlation": round(float(x), 4)})
            ax.plot(days, Cc[f"{v}/global"][f"r_{c}"], zorder=3, **(kw | {"linewidth": max(kw["linewidth"], 1.2)}))
            ax.set_ylim(*yl); lead(ax, days, label=r_ == 2); ax.set_xticks([1, 5, 10, 15])
            if r_ < 2:
                no_x(ax)
            if c_:
                no_y(ax)
            else:
                ax.set_ylabel(f"{vl}\nerror correlation")
            if r_ == 0:
                P.panel(ax, "abcde"[c_], short[c])
    key(fig, models=[], rows=[["ref"]], extra=[("line", dict(color="#777777", linewidth=0.5, alpha=0.5), "Single start date"),
                                               ("line", dict(color=INK, linewidth=1.2), "Pooled over the 30 dates (as Fig. 6a)")])
    save(fig, "supp_s19_consensus_dates", rows)


def supp_s5_consensus_t():
    Cc = json.load(open(A / "consensus_tables.json")); days = np.array(Cc["days"]); rows = []
    FH = 5.85; fig = fig_in(FH)
    for r_, var in enumerate(("t850", "t2m")):
        r = Cc[f"{var}/global"]; y0 = 3.35 - r_ * 2.45
        ax = ax_in(fig, 0.6, y0, 2.95, 1.8); _classes(ax, r, days, rows, var); ax.set_ylabel("Mean pairwise error correlation")
        if r_ == 0:
            no_x(ax)
        P.panel(ax, "ac"[r_], f"Shared error by pair class, {var.upper()}")
        ax = ax_in(fig, 4.25, y0, 2.85, 1.8); _partners(ax, var, r, days, rows); P.panel(ax, "bd"[r_], f"Error partners, {var.upper()}, day 5")
    _class_key(fig, FH - 0.28, ["point-point", "point-dist", "dist-dist", "AI-GFS", "within-model (m000-m001)"])
    key(fig)
    save(fig, "supp_s5_consensus_t850_t2m", rows)


# ================================================================================================ main Fig. 7
def fig7_tails():
    E = json.load(open(A / "event_tables.json")); T = E["tables"]; days = np.array(E["meta"]["days"]); rows = []
    FH = 6.75; fig = fig_in(FH)
    ax = ax_in(fig, 0.6, 4.6, 1.85, 1.85); xa, ya = [], []
    for m in S.ORDER:
        t = T[f"{m}/m000"]
        for sign in ("warm", "cold"):
            k = f"t2m_{sign}_all_regions"; x, y = np.array(t[f"{k}_alpha_obs"]), np.array(t[f"{k}_alpha_binned"])
            ax.scatter(x, y, **P.sct(m, 9)); xa.append(x); ya.append(y)
            for d, a_, b_ in zip(days, x, y):
                rows.append({"panel": "a", "model": m, "sign": sign, "day": int(d), "alpha_1_minus_FI": round(float(a_), 4), "alpha_binned": round(float(b_), 4)})
    lim = fit(xa + ya, pad=0.04); ax.plot(lim, lim, color=AXC, linewidth=0.6, zorder=1); ax.set_xlim(lim); ax.set_ylim(lim); ax.set_aspect("equal")
    ax.set_xlabel("1 − FI on the observed tail"); ax.set_ylabel("Binned attenuation α")
    P.panel(ax, "a", "α = 1 − FI")
    kax = side_key(fig, 3.4, 4.6, 3.7, 1.85)
    gv = A.parent / "aggregate_b" / "gfs_verification.json"          # GFS against its own analysis (scripts/gfs_own_analysis.py), when present
    OWN = json.load(open(gv))["variants"]["own_debiased"] if gv.exists() else None
    own_kw = dict(GFS_OWN) | {"markersize": 2.2}
    if OWN is not None:                                              # its entry under GFS in the second column of the key
        step = min(FS["key"] * 1.5, 1.85 * 72 / 9.0); x0 = 3.7 * 72 / 2; y = 9.0 * step
        kax.add_line(Line2D([x0 + 3, x0 + 19], [y, y], **{k: v for k, v in GFS_OWN.items() if not k.startswith("marker")}))
        kax.add_line(Line2D([x0 + 11], [y], linestyle="none", **{k: v for k, v in GFS_OWN.items() if k.startswith("marker")}))
        kax.text(x0 + 23, y, "GFS, against its own analysis", fontsize=FS["key"], va="center", ha="left", color=INK)
    BT = json.load(open(A.parent / "aggregate_b" / "beta_tables.json"))["tables"]      # forecast-selected tail calibration (events_b)
    for r_, (key_, ylab) in enumerate((("alpha_obs", "Attenuation α"), ("beta", "Tail calibration β"))):
        if key_ == "beta":
            Y = {(sign, m): np.array(BT[m][f"t2m_{sign}_beta_fc"]) for sign in ("warm", "cold") for m in S.ORDER}
        else:
            Y = {(sign, m): np.array(T[f"{m}/m000"][f"t2m_{sign}_all_regions_{key_}"]) for sign in ("warm", "cold") for m in S.ORDER}
        YO = {}
        if OWN is not None:
            YO = {sign: np.array(OWN[f"t2m_{sign}_beta_fc"] if key_ == "beta" else OWN[f"t2m_{sign}_all_regions_alpha_obs"]) for sign in ("warm", "cold")}
        yl = fit(list(Y.values()) + list(YO.values()), pad=0.04, include=[1.0] if key_ == "beta" else [])
        for c, (sign, (cname, ms_)) in enumerate([(sg, cl) for sg in ("warm", "cold") for cl in CLASSES]):
            ax = ax_in(fig, 0.6 + c * 1.6 + (0.18 if c >= 2 else 0.0), 2.45 - r_ * 1.9, 1.45, 1.45)
            if key_ == "beta":
                ref_line(ax, 1.0)
            for m in list(ms_) + ["gfs"]:
                ax.plot(days, Y[(sign, m)], **P.mst(m, 2.2))
            if YO:
                ax.plot(days, YO[sign], zorder=3, **own_kw)
            if c % 2 == 0:
                for m in S.ORDER:
                    for d, v in zip(days, Y[(sign, m)]):
                        rows.append({"panel": f"{key_}_{sign}", "model": m, "day": int(d), key_: round(float(v), 4)})
                if YO:
                    for d, v in zip(days, YO[sign]):
                        rows.append({"panel": f"{key_}_{sign}", "model": "gfs, against its own analysis", "day": int(d), key_: round(float(v), 4)})
            ax.set_ylim(*yl); ax.set_xlim(0.6, 10.4); ax.set_xticks([1, 4, 7, 10])
            if r_ == 0:
                no_x(ax)
            else:
                ax.set_xlabel("Lead time (days)")
            if c == 0:
                ax.set_ylabel(ylab)
            else:
                no_y(ax)
            P.panel(ax, "bcdefghi"[4 * r_ + c], f"{sign.capitalize()}, {('point-estimate', 'distributional')[c % 2]}")
    save(fig, "main_fig7_tails", rows)


# ================================================================================================ main Fig. 8: decision triptych
def fig8_triptych(day=5):
    """Decision triptych, v5: columns read intent (a) -> levers (b, c) -> verdict (d, e); bottom row checks the three reference
    recipes (f-h). No step headers or in-panel legends: every symbol is in the shared legend, the explanation is in the caption."""
    from matplotlib.patches import PathPatch, Polygon
    from matplotlib.path import Path as MPath
    INTENT, RADAR_AXES, AX_LAB = V.INTENT, V.RADAR_AXES, V.AX_LAB
    H = {r["model"]: r for r in json.load(open(A / "hmas_tables.json"))[str(day)]["rows"]}
    SP = json.load(open(A / f"sfs_pareto_day{day}_u500_monotone.json"))
    C = SP["ceilings"]; c5 = C[str(day)]["mean"]; lo5, hi5 = C[str(day)]["range_over_ensembles"]; i1 = C["1"]["mean"]["info_nats"]
    models = list(S.ORDER); rows = []; n = len(RADAR_AXES)
    score = {k: {m: float(np.mean([H[m][a] for a in v["axes"]])) for m in models} for k, v in INTENT.items()}
    rank = {k: {m: 1 + sum(score[k][o] > score[k][m] + 1e-12 for o in models) for m in models} for k in INTENT}
    RANGE_C, OTHER_C = "#dddcd6", "#8f8e88"
    FRONT_KW = dict(color=INK, linewidth=0.8); CEIL_KW = dict(color=OTHER_C, linewidth=0.8, linestyle=(0, (2, 2)))
    FH = 5.62; fig = fig_in(FH)
    # ---------------------------------------------------------------- a: seven-axis profile with intent arcs
    ax = ax_in(fig, 0.02, 2.9, 2.45, 2.45); ax.set_aspect("equal"); ax.axis("off")
    th = np.pi / 2 - 2 * np.pi * np.arange(n) / n; RA = 1.08; d = 0.44 * 2 * np.pi / n
    xy = lambda r, t: (r * np.cos(t), r * np.sin(t))
    for k_int, v in INTENT.items():
        ks = [RADAR_AXES.index(a) for a in v["axes"]]; tt = np.linspace(th[ks[0]] + d, th[ks[-1]] - d, 80)
        ax.add_patch(Polygon(np.c_[np.r_[0, np.cos(tt)], np.r_[0, np.sin(tt)]], closed=True, facecolor=v["color"], alpha=0.07, edgecolor="none"))
        ax.plot(RA * np.cos(tt), RA * np.sin(tt), color=v["color"], linewidth=2.6, solid_capstyle="butt")
    for r in (0.5, 1.0):
        px, py = xy(r, np.r_[th, th[0]]); ax.plot(px, py, color=GUIDE, linewidth=0.6, zorder=1)
    for t in th:
        ax.plot([0, np.cos(t)], [0, np.sin(t)], color=GUIDE, linewidth=0.6, zorder=1)
    lo = np.array([min(H[m][a] for m in models) for a in RADAR_AXES]); hi = np.array([max(H[m][a] for m in models) for a in RADAR_AXES])
    ox, oy = xy(hi, th); ix, iy = xy(lo, th)
    verts = np.r_[np.c_[ox, oy], [[ox[0], oy[0]]], np.c_[ix[::-1], iy[::-1]], [[ix[-1], iy[-1]]]]
    codes = [MPath.MOVETO] + [MPath.LINETO] * (n - 1) + [MPath.CLOSEPOLY] + [MPath.MOVETO] + [MPath.LINETO] * (n - 1) + [MPath.CLOSEPOLY]
    ax.add_patch(PathPatch(MPath(verts, codes), facecolor=RANGE_C, edgecolor="none", alpha=0.8, zorder=2))
    for k_int, v in INTENT.items():
        m = v["recipe"]; r_ = np.array([H[m][a] for a in RADAR_AXES]); px, py = xy(r_, th)
        ax.plot(np.r_[px, px[0]], np.r_[py, py[0]], zorder=4, **P.mst(m, 2.8))
        for a, val in zip(RADAR_AXES, r_):
            rows.append({"panel": "a", "item": "recipe_profile", "model": m, "axis": a, "value": round(float(val), 4)})
    for k, a in enumerate(RADAR_AXES):
        t = th[k]; c, s_ = np.cos(t), np.sin(t)
        ha = "center" if abs(c) < 0.3 else ("left" if c > 0 else "right"); va = "bottom" if s_ > 0.5 else ("top" if s_ < -0.5 else "center")
        ax.text(1.24 * c, 1.24 * s_, AX_LAB[a], fontsize=FS["label"], ha=ha, va=va)
        rows.append({"panel": "a", "item": "range_14_forecasts", "axis": a, "min": round(float(lo[k]), 4), "max": round(float(hi[k]), 4)})
    ax.set_xlim(-1.5, 1.5); ax.set_ylim(-1.5, 1.5)
    P.panel(ax, "a", f"Intent: seven axes, day {day}", y=1.0, pad=0, x=0.02)
    # ---------------------------------------------------------------- b: levers (tiles; dark = the pick)
    x0b, wb_, hb_ = 2.62, 2.3, 1.45
    ax = ax_in(fig, x0b, 3.95, wb_, hb_); ax.axis("off"); Wp, Hp = wb_ * 72, hb_ * 72; ax.set_xlim(0, Wp); ax.set_ylim(Hp, 0)
    levers = [("Loss", [("MSE", 0), ("MAE", 0), ("NLL", 0), ("CRPS (sp+spec)", 1), ("afCRPS", 0), ("score matching", 0)]),
              ("Data", [("ERA5", 1), ("ERA5 + oper.", 0), ("+ synthetic", 0)]),
              ("Training", [("single-step", 0), ("short rollout", 1), ("long rollout", 0)]),
              ("Architecture", [("ViT", 0), ("GNN", 0), ("SFNO", 1), ("hybrid GNN-T", 0), ("DiT", 0)])]
    fs_t = FS["key"]; th_ = 10.5; row_h = 13.0; pad_t = 3.0; gap_t = 2.2; y = 2.0
    x_t0 = max(V4._tw(nm, fs_t) for nm, _ in levers) + 6.0
    for name, opts in levers:
        y_start = y; xx = x_t0
        for o, pick in opts:
            w_ = V4._tw(o, fs_t, bool(pick)) + 2 * pad_t
            if xx + w_ > Wp - 0.5:
                y += row_h; xx = x_t0
            ax.add_patch(Rectangle((xx, y), w_, th_, facecolor=INK if pick else "#f4f4f1", edgecolor=INK if pick else "#cfcec8", linewidth=0.5))
            ax.text(xx + w_ / 2, y + th_ / 2 + 0.3, o, fontsize=fs_t, ha="center", va="center", color="white" if pick else "#444444",
                    weight="bold" if pick else "normal")
            xx += w_ + gap_t
        ax.text(0, (y_start + y + th_) / 2, name, fontsize=fs_t, ha="left", va="center", color=INK)
        y += row_h + 3.0
    P.panel(ax, "b", "Levers", y=1.0, pad=1.5)
    # ---------------------------------------------------------------- c: change when only the objective changes
    pairs = [("aifs", "aifsens"), ("aurora15", "aurora15ens"), ("sfno", "fcn3"), ("atlas", "atlascrps")]
    ax = ax_in(fig, x0b + 0.36, 2.78, wb_ - 0.38, 0.82)
    M = np.round(np.array([[H[p1][a] - H[p0][a] for a in RADAR_AXES] for p0, p1 in pairs]), 2) + 0.0
    for k, a in enumerate(RADAR_AXES):
        col = next(v["color"] for v in INTENT.values() if a in v["axes"])
        ax.axvspan(k - 0.46, k + 0.46, color=col, alpha=0.07, linewidth=0, zorder=0)
        for q, (p0, p1) in enumerate(pairs):
            xk = k + (q - 1.5) * 0.2; d_ = M[q, k]
            ax.plot([xk, xk], [0, d_], color=S.MODEL_STYLE[p1]["color"], linewidth=1.0, solid_capstyle="butt", zorder=2)
            ax.scatter([xk], [d_], **(P.sct(p1, 9) | {"zorder": 3}))
    ref_line(ax, 0.0)
    ax.set_xticks(range(n)); ax.set_xticklabels([AX_LAB[a] for a in RADAR_AXES]); ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(*fit([M.ravel(), [0]], pad=0.08)); ax.tick_params(axis="x", length=0); ax.set_ylabel("Δ score")
    for (p0, p1), row in zip(pairs, M):
        for a, dv in zip(RADAR_AXES, row):
            rows.append({"panel": "c", "pair": f"{p0}->{p1}", "axis": a, "delta": float(dv)})
    P.panel(ax, "c", "Change within matched pairs", x=-0.16)
    # ---------------------------------------------------------------- d: feasibility from P-hat, as a dot plot
    # headline (median P-hat) as a large marker, filled = point-estimate optimum, hollow = distributional optimum; the value from
    # each of the five ensembles' own P-hat as small dots in that ensemble's colour (no bars: journal display-item policy)
    from .. import sfs as SPm
    Ens = json.load(open(A / "ensemble_tables.json"))["tables"]; Ea_ = np.array(json.load(open(A / "era5_spectra.json"))["u500"])
    dys = V.tables()[0]["days"]; k5_, k1_ = dys.index(day), dys.index(1); per_e = {}
    for e in Ens:
        Pe = np.array(Ens[e]["P_hat_u500"]); ce = SPm.ceilings(Pe[k5_], Ea_[k5_]); inf = ce["info_nats"] / SPm.ceilings(Pe[k1_], Ea_[k1_])["info_nats"]
        per_e[e] = {"SFI": (ce["SFI_point"], 1.0), "SII": (ce["SII"], ce["SII"]), "Information": (inf, inf),
                    "SFS": ((ce["SFI_point"] + ce["SII"] + inf) / 3, (1.0 + ce["SII"] + inf) / 3)}
    bars = [("SFI", c5["SFI_point"], 1.0), ("SII", c5["SII"], c5["SII"]), ("Information", c5["info_rel_day1"], c5["info_rel_day1"]),
            ("SFS", c5["SFS_point"], c5["SFS_distributional"])]
    ax = ax_in(fig, 5.72, 4.05, 1.38, 1.3)
    for k in range(len(bars)):
        ax.axhline(k, color=GUIDE, linewidth=0.5, zorder=0)
    for k, (lab_, pt, ds) in enumerate(bars):
        for q, (v, fill) in enumerate(((pt, True), (ds, False))):
            yk = k + (q - 0.5) * 0.36
            ax.scatter([v], [yk], s=22, marker="o", facecolors=INK if fill else "white", edgecolors=INK, linewidths=0.8, zorder=3)
            for e in Ens:                                 # ticks taller than the marker, drawn on top, so agreeing values stay visible
                ax.scatter([per_e[e][lab_][q]], [yk], marker="|", s=55, linewidths=0.9, color=S.MODEL_STYLE[e]["color"], zorder=4)
            rows.append({"panel": "d", "term": lab_, "objective": "point" if fill else "distributional", "value_median_P": round(float(v), 4),
                         **{f"value_{e}": round(float(per_e[e][lab_][q]), 4) for e in Ens}})
    ax.set_yticks(range(len(bars))); ax.set_yticklabels([b_[0] for b_ in bars]); ax.set_ylim(len(bars) - 0.4, -0.6)
    ax.get_yticklabels()[-1].set_weight("bold"); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlim(0, 1.0); ax.set_xticks([0, 0.5, 1.0])
    P.panel(ax, "d", "Reference values from P̂", x=-0.62)
    # ---------------------------------------------------------------- e: observed (SFI, PCS) front
    ax = ax_in(fig, 5.72, 2.78, 1.38, 0.82)
    fr = sorted(SP["pareto_front_SFI_PCS"], key=lambda m: H[m]["SFI"])
    fx = [H[m]["SFI"] for m in fr]; fy = [H[m]["PCS"] for m in fr]
    sxs, sys_ = [fx[0]], [fy[0]]
    for a_, b_ in zip(fx[1:], fy[1:]):
        sxs += [a_, a_]; sys_ += [sys_[-1], b_]
    xl = fit([[H[m]["SFI"] for m in models], [c5["SFI_point"]]], pad=0.05); yl = fit([[H[m]["PCS"] for m in models]], pad=0.08)
    ax.plot([xl[0]] + sxs + [sxs[-1]], [sys_[0]] + sys_ + [yl[0]], zorder=2, **FRONT_KW)
    ax.axvline(c5["SFI_point"], zorder=1, **CEIL_KW)
    for m in models:
        ax.scatter([H[m]["SFI"]], [H[m]["PCS"]], **(P.sct(m, 13) | {"zorder": 4}))
        rows.append({"panel": "e", "item": "SFI_PCS", "model": m, "SFI": round(H[m]["SFI"], 4), "PCS": round(H[m]["PCS"], 4),
                     "on_SFI_PCS_front": m in fr, "P_nondominated_SFI_PCS": SP["pareto_probability_SFI_PCS"][m]})
    ax.set_xlim(*xl); ax.set_ylim(*yl); ax.set_xticks([0.4, 0.6, 0.8, 1.0]); ax.set_xlabel("SFI"); ax.set_ylabel("PCS")
    P.panel(ax, "e", "Observed front", x=-0.3)
    # ---------------------------------------------------------------- f-h: three reference recipes
    heads = {"spectral": "Spectral target", "balance": "Balance target", "information": "Information target"}
    for q, k in enumerate(["spectral", "balance", "information"]):
        v = INTENT[k]; m = v["recipe"]; cx = 0.05 + q * 2.42
        axs = ax_in(fig, cx + 0.32, 1.12, 1.98, 1.0)
        for j, a in enumerate(RADAR_AXES):
            vals = np.array([H[o][a] for o in models])
            if a in v["axes"]:
                axs.axvspan(j - 0.45, j + 0.45, color=v["color"], alpha=0.11, linewidth=0, zorder=0)
            axs.plot([j, j], [vals.min(), vals.max()], color=RANGE_C, linewidth=3.4, solid_capstyle="round", zorder=1)
            axs.scatter(np.full(len(vals) - 1, j), [H[o][a] for o in models if o != m], s=3.5, color=OTHER_C, zorder=2, linewidths=0)
            axs.scatter([j], [H[m][a]], **(P.sct(m, 18) | {"zorder": 4}))
        axs.set_xticks(range(n)); axs.set_xticklabels([AX_LAB[a] for a in RADAR_AXES])
        for j, a in enumerate(RADAR_AXES):
            if a in v["axes"]:
                axs.get_xticklabels()[j].set_weight("bold")
        axs.set_ylim(-0.06, 1.08); axs.set_yticks([0, 0.5, 1]); axs.set_xlim(-0.6, n - 0.4); axs.tick_params(axis="x", length=0)
        if q:
            no_y(axs)
        else:
            axs.set_ylabel("Score")
        P.panel(axs, "fgh"[q], heads[k], x=-0.16 if q == 0 else 0.0)
        hm_rank = 1 + sum(H[o]["HMAS7"] > H[m]["HMAS7"] for o in models)
        rows.append({"panel": "fgh"[q], "intent": k, "model": m, **{a: round(H[m][a], 4) for a in RADAR_AXES}, "target_score": round(score[k][m], 4),
                     "target_rank_of_14": rank[k][m], "HMAS7": round(H[m]["HMAS7"], 4), "HMAS7_rank": hm_rank, "levers": " | ".join(v["levers"])})
    key(fig, rows=[["point"], ["dist", "nwp"], ["x0"], ["x1"]],
        extra_rows=[[("head", "Targets")] + [("line", dict(color=INTENT[k]["color"], linewidth=2.6, solid_capstyle="butt"), heads[k].split()[0])
                                            for k in ("spectral", "balance", "information")] +
                    [("gap",), ("patch", dict(facecolor=RANGE_C), "Range of the 14 forecasts"),
                     ("marker", dict(marker="o", s=5, color=OTHER_C, linewidths=0), "Other forecasts")],
                    [("marker", dict(marker="o", s=22, color=INK, linewidths=0.8), "Point-estimate optimum"),
                     ("marker", dict(marker="o", s=22, facecolors="white", edgecolors=INK, linewidths=0.8), "Distributional optimum"),
                     ("marker", dict(marker="|", s=55, linewidths=0.9, color="#777777"), "From one ensemble"),
                     ("line", FRONT_KW, "Front"), ("line", CEIL_KW, "SFI of the point-estimate optimum")]])
    save(fig, "main_fig8_triptych", rows)


# ================================================================================================ main Fig. 9 + Supp. S7
from ..composite import hmas as HM                   # W7, SCHEMES7 of the paper
def _hmas_bars(ax, H, order):
    left = np.zeros(len(order))
    for c in COMP:
        v = np.array([W7[c] * H[m][c] for m in order])
        ax.barh(range(len(order)), v, left=left, height=0.66, color=CCOL[c], edgecolor="white", linewidth=0.6)
        left += v
    his = []
    for k, m in enumerate(order):
        lo, hi = H[m]["HMAS7_scheme_min"], H[m]["HMAS7_scheme_max"]; his.append(hi)
        ax.plot([lo, hi], [k + 0.45, k + 0.45], color=INK, linewidth=0.9, solid_capstyle="butt")
        sc = [sum(w[c] * H[m][c] for c in w) for w in HM.SCHEMES7.values()]
        ax.scatter(sc, [k + 0.45] * len(sc), s=6, color="white", edgecolors=INK, linewidths=0.5, zorder=4, clip_on=False)
    ax.set_yticks(range(len(order))); ax.set_yticklabels([S.NAME[m] for m in order]); ytick_id(ax, order)
    ax.set_ylim(len(order) - 0.35, -0.6); ax.spines["left"].set_visible(False)
    xmax = max(list(left) + his) + 0.02; ax.set_xlim(0, xmax); ax.set_xticks([t for t in (0, 0.2, 0.4, 0.6, 0.8) if t <= xmax])


def _comp_legend(fig, rect, ncol=4):
    ax = fig.add_axes(rect); ax.axis("off")
    h = [Patch(facecolor=CCOL[c]) for c in COMP] + [Line2D([0], [0], color=INK, linewidth=0.9, marker="o", markersize=2.4, markerfacecolor="white",
                                                          markeredgecolor=INK, markeredgewidth=0.5)]
    lab = [f"{CLAB[c]} {CNAME[c]} ({W7[c]:.2f})" for c in COMP] + ["Five weighting schemes (dots) and their range"]
    ax.legend(h, lab, ncol=ncol, loc="center", fontsize=FS["key"], handlelength=1.1, handleheight=0.9, columnspacing=1.0, frameon=False, borderaxespad=0)


def fig9_hmas(day=5):
    Hd = json.load(open(A / "hmas_tables.json"))[str(day)]; H = {r["model"]: r for r in Hd["rows"]}
    order = sorted(H, key=lambda m: -H[m]["HMAS7"]); rows = []
    FH = 4.25; fig = fig_in(FH)
    ax = ax_in(fig, 1.02, 0.42, 2.5, 3.1); _hmas_bars(ax, H, order); ax.set_xlabel("HMAS")
    P.panel(ax, "a", f"Composite, day {day}", x=-0.33)
    ax = ax_in(fig, 4.55, 0.42, 2.5, 3.1)
    for q, c in enumerate(COMP):
        v = np.array([H[m][c] for m in S.ORDER]); off = V3.swarm(v, 0.03, dy=0.15, kmax=3)
        ax.plot([v.min(), v.max()], [q, q], color="#e4e3dd", linewidth=5, solid_capstyle="round", zorder=0)
        for m, x, o in zip(S.ORDER, v, off):
            ax.scatter([x], [q + o], **P.sct(m, 17))
            rows.append({"panel": "b", "model": m, "component": c, "value": round(float(x), 4), "HMAS7": round(H[m]["HMAS7"], 4)})
    ax.set_yticks(range(len(COMP))); ax.set_yticklabels([f"{CLAB[c]} {CNAME[c]}" for c in COMP]); ax.tick_params(axis="y", length=0, pad=9)
    for q, c in enumerate(COMP):
        ax.add_patch(Rectangle((-0.035, q - 0.3), 0.022, 0.6, color=CCOL[c], transform=ax.get_yaxis_transform(), clip_on=False))
    ax.set_ylim(len(COMP) - 0.45, -0.55); ax.set_xlim(-0.04, 1.04); ax.set_xticks([0, 0.25, 0.5, 0.75, 1.0]); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Component score (higher is better)"); P.panel(ax, "b", "Every forecast on every component", x=-0.58)
    for m in order:
        rows.append({"panel": "a", "model": m, **{c: round(H[m][c], 4) for c in COMP}, "HMAS7": round(H[m]["HMAS7"], 4),
                     "scheme_min": round(H[m]["HMAS7_scheme_min"], 4), "scheme_max": round(H[m]["HMAS7_scheme_max"], 4)})
    _comp_legend(fig, (0.02, 3.92 / FH, 0.96, 0.32 / FH))
    save(fig, f"main_fig9_hmas_day{day}", rows)


def supp_s7_hmas_days():
    Hall = json.load(open(A / "hmas_tables.json")); rows = []
    FH = 4.25; fig = fig_in(FH)
    for q, day in enumerate((3, 15)):
        H = {r["model"]: r for r in Hall[str(day)]["rows"]}; order = sorted(H, key=lambda m: -H[m]["HMAS7"])
        ax = ax_in(fig, 1.02 + q * 3.55, 0.42, 2.5, 3.1); _hmas_bars(ax, H, order); ax.set_xlabel("HMAS")
        P.panel(ax, "ab"[q], f"Day {day}", x=-0.33)
        for m in order:
            rows.append({"day": day, "model": m, **{c: round(H[m][c], 4) for c in COMP}, "HMAS7": round(H[m]["HMAS7"], 4)})
    _comp_legend(fig, (0.02, 3.92 / FH, 0.96, 0.32 / FH))
    save(fig, "supp_s7_hmas_days3_15", rows)


# ================================================================================================ Supp. S2, S9, S10, S12: RMSE relative to GFS
REG = {"global": "global", "nhx": "NH extratropics", "tropics": "tropics", "shx": "SH extratropics"}


def _rel_lines(var_regs, stem):
    sk = json.load(open(A / "skill_daily.json")); days = np.array(sk["days"]); rows = []
    n = len(var_regs); ph, gap = 1.42, 0.24; bottom = 0.98
    FH = bottom + n * ph + (n - 1) * gap + 0.32; fig = fig_in(FH)
    for q, (var, reg) in enumerate(var_regs):
        y = FH - 0.32 - ph - q * (ph + gap)
        axes = pair(fig, y, ph, days, lambda m, var=var, reg=reg: sk[f"rmse/{var}/{reg}"][m]["rel_gfs_pct"],
                    f"{V.VAR_NAME[var]}, {REG[reg]}\nRMSE vs GFS (%)", "abcdefgh"[2 * q:2 * q + 2],
                    titles=("Point-estimate objectives", "Distributional objectives") if q == 0 else None, extra=(), ref=0.0,
                    rows=rows, key=f"{var}_{reg}_rmse_rel_gfs_pct", markevery=[0, 2, 4, 6, 9, 14], xlabel="Lead time (days)" if q == n - 1 else "")
        if q < n - 1:
            for ax in axes:
                no_x(ax)
    key(fig)
    save(fig, stem, rows)


def supp_s2_regional_z500():
    _rel_lines([("z500", "nhx"), ("z500", "tropics"), ("z500", "shx"), ("u500", "tropics")], "supp_s2_regional_rmse_z500")


def supp_s9_t2m():
    _rel_lines([("t2m", "global"), ("t2m", "nhx")], "supp_s9_rmse_t2m_vs_gfs")


def supp_s10_t850():
    _rel_lines([("t850", "global"), ("t850", "nhx")], "supp_s10_rmse_t850_vs_gfs")


def supp_s12_regional_t():
    _rel_lines([("t2m", "tropics"), ("t2m", "shx"), ("t850", "tropics"), ("t850", "shx")], "supp_s12_regional_rmse_t2m_t850")


# ================================================================================================ Supp. S3: component relationships
def supp_s3_hmas_corr(day=5):
    H = json.load(open(A / "hmas_tables.json")); R = {r["model"]: r for r in H[str(day)]["rows"]}
    X = {c: np.array([R[m][c] for m in S.ORDER]) for c in COMP}
    pairs = [("SFI", "PCS"), ("l_eff", "PCS"), ("SFI", "ASI"), ("SII", "EES"), ("tau_d", "EES"), ("SFI", "SII")]
    FH = 4.95; fig = fig_in(FH); rows = []
    axes = grid(fig, 0.6, 0.98, 1.8, 1.55, 3, 2, 0.58, 0.62)
    sg = lambda v: f"{v:+.2f}".replace("-", "−")
    for q, ((a, b), ax) in enumerate(zip(pairs, axes)):
        x, y = X[a], X[b]; r = np.corrcoef(x, y)[0, 1]
        z_, se_ = np.arctanh(r), 1 / np.sqrt(len(x) - 3); lo, hi = np.tanh(z_ - 1.6448536 * se_), np.tanh(z_ + 1.6448536 * se_)      # Fisher
        for m, xx, yy in zip(S.ORDER, x, y):
            ax.scatter([xx], [yy], **(P.sct(m, 20) | {"zorder": 4}))
        ax.set_xlim(*fit([x], pad=0.09)); ax.set_ylim(*fit([y], pad=0.1))
        if (a, b) == ("SFI", "ASI"):                   # 12 forecasts share one corner: zoomed inset of that corner
            ins = [i for i in range(len(x)) if y[i] >= 0.5]
            zx = fit([x[ins]], pad=0.08); zy = fit([y[ins]], pad=0.12)
            ax.add_patch(Rectangle((zx[0], zy[0]), zx[1] - zx[0], zy[1] - zy[0], facecolor="none", edgecolor=AXC, linewidth=0.5,
                                   linestyle=(0, (2, 1.5)), zorder=5))
            iax = ax.inset_axes([0.33, 0.22, 0.63, 0.5]); iax.set_facecolor("white")
            for i in ins:
                iax.scatter([x[i]], [y[i]], **P.sct(S.ORDER[i], 16))
            iax.set_xlim(*zx); iax.set_ylim(*zy); iax.tick_params(labelsize=5.8, length=1.5, pad=1)
            for sp in iax.spines.values():
                sp.set_visible(True); sp.set_color(AXC); sp.set_linewidth(0.5)
        ax.set_xlabel(f"{CLAB[a]} ({CNAME[a]})"); ax.set_ylabel(f"{CLAB[b]} ({CNAME[b]})")
        P.panel(ax, "abcdef"[q], f"r = {sg(r)} [{sg(lo)}, {sg(hi)}]")
        rows.append({"pair": f"{a}-{b}", "r": round(float(r), 4), "ci90_lo": round(float(lo), 4), "ci90_hi": round(float(hi), 4)})
    key(fig)
    save(fig, "supp_s3_hmas_correlation", rows)


# ================================================================================================ Supp. S4: balance residuals at three leads
def supp_s4_balance_leads():
    meta, T = V.tables(); hs = [72, 120, 360]; rows = []
    names = ((0, "Geostrophic"), (1, "Divergence / vorticity"), (2, "Thermal-wind"))
    ph, gap = 1.42, 0.24; FH = 0.98 + 3 * ph + 2 * gap + 0.32; fig = fig_in(FH); x = np.arange(3)
    for r_, (q, name) in enumerate(names):
        y = FH - 0.32 - ph - r_ * (ph + gap)
        axes = pair(fig, y, ph, x, lambda m, q=q: [T[f"{m}/m000"][f"bal_snap_{h}_rel_era5"][q] for h in hs], f"{name}\nresidual ÷ ERA5",
                    "abcdef"[2 * r_:2 * r_ + 2], titles=("Point-estimate objectives", "Distributional objectives") if r_ == 0 else None,
                    log=True, ref=1.0, rows=rows, key=f"{name}_ratio_to_era5", xticks=None, xlim=(-0.25, 2.25), xlabel="", ms=2.8)
        for ax in axes:
            ax.set_xticks(x); ax.set_xticklabels([f"{h} h" for h in hs])
            if r_ < 2:
                no_x(ax)
        if r_ == 2:
            axes[0].set_xlabel("Lead time"); axes[1].set_xlabel("Lead time")
    key(fig)
    save(fig, "supp_s4_balance_leads", rows)


# ================================================================================================ Supp. S6: six events
RANGE_KW = dict(facecolor="#c9d9ef"); MED_KW = dict(color=S.SLOT["blue"], linewidth=1.3); SLOPE_KW = dict(color="#8f8e88", linewidth=0.8, linestyle=(0, (2, 2)))


def _event(ax, xs, Y, ref=0.0, xlim=None, extra_y=()):
    AIY = np.array([Y[m] for m in AI], float)
    with np.errstate(all="ignore"):
        lo, hi, med = np.nanmin(AIY, 0), np.nanmax(AIY, 0), np.nanmedian(AIY, 0)
    ok = np.isfinite(med); xs = np.asarray(xs, float)
    ref_line(ax, ref)
    ax.fill_between(xs[ok], lo[ok], hi[ok], linewidth=0, alpha=0.9, **RANGE_KW)
    dx = (np.nanmax(xs) - np.nanmin(xs)) * 0.012
    for q, m in enumerate(AI):                      # each AI model's value, colour = forecast identity
        y = AIY[q]; f = np.isfinite(y) & ok
        ax.scatter(xs[f] + dx * ((q % 5) - 2) / 2, y[f], s=4.0, color=S.MODEL_STYLE[m]["color"], alpha=0.75, linewidths=0, zorder=2.5)
    ax.plot(xs[ok], med[ok], zorder=3, **MED_KW)
    g = np.array(Y["gfs"], float); ax.plot(xs[np.isfinite(g)], g[np.isfinite(g)], **P.mst("gfs", 2.6))
    ax.set_ylim(*fit([lo[ok], hi[ok], g[np.isfinite(g)], [ref], list(extra_y)], pad=0.05))
    if xlim:
        ax.set_xlim(*xlim)


def supp_s6_events():
    ca = json.load(open(A / "case_tables.json")); keys = list(ca); rows = []
    for which in ("a", "b"):
        FH = 4.55; fig = fig_in(FH)
        axes = grid(fig, 0.6, 0.98, 1.95, 1.4, 3, 2, 0.35, 0.55)
        for q, (k, ax) in enumerate(zip(keys, axes)):
            c = ca[k]; n_tail = c["models"]["gfs"]["n_tail"]
            if which == "a":
                dd = np.arange(1, 11); good = np.array(n_tail) >= 100
                Y = {m: np.where(good, np.array(c["models"][m]["alpha_obs"], float), np.nan) for m in S.ORDER}
                _event(ax, dd, Y, xlim=(0.6, 10.4)); ax.set_xticks([1, 3, 5, 7, 10])
                xl, yl = "Lead time (days)", "Attenuation α"
                for m in S.ORDER:
                    for d, v in zip(dd, Y[m]):
                        rows.append({"figure": "S6a", "event": k, "model": m, "day": int(d), "alpha_obs": None if not np.isfinite(v) else round(float(v), 4)})
            else:
                bc = np.array(c["bin_centres"]); area = np.array(c["models"]["gfs"]["bin_cells_eq"][2]); keep = area >= 25
                Y = {m: np.where(keep, np.array(c["models"][m]["binned_error"][2], float), np.nan) for m in S.ORDER}
                xmax = bc[keep].max()
                ax.plot([0, xmax], [0, -xmax], zorder=1, **SLOPE_KW)
                _event(ax, bc, Y, xlim=(0, xmax + 0.15), extra_y=(-xmax,))
                xl, yl = "Observed exceedance (σ)", "Mean error (σ)"
                for m in S.ORDER:
                    for b, v in zip(bc, Y[m]):
                        rows.append({"figure": "S6b", "event": k, "model": m, "bin_centre_sigma": float(b), "mean_error_sigma_day3": None if not np.isfinite(v) else round(float(v), 4)})
            if q >= 3:
                ax.set_xlabel(xl)
            if q % 3 == 0:
                ax.set_ylabel(yl)
            P.panel(ax, "abcdef"[q], V.EVENT_NAME[c["region"]])
        extra = [("patch", RANGE_KW, "13 AI models, range"), ("marker", dict(marker="o", s=5, color="#777777", alpha=0.75, linewidths=0), "One AI model (colour as above)"),
                 ("line", MED_KW, "13 AI models, median"), ("model", "gfs")]
        if which == "b":
            extra.append(("line", SLOPE_KW, "Slope −1 (forecast stays at climatology)"))
        key(fig, models=AI, extra=extra)
        stem = "supp_s6a_events_alpha" if which == "a" else "supp_s6b_events_tail_fidelity"
        save(fig, stem, [r for r in rows if r["figure"] == ("S6a" if which == "a" else "S6b")])


# ================================================================================================ Supp. S8: weight sensitivity
def supp_s8_weights():
    import importlib.util
    from ..composite import hmas as hm
    Hall = json.load(open(A / "hmas_tables.json")); schemes = list(hm.SCHEMES7); rows = []
    FH = 4.4; fig = fig_in(FH)
    ax = ax_in(fig, 0.72, 1.7, 1.0, 2.05); left = np.zeros(len(schemes))
    for c in COMP:
        v = np.array([hm.SCHEMES7[s_][c] for s_ in schemes])
        ax.barh(range(len(schemes)), v, left=left, height=0.62, color=CCOL[c], edgecolor="white", linewidth=0.6); left += v
        for s_, x in zip(schemes, v):
            rows.append({"item": "weights", "scheme": s_, "component": c, "weight": round(float(x), 4)})
    ax.set_yticks(range(len(schemes))); ax.set_yticklabels([s_.capitalize() for s_ in schemes]); ax.set_ylim(len(schemes) - 0.5, -0.5)
    ax.set_xlim(0, 1); ax.set_xticks([0, 0.5, 1]); ax.tick_params(axis="y", length=0); ax.spines["left"].set_visible(False)
    ax.set_xlabel("Share of the weight"); P.panel(ax, "a", "Weighting schemes", x=-0.7)
    lx = fig.add_axes([0.02, 0.1 / FH, 2.2 / W, 1.05 / FH]); lx.axis("off")
    lx.legend([Patch(facecolor=CCOL[c]) for c in COMP], [f"{CLAB[c]} {CNAME[c]}" for c in COMP], ncol=2, loc="center", fontsize=FS["key"],
              handlelength=1.0, columnspacing=0.8, frameon=False)
    H5 = {r["model"]: r for r in Hall["5"]["rows"]}; order = sorted(H5, key=lambda m: H5[m]["rank_default"])
    for q, day in enumerate((3, 5, 15)):
        Hd = {r["model"]: r for r in Hall[str(day)]["rows"]}; ax = ax_in(fig, 3.2 + q * 1.33, 0.5, 1.15, 3.25)
        for k, m in enumerate(order):
            rk = [Hd[m][f"rank_{s_}"] for s_ in schemes]; col = S.MODEL_STYLE[m]["color"]
            ax.axhline(k, color=GUIDE, linewidth=0.5, zorder=0)
            ax.plot([min(rk), max(rk)], [k, k], color=col, linewidth=1.6, alpha=0.4, solid_capstyle="round", zorder=1)
            ax.scatter(rk[1:], [k] * (len(rk) - 1), s=5, color=col, linewidths=0, alpha=0.8, zorder=2)
            ax.scatter([rk[0]], [k], **(P.sct(m, 18) | {"zorder": 3}))
            rows.append({"item": "rank", "day": day, "model": m, **{s_: Hd[m][f"rank_{s_}"] for s_ in schemes}})
        ax.set_yticks(range(len(order)))
        if q == 0:
            ax.set_yticklabels([S.NAME[m] for m in order]); ytick_id(ax, order)
        else:
            ax.set_yticklabels([]); ax.tick_params(axis="y", length=0)
        ax.set_ylim(len(order) - 0.4, -0.6); ax.set_xlim(0.3, 14.7); ax.set_xticks([1, 5, 10, 14]); ax.spines["left"].set_visible(False)
        if q == 1:
            ax.set_xlabel("Rank (1 = best)")
        P.panel(ax, "bcd"[q], f"Day {day}", x=-0.72 if q == 0 else 0.0)
    kx = fig.add_axes([2.1 / W, 4.12 / FH, 5.0 / W, 0.18 / FH]); kx.axis("off")
    kx.legend([Line2D([0], [0], marker="o", linestyle="none", markersize=4.2, markerfacecolor="#777777", markeredgecolor="#777777"),
               Line2D([0], [0], marker="o", linestyle="none", markersize=1.9, markerfacecolor="#777777", markeredgecolor="#777777"),
               Line2D([0], [0], color="#777777", linewidth=1.6, alpha=0.4)],
              ["Default weights", "Other schemes", "Range of ranks"], ncol=3, loc="center", fontsize=FS["key"], frameon=False,
              handlelength=1.4, columnspacing=1.4, borderaxespad=0)
    save(fig, "supp_s8_hmas_weights", rows)


# ================================================================================================ Supp. S11: RMSE, nine variables
def supp_s11_rmse_all():
    """Nine variables, each as a pair of panels (point-estimate | distributional, GFS in both) on one y-axis."""
    sk = json.load(open(A / "skill_daily.json")); days = np.array(sk["days"]); rows = []
    vars_ = ["z500", "t850", "t2m", "u500", "v500", "q700", "msl", "u10m", "v10m"]
    pw, ph, gin, gout, x0, y0, gy = 0.92, 1.2, 0.13, 0.36, 0.5, 0.98, 0.42
    FH = y0 + 3 * ph + 2 * gy + 0.3; fig = fig_in(FH)
    for q, v in enumerate(vars_):
        r_, c3 = divmod(q, 3)
        k = f"rmse/{v}/global"; scale = 1000.0 if v == "q700" else (0.01 if v == "msl" else 1.0); ser = {}
        for m in S.ORDER:
            ser[m] = np.array(sk[k][m]["mean"]) * scale
            for d, val in zip(days, ser[m]):
                rows.append({"variable": v, "model": m, "day": int(d), "rmse": round(float(val), 5), "unit": V.VAR_UNIT[v]})
        yl = fit(list(ser.values()), pad=0.04)
        for c, (cname, ms_) in enumerate(CLASSES):
            ax = ax_in(fig, x0 + c3 * (2 * pw + gin + gout) + c * (pw + gin), y0 + (2 - r_) * (ph + gy), pw, ph)
            lines(ax, days, ser, list(ms_) + ["gfs"], ms=1.9, markevery=[0, 4, 9, 14], lw=0.85)
            ax.set_ylim(*yl); lead(ax, days, label=r_ == 2 and c == 0); ax.set_xticks([1, 5, 10, 15])
            if r_ == 2 and c == 0:
                ax.xaxis.label.set_x((pw + gin / 2) / pw)          # one label, centred under the pair
            if r_ < 2:
                no_x(ax)
            if c:
                no_y(ax)
            elif c3 == 0:
                ax.set_ylabel("RMSE")
            if c == 0:
                P.panel(ax, "abcdefghi"[q], f"{V.VAR_NAME[v]} ({V.VAR_UNIT[v]})")
    key(fig)
    save(fig, "supp_s11_rmse_nine_variables", rows)


# ================================================================================================ Supp. S13: information ceiling
MEDIAN_KW = dict(color="#a9a8a2", linewidth=2.4)


def supp_ceiling(day=5, var="u500"):
    meta, T = V.tables(); j = meta["days"].index(day)
    Ens = json.load(open(A / "ensemble_tables.json"))["tables"]
    Ps = np.stack([np.array(Ens[m][f"P_hat_{var}"])[j] for m in Ens]); Pm = np.clip(np.median(Ps, 0), 0, 0.999)
    FH = 3.3; fig = fig_in(FH); rows = []
    l = np.arange(1, 151); sm = lambda y: np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    ser = {}
    for m in S.ORDER:
        r2 = np.array(T[f"{m}/m000"][f"rho2_{var}"])[j][1:151]; ser[m] = sm(r2 / np.maximum(Pm[1:151], 1e-3))
        for k in (2, 5, 10, 20, 40, 60, 100, 150):
            rows.append({"model": m, "degree": k, "rho2_over_Phat": round(float(r2[k - 1] / max(Pm[k], 1e-3)), 4)})
    axes = pair(fig, 0.98, 1.95, l, lambda m: ser[m], "ρ²(ℓ) ÷ P̂(ℓ)", "ab", ref=1.0, xticks=None, xlim=(1, 150), xlabel="Degree ℓ",
                markevery=[0, 4, 19, 49, 99, 149], ms=2.2, x0=0.55, w=1.75, gap=0.2)
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlim(1, 150); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax = ax_in(fig, 5.25, 0.98, 1.85, 1.95); L = np.arange(1, 201)
    ax.plot(L, Pm[1:201], zorder=1, **MEDIAN_KW)
    for i, m in enumerate(Ens):
        ax.plot(L, Ps[i][1:201], **P.mst(m, 2.2), markevery=[0, 4, 19, 59, 199])
        for k in (2, 10, 30, 60, 100, 150):
            rows.append({"panel": "c", "ensemble": m, "degree": k, "P_hat": round(float(Ps[i][k]), 4)})
    ax.set_xscale("log"); ax.set_xlim(1, 200); ax.set_ylim(*fit([Ps[:, 1:201]], pad=0.04)); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax.set_xlabel("Degree ℓ"); ax.set_ylabel("P̂(ℓ), member agreement"); P.panel(ax, "c", "Predictable fraction")
    key(fig, extra=[("line", MEDIAN_KW, "Median of the five ensembles (used by the SFS)")])
    save(fig, "supp_ceiling", rows)


# ================================================================================================ Supp. S14: tropical cyclones
ERA_BAND = dict(facecolor="#e4e3dd")


def supp_tc():
    rows_tc = collections.defaultdict(list)                  # member m000: every forecast is scored as a single realisation
    for f in glob.glob(f"{TC_DIR}/*.json"):
        if f.endswith("_m000.json"):
            rows_tc[f.split("/")[-1].split("_")[0]].extend(json.load(open(f)))
    sens = {r["model"]: r for r in csv.DictReader(open(G / "sensitivity_table.csv"))}
    pm = {r["model"]: r for r in csv.DictReader(open(G / "scores_headline" / "per_model_summary.csv"))}
    dsel = np.arange(1, 8); rows = []
    def ret(m, d):
        v = [(1010 - r["fc_pmin_hPa"]) / (1010 - r["era_pmin_hPa"]) for r in rows_tc[m] if r["lead"] == 24 * d and np.isfinite(r["fc_pmin_hPa"])
             and np.isfinite(r["era_pmin_hPa"]) and 1010 - r["era_pmin_hPa"] >= 10]
        return np.median(v) if len(v) >= 3 else np.nan
    FH = 6.05; fig = fig_in(FH)
    pair(fig, 3.75, 1.85, dsel, lambda m: [ret(m, d) for d in dsel], "Pressure deficit ÷ ERA5", "ab", ref=1.0, rows=rows,
         key="depth_retention", xticks=tuple(range(1, 8)), x0=0.55, w=1.8, gap=0.2, titles=("Depth, point-estimate", "Depth, distributional"))
    ax = ax_in(fig, 5.15, 3.75, 1.95, 1.85)
    xs = [float(pm[m]["fa"]) for m in S.ORDER]; ys = [float(pm[m]["hit_all"]) for m in S.ORDER]
    for m, x, y in zip(S.ORDER, xs, ys):
        ax.scatter([x], [y], **P.sct(m, 24))
        rows.append({"panel": "c", "model": m, "unmatched_tracks_per_forecast": round(x, 3), "hit_rate": round(y, 4)})
    e = pm["era5"]; ERA_MK = dict(marker="+", s=50, color=INK, linewidths=1.1)
    ax.scatter([float(e["fa"])], [float(e["hit_all"])], zorder=3, **ERA_MK)
    ax.set_xlim(0, fit([xs + [float(e["fa"])]], pad=0.06)[1]); ax.set_ylim(0, fit([ys + [float(e["hit_all"])]], pad=0.08)[1])
    ax.axvline(float(e["fa"]), color=AXC, linewidth=0.6, linestyle=(0, (2, 2)), zorder=1)           # ERA5 through the same detector
    ax.set_xlabel("Unmatched tracks per forecast"); ax.set_ylabel("Genesis hit rate"); P.panel(ax, "c", "Hits and unmatched tracks")
    keys = ["headline", "d300", "d800", "w48", "w96", "v12"]
    order = sorted(S.ORDER, key=lambda m: -float(sens[m]["hit_all_headline"]))
    for c, (pre, lab) in enumerate((("hit_all", "Genesis, all storms"), ("hit64", "Genesis, storms reaching ≥ 64 kt"))):
        ax = ax_in(fig, 1.15 + c * 3.1, 0.98, 2.65, 2.15)
        er = [float(sens["era5"][f"{pre}_{k}"]) for k in keys]; ax.axvspan(min(er), max(er), zorder=0, linewidth=0, **ERA_BAND)
        vals, cis = [], []
        for m in order:
            v = [float(sens[m][f"{pre}_{k}"]) for k in keys]; vals.append(v[0]); cis.append([min(v), max(v)])
            rows.append({"panel": "de"[c], "model": m, **{f"{pre}_{k}": float(sens[m][f"{pre}_{k}"]) for k in keys}})
        pts = [[float(sens[m][f"{pre}_{k}"]) for k in keys[1:]] for m in order]
        strip(ax, order, vals, ci=cis, s=18, names=c == 0, pts=pts); ax.set_xlim(0, 1.0); ax.set_xlabel("Genesis hit rate")
        P.panel(ax, "de"[c], lab, x=-0.25 if c == 0 else 0.0)
    key(fig, extra=[("marker", ERA_MK, "ERA5"), ("patch", ERA_BAND, "ERA5, range over six matching settings"),
                    ("marker", dict(marker="o", s=5, color="#777777", alpha=0.6, linewidths=0), "Other matching settings")])
    save(fig, "supp_tc", rows)


# ================================================================================================ Supp. S15: rain and wind
ERA5_RAIN = dict(color="#8f8e88", linewidth=2.2, solid_capstyle="butt")     # ERA5's own rainfall: the training target, not a forecast


def supp_rain_wind():
    """Heavy rain against CMORPH (aggregate_b/rain_tables.json) and wind tails. Top row: daily rain of at least 50 mm,
    bottom row 100 mm: a, d the fractions skill score at the fixed threshold (21-cell window); b, e the same with the
    forecast threshold set so that the forecast has as many cells as CMORPH (the amount bias removed); c, f the forecast
    area relative to CMORPH's. ERA5's own rainfall, the training target of the AI models, is scored in the same way.
    g: 10 m wind above the regional 99th percentile at day 3."""
    BTW = json.load(open(A.parent / "aggregate_b" / "beta_tables.json"))["tables"]
    E = json.load(open(A / "event_tables.json"))["tables"]
    rt = A.parent / "aggregate_b" / "rain_tables.json"
    if rt.exists():
        RT = json.load(open(rt))
    else:                                    # no baseline run: the fixed-threshold score and the area of the forecasts that carry rainfall
        ms = [m for m in S.ORDER if "rain_fss_100_w21" in E[f"{m}/m000"]]
        RT = {"days": list(range(1, 11)), "tables": {m: {f"fss_fixed_{t}_w21": E[f"{m}/m000"][f"rain_fss_{t}_w21"] for t in (50, 100)} |
                                                        {f"area_ratio_{t}": E[f"{m}/m000"][f"rain_freq_bias_{t}"] for t in (50, 100)} for m in ms}}
    rain = [m for m in S.ORDER if m in RT["tables"]]
    FH = 7.35; fig = fig_in(FH); rows = []; dd = np.array(RT["days"]); PW, PH = 1.85, 1.6; X = (0.55, 2.93, 5.3); Y = (5.25, 3.2)
    cols = (("fss_fixed_{t}_w21", "Fixed threshold", "Fractions skill score", None), ("fss_matched_{t}_w21", "Frequency-matched", "Fractions skill score", None),
            ("area_ratio_{t}", "Area", "Forecast area ÷ CMORPH", 1.0))
    for r, thr in enumerate((50, 100)):
        for c, (k_, lab, yl_, ref) in enumerate(cols):
            k = k_.format(t=thr); have = [m for m in rain if k in RT["tables"][m]]
            if not have:
                continue
            ax = ax_in(fig, X[c], Y[r], PW, PH)
            ser = {m: np.array(RT["tables"][m][k], float) for m in have}; era = RT["tables"].get("era5", {}).get(k)
            if ref is not None:
                ref_line(ax, ref)
            if era is not None:
                ax.plot(dd, np.array(era, float), zorder=2, **ERA5_RAIN)
            lines(ax, dd, ser, have, ms=2.6)
            ax.set_ylim(*fit(list(ser.values()) + ([np.array(era, float)] if era is not None else []), include=[ref] if ref else [0.0], pad=0.05))
            ax.set_xlim(0.6, 10.4); ax.set_xticks([1, 3, 5, 7, 10])
            if r == 1:
                ax.set_xlabel("Lead time (days)")
            else:
                no_x(ax)
            ax.set_ylabel(yl_); P.panel(ax, "abcdef"[3 * r + c], f"Rain ≥ {thr} mm per day: {lab.lower()}")
            for m in have + (["era5"] if era is not None else []):
                ci = np.array(RT["tables"][m].get(k + "_ci", np.full((2, len(dd)), np.nan)))
                for i, d in enumerate(dd):
                    rows.append({"panel": "abcdef"[3 * r + c], "model": m, "day": int(d), "threshold_mm": thr, "quantity": k,
                                 "value": round(float(RT["tables"][m][k][i]), 4), "ci90_lo": round(float(ci[0, i]), 4), "ci90_hi": round(float(ci[1, i]), 4)})
    ax = ax_in(fig, X[0], 1.0, PW, PH); xs, ys = [], []
    for m in S.ORDER:
        a_, b_ = E[f"{m}/m000"]["wind99_alpha_obs"][2], BTW[m]["wind99_beta_fc"][2]
        ax.scatter([a_], [b_], **(P.sct(m, 24) | {"zorder": 4})); xs.append(a_); ys.append(b_)
        rows.append({"panel": "g", "model": m, "day": 3, "wind99_alpha": round(float(a_), 4), "wind99_beta": round(float(b_), 4)})
    gv = A.parent / "aggregate_b" / "gfs_verification.json"; extra = [("line", ERA5_RAIN, "ERA5 rainfall, scored as a forecast (a–f)")] if "era5" in RT["tables"] else []
    if gv.exists():                                                  # GFS against its own analysis (scripts/gfs_own_analysis.py)
        o = json.load(open(gv))["variants"]["own_debiased"]; a_, b_ = o["wind99_alpha_obs"][2], o["wind99_beta_fc"][2]
        OWN_MK = dict(marker="s", s=22, facecolors="white", edgecolors=INK, linewidths=0.8)
        ax.scatter([a_], [b_], zorder=4, **OWN_MK); xs.append(a_); ys.append(b_); extra.append(("marker", OWN_MK, "GFS against its own analysis (g)"))
        rows.append({"panel": "g", "model": "gfs, against its own analysis", "day": 3, "wind99_alpha": round(float(a_), 4), "wind99_beta": round(float(b_), 4)})
    ax.set_xlim(*fit([xs], pad=0.1)); ax.set_ylim(*fit([ys, [1.0]], pad=0.08)); ref_line(ax, 1.0)
    ax.set_xlabel("Attenuation α"); ax.set_ylabel("Tail calibration β"); P.panel(ax, "g", "Windiest 1% of each region, day 3")
    key(fig, extra_rows=[extra] if extra else ())
    save(fig, "supp_rain_wind", rows)


# ================================================================================================ Supp. S16: maps (v4 design, already clean)
def supp_s16_maps():
    V4.supp_s16_maps()


# ================================================================================================ Supp. S17: ensembles
CALIB_KW = dict(color="#8f8e88", linewidth=0.9, linestyle=(0, (2, 2)))


def supp_s17_ensembles():
    E = json.load(open(A / "ensemble_tables.json")); T = E["tables"]; days = E["meta"]["days"]; ens = list(S.DISTRIB); rows = []
    FH = 4.55; fig = fig_in(FH); dd = np.array(days)
    axes = grid(fig, 0.6, 0.98, 1.85, 1.38, 3, 2, 0.5, 0.58)
    RA_ = Path(RUN_DIR); j5 = days.index(5)
    ax = axes[0]; ser = {}
    for m in ens:
        r1 = []
        for dte in T[m]["dates"]:
            with np.load(RA_ / f"{m}_{dte}_m000.npz") as z:
                L = list(z["lead_hours"]); r1.append(float(z["rmse__z500__global"][L.index(120)]))
        r1 = float(np.sqrt(np.mean(np.square(r1))))
        ser[m] = np.array([1.0] + [T[m][f"ensmean_rmse_z500_global_M{M}"][j5] / r1 for M in (2, 5, 10)])
        for M, v in zip((1, 2, 5, 10), ser[m]):
            rows.append({"panel": "a", "ensemble": m, "M": M, "ensmean_rmse_over_member_rmse": round(float(v), 4)})
    Mx = np.array([1, 2, 5, 10]); calib = np.sqrt((1 + 1 / Mx) / 2)
    ax.plot(Mx, calib, zorder=1, **CALIB_KW); lines(ax, Mx, ser, ens, ms=2.6)
    ax.set_xscale("log"); ax.set_xticks([1, 2, 5, 10]); ax.set_xticklabels(["1", "2", "5", "10"]); ax.set_xlim(0.9, 11)
    ax.set_ylim(*fit(list(ser.values()) + [calib], pad=0.05)); ax.set_xlabel("Ensemble size M"); ax.set_ylabel("Ens-mean ÷ member RMSE")
    P.panel(ax, "a", "Averaging gain, Z500, day 5")
    for c, (v, lab) in enumerate((("z500", "Z500"), ("t850", "T850"), ("t2m", "T2M"))):
        ax = axes[c + 1]; ser = {}
        for m in ens:
            ser[m] = np.array(T[m][f"spread_error_{v}_global_M10"])
            for d, x in zip(dd, ser[m]):
                rows.append({"panel": "spread_error", "variable": v, "ensemble": m, "day": int(d), "spread_error": round(float(x), 4)})
        ref_line(ax, 1.0); lines(ax, dd, ser, ens, ms=2.4); ax.set_ylim(*fit(list(ser.values()), include=[1.0], pad=0.05))
        lead(ax, dd); ax.set_ylabel("Spread ÷ ens-mean RMSE" if c in (0, 2) else ""); P.panel(ax, "bcd"[c], f"Spread–error, {lab}")
    ax = axes[4]; ser = {}
    best = np.min([T[n]["crps_z500_global_M10"] for n in ens], 0)
    for m in ens:
        ser[m] = 100 * (np.array(T[m]["crps_z500_global_M10"]) / best - 1)
        for d, x in zip(dd, ser[m]):
            rows.append({"panel": "e", "ensemble": m, "day": int(d), "crps_z500_pct_above_best": round(float(x), 2)})
    lines(ax, dd, ser, ens, ms=2.4); ax.set_ylim(*fit(list(ser.values()), pad=0.05)); lead(ax, dd)
    ax.set_ylabel("Fair CRPS above best (%)"); P.panel(ax, "e", "Z500 fair CRPS")
    ax = axes[5]; ser = {}
    for m in ens:
        h = np.array(T[m]["rank_hist_t2m"])[j5]; ser[m] = h / h.sum() * len(h)
        for k, x in enumerate(ser[m]):
            rows.append({"panel": "f", "ensemble": m, "rank": k + 1, "relative_frequency_x_bins": round(float(x), 4)})
    rk = np.arange(1, 12); ref_line(ax, 1.0); lines(ax, rk, ser, ens, ms=2.4)
    ax.set_ylim(*fit(list(ser.values()), include=[1.0], pad=0.05)); ax.set_xticks([1, 3, 5, 7, 9, 11]); ax.set_xlim(0.5, 11.5)
    ax.set_xlabel("Rank of ERA5 among 10 members"); ax.set_ylabel("Frequency × 11"); P.panel(ax, "f", "Rank histogram, T2M, day 5")
    key(fig, models=ens, extra=[("line", CALIB_KW, "Calibrated ensemble, √((1 + 1/M) / 2)")], rows=[["dist", "ref"]])
    save(fig, "supp_s17_ensembles", rows)


# ================================================================================================ Supp. S18: kinetic-energy spectra
def supp_s18_ke_spectra():
    ke = json.load(open(A / "ke_spectra.json")); dd = ke["days"]; l = np.arange(1, 301); rows = []
    groups = [("Point-estimate", S.POINT + ["gfs"]), ("Distributional", S.DISTRIB + ["gfs"])]
    allv = [np.array(ke[m])[di][1:301] / np.array(ke["era5"])[di][1:301] for m in S.ORDER for di in range(len(dd))]
    yl = fit(allv + [[1.0]], log=True, pad=0.03)
    FH = 4.35; fig = fig_in(FH)
    axes = grid(fig, 0.72, 0.98, 1.47, 1.3, 4, 2, 0.12, 0.42)
    for gi, (gname, ms) in enumerate(groups):
        for di, d in enumerate(dd):
            ax = axes[4 * gi + di]; Ee = np.array(ke["era5"])[di][1:301]
            ref_line(ax, 1.0)
            for m in ms:
                y = np.array(ke[m])[di][1:301] / Ee
                ax.plot(l, y, **P.mst(m, 2.0, lw=0.8 if m != "gfs" else 1.3), markevery=[1, 9, 49, 149, 299])
                if gi == 0 or m != "gfs":
                    for k in (2, 5, 10, 20, 50, 100, 150, 200, 300):
                        rows.append({"model": m, "day": d, "degree": k, "KE_ratio_ERA5": round(float(np.array(ke[m])[di][k] / np.array(ke["era5"])[di][k]), 4)})
            ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlim(1, 300); ax.set_ylim(*yl)
            ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"] if gi == 1 else [])
            logticks(ax, "y", [t for t in (0.001, 0.01, 0.1, 1, 10) if yl[0] <= t <= yl[1]])
            if di:
                no_y(ax)
            else:
                ax.set_ylabel(f"{gname}\nKE spectrum ÷ ERA5")
            if gi == 1:
                ax.set_xlabel("Degree ℓ")
            P.panel(ax, "abcdefgh"[4 * gi + di], f"Day {d}")
    key(fig)
    save(fig, "supp_s18_ke_spectra", rows)


# ================================================================================================ Supp. S20: tests without a fitted parameter
PRED_KW = dict(color="#8f8e88", linewidth=2.2, solid_capstyle="butt")
PRED_BAND = dict(facecolor="#e4e3dd")
P1_KW = dict(color="#8f8e88", linewidth=1.6)
P2_KW = dict(color="#8f8e88", linewidth=1.6, linestyle=(0, (3, 1.6)))


def supp_s20_theory_tests(day=5, var="u500"):
    """a: kinetic energy of the point-estimate forecasts against the curve predicted for a conditional mean from member
    agreement (theory_tests.py, block 'energy'); b, c: squared anomaly correlation per degree against the two values of
    Corollary 1, P_hat for a conditional mean and P_hat^2 for a member of an ideal sampler."""
    TT = json.load(open(A.parent / "aggregate_b" / "theory_tests.json")); en = TT["energy"]; days = np.array(TT["days"]); rows = []
    meta, T = V.tables(); j = meta["days"].index(day)
    Ens = json.load(open(A / "ensemble_tables.json"))["tables"]
    Pm = np.clip(np.median(np.stack([np.array(Ens[m][f"P_hat_{var}"])[j] for m in Ens]), 0), 0, 0.999)
    FH = 3.6; fig = fig_in(FH); Y0 = 1.28
    ax = ax_in(fig, 0.55, Y0, 1.85, 1.95)
    pred = np.array(en["predicted_exact"]); lo, hi = np.array(en["predicted_exact_range"])
    ax.fill_between(days, lo, hi, zorder=0, linewidth=0, **PRED_BAND); ax.plot(days, pred, zorder=1, **PRED_KW)
    ser = {m: np.array(en["measured"][m]) for m in S.POINT}; lines(ax, days, ser, S.POINT, ms=2.4)
    ax.set_ylim(*fit(list(ser.values()) + [lo, hi, [1.0]], pad=0.05)); lead(ax, days); ref_line(ax, 1.0)
    ax.set_ylabel("500 hPa kinetic energy ÷ ERA5"); P.panel(ax, "a", "Energy of point estimates")
    for q, d in enumerate(days):
        rows.append({"panel": "a", "day": int(d), "predicted_conditional_mean": round(float(pred[q]), 4), "predicted_lo": round(float(lo[q]), 4),
                     "predicted_hi": round(float(hi[q]), 4), **{m: round(float(ser[m][q]), 4) for m in S.POINT}})
    l = np.arange(1, 201); sm = lambda y: np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    r2 = {m: sm(np.array(T[f"{m}/m000"][f"rho2_{var}"])[j][1:201]) for m in S.ORDER}
    p1, p2 = sm(Pm[1:201]), sm(Pm[1:201] ** 2)
    def under(ax):
        ax.plot(l, p1, zorder=1, **P1_KW); ax.plot(l, p2, zorder=1, **P2_KW)
    axes = pair(fig, Y0, 1.95, l, lambda m: r2[m], "Squared anomaly correlation ρ²(ℓ)", "bc", titles=("ρ², point-estimate", "ρ², distributional"),
                xticks=None, xlim=(1, 200), xlabel="Degree ℓ", markevery=[0, 4, 19, 59, 199], ms=2.2, x0=3.05, w=1.9, gap=0.2, under=under,
                ylim=fit(list(r2.values()) + [p1, p2], pad=0.03))
    for ax in axes:
        ax.set_xscale("log"); ax.set_xlim(1, 200); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    for m in S.ORDER:
        for k in (2, 5, 10, 20, 40, 60, 100, 150, 200):
            rows.append({"panel": "bc", "model": m, "degree": k, "rho2": round(float(np.array(T[f"{m}/m000"][f"rho2_{var}"])[j][k]), 4),
                         "P_hat": round(float(Pm[k]), 4), "P_hat_squared": round(float(Pm[k] ** 2), 4)})
    key(fig, extra_rows=[[("line", PRED_KW, "Predicted for a conditional mean (a)"), ("patch", PRED_BAND, "Its range over the five ensembles (a)")],
                         [("line", P1_KW, "P̂(ℓ), conditional mean (b, c)"), ("line", P2_KW, "P̂(ℓ)², member of an ideal sampler (b, c)")]])
    save(fig, "supp_s20_theory_tests", rows)


# ================================================================================================ Supp. S21: ensemble means as forecasts
MEAN_SIZES = (1, 2, 5, 10)
SIZE_COL = {1: "#b7cfee", 2: "#7fabe3", 5: "#3f7fd0", 10: "#123f7e"}          # one hue, darker with more members averaged
SIZE_KW = lambda M: dict(color=SIZE_COL[M], linewidth=1.6 if M in (1, 10) else 1.15)
SIZE_PRED = lambda M: dict(color=SIZE_COL[M], linewidth=1.0, linestyle=(0, (2, 1.6)))
SIZE_NAME = {1: "One member", 2: "Mean of 2 members", 5: "Mean of 5", 10: "Mean of 10"}
POINT_BAND = dict(facecolor="#e4e3dd")
SAMPLER_KW = dict(color="#8f8e88", linewidth=1.0, linestyle=(0, (3, 1.6)))
CMEAN_KW = dict(color="#8f8e88", linewidth=1.0)


def supp_s21_ensemble_means(day=5):
    """The mean of M members of each stochastic model, scored as a forecast of its own (aggregate_b/ensemble_mean_tables.json):
    a, kinetic energy by lead, with the value of the mean of M members of a calibrated sampler; b, activity per degree, with the
    member agreement that the mean of many members approaches; c, d, divergence ratio and HMAS against the number of members
    averaged, with the range of the point-estimate models."""
    EM = json.load(open(A.parent / "aggregate_b" / "ensemble_mean_tables.json")); days = np.array(EM["days"]); j = list(days).index(day)
    meta, T = V.tables(); Hd = {r["model"]: r for r in json.load(open(A / "hmas_tables.json"))[str(day)]["rows"]}
    HR = json.load(open(A.parent / "aggregate_b" / "hmas_reference.json"))["reference"][str(day)]
    models = [m for m in S.DISTRIB if m in EM["models"]]; rows = []
    entry = lambda m, M: EM["models"][m]["member"] if M == 1 else EM["models"][m]["means"][str(M)]
    ke = lambda m, M: np.array(entry(m, M).get("KE_ratio_of_means") or entry(m, M)["KE_ratio_era5"], float)
    FH = 5.6; fig = fig_in(FH); PW, PH = 2.75, 1.7; X = (0.62, 4.12); Y = (3.42, 1.2)
    # ---- a: kinetic energy by lead
    ax = ax_in(fig, X[0], Y[0], PW, PH); kem = {M: np.mean([ke(m, M) for m in models], axis=0) for M in MEAN_SIZES}; pred = {}
    for M in MEAN_SIZES:
        if M > 1 and "KE_ratio_calibrated" in EM["models"][models[0]]["predicted"][str(M)]:
            pred[M] = np.mean([EM["models"][m]["predicted"][str(M)]["KE_ratio_calibrated"] for m in models], axis=0)
            ax.plot(days, pred[M], zorder=2, **SIZE_PRED(M))
        ax.plot(days, kem[M], zorder=3, **SIZE_KW(M))
    ser = {m: np.array(T[f"{m}/m000"]["KE_ratio_era5"]) for m in ("fengwu", "fuxi")}; lines(ax, days, ser, ["fengwu", "fuxi"], ms=2.4)
    ax.set_ylim(*fit(list(kem.values()) + list(ser.values()) + list(pred.values()) + [[1.0]], pad=0.05)); lead(ax, days); ref_line(ax, 1.0)
    ax.set_ylabel("500 hPa kinetic energy ÷ ERA5"); P.panel(ax, "a", "Energy")
    for q, d in enumerate(days):
        rows.append({"panel": "a", "day": int(d), **{f"mean_of_{M}": round(float(kem[M][q]), 4) for M in MEAN_SIZES},
                     **{f"predicted_mean_of_{M}": round(float(pred[M][q]), 4) for M in pred}, **{m: round(float(ser[m][q]), 4) for m in ser}})
        for m in models:
            rows.append({"panel": "a", "day": int(d), "model": m, **{f"mean_of_{M}": round(float(ke(m, M)[q]), 4) for M in MEAN_SIZES}})
    # ---- b: activity per degree at the day
    ax = ax_in(fig, X[1], Y[0], PW, PH); l = np.arange(1, 201); sm = lambda y: np.convolve(np.pad(y, 2, mode="edge"), np.ones(5) / 5, mode="valid")
    Rm = {M: np.mean([np.array(entry(m, M)["R_u500"])[j][1:201] for m in models], axis=0) for M in MEAN_SIZES}
    Ph = np.mean([np.array(EM["models"][m]["P_hat_u500"])[j][1:201] for m in models], axis=0)
    ax.plot(l, sm(Ph), zorder=1, **CMEAN_KW)
    for M in MEAN_SIZES:
        ax.plot(l, sm(Rm[M]), zorder=3, **SIZE_KW(M))
    fw = np.array(T["fengwu/m000"]["R_u500"])[j][1:201]; ax.plot(l, sm(fw), markevery=[0, 4, 19, 59, 199], **P.mst("fengwu", 2.2))
    ax.set_xscale("log"); ax.set_xlim(1, 200); ax.set_xticks([1, 10, 100]); ax.set_xticklabels(["1", "10", "100"])
    ax.set_ylim(0, max(1.12, float(sm(Rm[1]).max()) + 0.05)); ref_line(ax, 1.0)
    ax.set_xlabel("Degree ℓ"); ax.set_ylabel("Activity R(ℓ), U500"); P.panel(ax, "b", f"Activity at day {day}")
    for k in (2, 5, 10, 20, 40, 60, 100, 150, 200):
        rows.append({"panel": "b", "degree": k, **{f"mean_of_{M}": round(float(Rm[M][k - 1]), 4) for M in MEAN_SIZES},
                     "member_agreement": round(float(Ph[k - 1]), 4), "fengwu": round(float(fw[k - 1]), 4)})
    # ---- c, d: divergence ratio and HMAS against the number of members averaged
    xs = np.arange(len(MEAN_SIZES))
    def versus_size(ax, val, cohort, letter, title, ylabel, refs=()):
        ax.axhspan(min(cohort), max(cohort), zorder=0, linewidth=0, **POINT_BAND)
        for y, kw in refs:
            ax.axhline(y, zorder=1, **kw)
        ys = {m: [val(m, M) for M in MEAN_SIZES] for m in models}
        for m in models:
            ax.plot(xs, ys[m], zorder=3, **P.mst(m, 2.8))
            rows.append({"panel": letter, "model": m, **{f"mean_of_{M}": round(float(v), 4) for M, v in zip(MEAN_SIZES, ys[m])}})
        rows.append({"panel": letter, "model": "point-estimate models (range)", "min": round(float(min(cohort)), 4), "max": round(float(max(cohort)), 4)})
        ax.set_xlim(-0.3, len(xs) - 0.7); ax.set_xticks(xs); ax.set_xticklabels([str(M) for M in MEAN_SIZES])
        ax.set_ylim(*fit(list(ys.values()) + [cohort] + [[y] for y, _ in refs], pad=0.07))
        ax.set_xlabel("Members averaged"); ax.set_ylabel(ylabel); P.panel(ax, letter, title)
    versus_size(ax_in(fig, X[0], Y[1], PW, PH), lambda m, M: entry(m, M)["bal_divergence_rel_era5"][j],
                [T[f"{m}/m000"]["bal_divergence_rel_era5"][meta["days"].index(day)] for m in S.POINT], "c", f"Balance at day {day}",
                "Divergence ratio ÷ ERA5", refs=[(1.0, dict(color=AXC, linewidth=0.6))])
    versus_size(ax_in(fig, X[1], Y[1], PW, PH), lambda m, M: entry(m, M)["hmas"][str(day)]["HMAS7"], [Hd[m]["HMAS7"] for m in S.POINT], "d",
                f"HMAS at day {day}", "HMAS", refs=[(HR["ideal_sampler"]["HMAS"], SAMPLER_KW), (HR["conditional_mean"]["HMAS"], CMEAN_KW)])
    key(fig, models=models + ["fengwu", "fuxi"],
        extra_rows=[[("line", SIZE_KW(M), SIZE_NAME[M]) for M in MEAN_SIZES] + [("line", SIZE_PRED(10), "Calibrated sampler (a)")],
                    [("line", CMEAN_KW, "Member agreement P̂(ℓ) (b); conditional mean (d)"), ("line", SAMPLER_KW, "Ideal sampler (d)"),
                     ("patch", POINT_BAND, "Range of the eight point-estimate models (c, d)")]])
    save(fig, "supp_s21_ensemble_means", rows)


# ================================================================================================ Supp. S22: out-of-record temperatures, matched
AI_KW = dict(color="#8f8e88", linewidth=2.2, solid_capstyle="butt")      # a class mean, not a model: neutral, as the predicted curves
AI_BAND = dict(facecolor="#e4e3dd")


SEEN_KW = dict(color="#1f8a70", linewidth=1.3)
UNSEEN_KW = dict(color="#b3541e", linewidth=1.3)
GFS_OWN = dict(marker="s", markersize=3.4, markerfacecolor="white", markeredgecolor="#141414", markeredgewidth=0.8, color="#141414", linewidth=0.9, linestyle=(0, (1.2, 1.2)))
GFS_DEB = dict(marker="h", markersize=3.6, markerfacecolor="white", markeredgecolor="#141414", markeredgewidth=0.8, color="#141414", linewidth=0.8)


def supp_s22_record_matched(day=5, var="u500"):
    """Out-of-record 2 m temperatures (aggregate_b/record_tables.json, gfs_verification.json): a, b, the error where ERA5 is
    beyond the local record of each model's own training period against the error at equally anomalous points within it
    (same region, lead and z_a bin), warm and cold; c, the difference by lead for the AI forecasts and for GFS at the same
    records, GFS verified against ERA5 and against its own analysis; d, the difference at the warm records set after the
    training of one group of models ended, for that group and for the group trained through those years."""
    RT = json.load(open(A.parent / "aggregate_b" / "record_tables.json")); days = np.array(RT["days"]); j = list(days).index(day)
    gv = A.parent / "aggregate_b" / "gfs_verification.json"
    GV = json.load(open(gv))["variants"] if gv.exists() else None        # GFS against its own analysis (scripts/gfs_own_analysis.py)
    if "training" in RT:                                                # records of each model's training period
        TR = RT["training"]; rows = []
    else:                                                               # the reference record only (no `wxfidelity prepare reference records`)
        TR = {"tables": {m: {sg: t[sg]["region"] for sg in ("warm", "cold")} for m, t in RT["tables"].items() if m in RT["classes"]["members"]["ai"]},
              "period": {}, "classes": RT["classes"]}; rows = []
    order = [m for m in S.ORDER if m in TR["tables"]]
    FH = 5.6; fig = fig_in(FH); PW, PH = 2.75, 1.7; X = (0.62, 4.12); Y = (3.45, 1.28)
    q = lambda m, sign, name: TR["tables"][m][sign][name][j]
    lim = fit([[q(m, s_, n_) for m in order for s_ in ("warm", "cold") for n_ in ("error_record", "error_matched")]], pad=0.12)
    for c, (sign, title) in enumerate((("warm", "Warm records"), ("cold", "Cold records"))):
        ax = ax_in(fig, X[c], Y[0], PW, PH); ax.plot(lim, lim, zorder=1, **CALIB_KW)
        for m in order:
            ax.plot([q(m, sign, "error_matched")], [q(m, sign, "error_record")], zorder=3, **P.mst(m, 3.6, line=False))
            ci = np.array(TR["tables"][m][sign]["penalty_ci"])[:, j]
            rows.append({"panel": "ab"[c], "sign": sign, "model": m, "day": day, "training_period": "-".join(str(y) for y in TR["period"].get(m, ("reference", "record"))),
                         "error_beyond_record_sigma": round(q(m, sign, "error_record"), 4),
                         "error_matched_within_record_sigma": round(q(m, sign, "error_matched"), 4), "difference": round(q(m, sign, "penalty"), 4),
                         "difference_lo": round(float(ci[0]), 4), "difference_hi": round(float(ci[1]), 4),
                         "error_beyond_record_K": round(q(m, sign, "error_record_K"), 3), "mean_anomaly_sigma": round(q(m, sign, "z_a_record"), 3),
                         "record_points": int(q(m, sign, "n_record"))})
        ax.set_xlim(*lim); ax.set_ylim(*lim); ax.set_xlabel("Error at the same anomaly within the record (σ)")
        ax.set_ylabel("Error beyond the record (σ)"); P.panel(ax, "ab"[c], f"{title}, day {day}")
    # ---- c: the difference by lead (warm): AI forecasts, and GFS at the same records against ERA5 and against its own analysis
    ax = ax_in(fig, X[0], Y[1], PW, PH); ai = TR["classes"]["ai"]["warm"]
    lo, hi = np.array(ai["penalty_ci"]); ax.fill_between(days, lo, hi, zorder=1, linewidth=0, **AI_BAND); ax.plot(days, ai["penalty"], zorder=3, **AI_KW)
    each = {m: np.array(TR["tables"][m]["warm"]["penalty"], float) for m in order}       # every AI forecast behind the mean of the class
    for m in order:
        ax.scatter(days, each[m], s=6.5, color=S.MODEL_STYLE[m]["color"], alpha=0.65, linewidths=0, zorder=2.2)
    gcls = TR["classes"].get("nwp_same_records", TR["classes"].get("nwp"))["warm"]          # GFS at the same records, against ERA5
    g = np.array(gcls["penalty"]); glo, ghi = np.array(gcls["penalty_ci"]); kw = P.mst("gfs", 2.6); allc = [lo, hi, glo, ghi, [0.0]] + list(each.values())
    ax.errorbar(days - 0.2, g, yerr=[g - glo, ghi - g], zorder=2, ecolor=kw["color"], elinewidth=0.6, capsize=1.6, linestyle="none")
    ax.plot(days - 0.2, g, zorder=3, **kw); own = {}; deb = {}
    if GV is not None and GV["own_debiased"].get("training_records"):
        gd = GV["era5_debiased"]["training_records"]["warm"]; v = np.array(gd["gfs_region"]); vlo, vhi = np.array(gd["gfs_region_ci"]); allc += [vlo, vhi]
        ax.errorbar(days, v, yerr=[v - vlo, vhi - v], zorder=2, ecolor=GFS_DEB["color"], elinewidth=0.6, capsize=1.6, linestyle="none")
        ax.plot(days, v, zorder=3, **GFS_DEB); deb = {"v": v, "lo": vlo, "hi": vhi}
        go = GV["own_debiased"]["training_records"]["warm"]; o = np.array(go["gfs_region"]); olo, ohi = np.array(go["gfs_region_ci"]); allc += [olo, ohi]
        ax.errorbar(days + 0.2, o, yerr=[o - olo, ohi - o], zorder=2, ecolor=GFS_OWN["color"], elinewidth=0.6, capsize=1.6, linestyle="none")
        ax.plot(days + 0.2, o, zorder=3, **GFS_OWN); own = {"v": o, "lo": olo, "hi": ohi}
    ref_line(ax, 0.0); ax.set_ylim(*fit(allc, pad=0.06)); lead(ax, days, ticks=(1, 3, 5, 7, 10))
    ax.set_ylabel("Error beyond − within the record (σ)"); P.panel(ax, "c", "Warm records, by lead")
    for k, d in enumerate(days):
        rows.append({"panel": "c", "day": int(d), "ai_mean_difference": round(float(ai["penalty"][k]), 4), "ai_lo": round(float(lo[k]), 4), "ai_hi": round(float(hi[k]), 4),
                     "gfs_against_era5": round(float(g[k]), 4), "gfs_against_era5_lo": round(float(glo[k]), 4), "gfs_against_era5_hi": round(float(ghi[k]), 4)} |
                    ({"gfs_against_era5_difference_removed": round(float(deb["v"][k]), 4), "gfs_against_era5_difference_removed_lo": round(float(deb["lo"][k]), 4),
                      "gfs_against_era5_difference_removed_hi": round(float(deb["hi"][k]), 4),
                      "gfs_against_own_analysis": round(float(own["v"][k]), 4), "gfs_against_own_analysis_lo": round(float(own["lo"][k]), 4),
                      "gfs_against_own_analysis_hi": round(float(own["hi"][k]), 4)} if own else {}))
    for m in order:
        for k, d in enumerate(days):
            rows.append({"panel": "c_per_model", "model": m, "day": int(d), "difference": round(float(each[m][k]), 4)})
    # ---- d: records set after training ended: the models that have not seen them against the models that have
    extra = [[("line", CALIB_KW, "Equal errors (a, b)"), ("line", AI_KW, "Mean of the AI forecasts (c)"), ("patch", AI_BAND, "Its 90% interval (c)"),
              ("marker", dict(marker="o", s=6.5, color="#777777", alpha=0.65, linewidths=0), "Single forecasts (c, d)")]]
    if own:                                                             # the GFS variants of panel c on a row of their own
        extra.append([("line", GFS_DEB, "GFS, mean analysis difference removed (c)"), ("line", GFS_OWN, "GFS against its own analysis (c)")])
    rc = next((r for r in RT.get("recent", []) if r["members"]["unseen"] and r["members"]["seen"]), None)
    if rc is not None:
        ax = ax_in(fig, X[1], Y[1], PW, PH); allv = [[0.0]]
        for name, kw_, off in (("unseen", UNSEEN_KW, -0.08), ("seen", SEEN_KW, 0.08)):
            c_ = rc["classes"][name]["warm"]; v = np.array(c_["penalty"]); vlo, vhi = np.array(c_["penalty_ci"])
            ax.errorbar(days + off, v, yerr=[v - vlo, vhi - v], zorder=2, ecolor=kw_["color"], elinewidth=0.6, capsize=1.6, linestyle="none")
            ax.plot(days + off, v, zorder=3, marker="o", markersize=2.6, **kw_); allv += [vlo, vhi]
            for m in rc["members"][name]:                              # every model of the group behind the group's mean
                pv = np.array(rc["tables"][m]["warm"]["penalty"], float); allv.append(pv)
                ax.scatter(days + off, pv, s=6.5, color=kw_["color"], alpha=0.5, linewidths=0, zorder=1.5)
                for k, d in enumerate(days):
                    rows.append({"panel": "d_per_model", "class": name, "model": m, "day": int(d), "difference": round(float(pv[k]), 4)})
            for k, d in enumerate(days):
                rows.append({"panel": "d", "class": name, "models": " ".join(rc["members"][name]), "day": int(d), "difference": round(float(v[k]), 4),
                             "lo": round(float(vlo[k]), 4), "hi": round(float(vhi[k]), 4)})
        dd = rc["unseen_minus_seen"]["warm"]
        for k, d in enumerate(days):
            rows.append({"panel": "d", "class": "unseen minus seen", "day": int(d), "difference": round(float(dd["penalty"][k]), 4),
                         "lo": round(float(dd["penalty_ci"][0][k]), 4), "hi": round(float(dd["penalty_ci"][1][k]), 4)})
        ref_line(ax, 0.0); ax.set_ylim(*fit(allv, pad=0.06)); lead(ax, days, ticks=(1, 3, 5, 7, 10))
        ax.set_ylabel("Error beyond − within the record (σ)")
        P.panel(ax, "d", f"Warm records set in {rc['early'][1] + 1}–{rc['late'][1]}, by lead")
        extra.append([("line", UNSEEN_KW, f"Trained to {rc['early'][1]} or earlier (d)"), ("line", SEEN_KW, f"Trained through {rc['late'][1]} (d)")])
    key(fig, extra_rows=extra)
    save(fig, "supp_s22_record_matched", rows)


ALL = ["fig1_activity_information", "fig2_ratio_information", "supp_s1_ratio_information_z500", "fig3_skill", "fig4_energy", "fig5_balance",
       "fig6_consensus", "fig7_tails", "fig8_triptych", "fig9_hmas", "supp_s2_regional_z500", "supp_s3_hmas_corr", "supp_s4_balance_leads",
       "supp_s5_consensus_t", "supp_s6_events", "supp_s7_hmas_days", "supp_s8_weights", "supp_s9_t2m", "supp_s10_t850", "supp_s11_rmse_all",
       "supp_s12_regional_t", "supp_ceiling", "supp_tc", "supp_rain_wind", "supp_s16_maps", "supp_s17_ensembles", "supp_s18_ke_spectra", "supp_s19_consensus_dates",
       "supp_s20_theory_tests", "supp_s21_ensemble_means", "supp_s22_record_matched"]

# ------------------------------------------------------------------------------------------------ entry points (package)
def configure(cfg):
    """Point every figure module at the results, fonts and Natural Earth folders of the settings."""
    global A, G, OUT, TC_DIR, RUN_DIR
    lay = cfg.layout
    A, G, OUT = lay.aggregate_a, lay.genesis, lay.figures
    TC_DIR, RUN_DIR = lay.events_a_tc, lay.run_a_files
    V.A, V.G, V.CONSENSUS_DIR = A, G, lay.consensus_inits
    V4.OUT, V4.MAPS_DIR, V4.NE = OUT, lay.maps_crops, cfg.paths.natural_earth
    P.FONT_DIR = str(cfg.paths.fonts or "")
    OUT.mkdir(parents=True, exist_ok=True)


def setup():
    """The figure style, applied in the order the paper's figure code applied it on import."""
    import glob as _glob, warnings as _warnings
    if not _glob.glob(f"{P.FONT_DIR}/*.ttf"):
        _warnings.warn("Liberation Sans not found (settings paths.fonts; `wxfidelity prepare fonts`): text falls back to "
                       "DejaVu Sans and figure layout differs from the paper's", stacklevel=2)
    S.apply()
    P.apply()
    mpl.rcParams.update(V5_RC)


def draw(cfg, names=None):
    """Draw the named figures (default: all) into results/figures_e (PDF, PNG, TIFF, source-data CSV)."""
    configure(cfg); setup()
    done = []
    for target in (names or ALL):
        if target not in ALL:
            raise ValueError(f"unknown figure {target!r}; known: {', '.join(ALL)}")
        if target == "supp_s16_maps" and not (V4.NE and (Path(V4.NE) / "ne_50m_coastline.geojson").exists()):
            raise FileNotFoundError("the event maps need the Natural Earth layers in settings paths.natural_earth "
                                    "(`wxfidelity prepare natural-earth`)")
        if target in FROM_FIELDS and not (A.parent / "aggregate_b" / FROM_FIELDS[target][0]).exists():
            # the two figures of the analyses that read the forecast fields: skipped in a draw of everything
            if names:
                raise FileNotFoundError(f"{target} needs aggregate_b/{FROM_FIELDS[target][0]} ({FROM_FIELDS[target][1]})")
            print(f"{target} skipped: no aggregate_b/{FROM_FIELDS[target][0]} ({FROM_FIELDS[target][1]})", flush=True); continue
        globals()[target](); done.append(target); print(target, "done", flush=True)
    return done


FROM_FIELDS = {"supp_s21_ensemble_means": ("ensemble_mean_tables.json", "`wxfidelity ensemble-mean`, then `wxfidelity tables`"),
               "supp_s22_record_matched": ("record_tables.json", "`wxfidelity record`, then `wxfidelity tables`")}
