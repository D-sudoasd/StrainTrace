"""Combine an approved results cover with frame-order strain and linear-fit pages."""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
import numpy as np
import pandas as pd
from pypdf import PdfWriter

from .thermal_checks import publish_new, verify_run

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
from matplotlib.ticker import MaxNLocator


def fit_series(run):
    verify_run(run)
    cfg = json.loads((run / "config.json").read_text(encoding="utf-8-sig"))
    window = cfg.get("report", {}).get("window", cfg["windows"][0]["name"])
    frames = pd.read_csv(
        run / "frames.csv",
        dtype={"id": str},
        keep_default_na=False,
        na_values={"microstrain": [""]},
    )
    fits = pd.read_csv(
        run / "fits.csv",
        dtype={"id": str, "window": str},
        keep_default_na=False,
        na_values={"R2": [""]},
    )
    rows = fits[fits.window == window].set_index("id", verify_integrity=True)
    panels = {}
    extents = {}
    for v in cfg["directions"]:
        ident = v["id"]
        if ident not in rows.index:
            continue
        row = rows.loc[ident]
        h = frames[frames.id == ident].sort_values("frame")
        if h.frame.duplicated().any():
            raise ValueError(f"Duplicate frame IDs for {ident}")
        good = (
            h.frame.between(row.first_frame, row.last_frame)
            & h.temperature_C.between(row.Tmin_C, row.Tmax_C)
            & h.microstrain.notna()
        )
        x = h.loc[good, "temperature_C"].to_numpy()
        y = h.loc[good, "microstrain"].to_numpy()
        if len(x) != row.n or len(x) < 3:
            raise ValueError(f"Fit frame set differs for {ident} / {window}")
        m, b = np.polyfit(x, y, 1)
        np.testing.assert_allclose(
            [m, b],
            [row.CTE_micro_per_K, row.intercept_microstrain],
            rtol=1e-8,
            atol=1e-6,
        )
        ss = np.sum((y - y.mean()) ** 2)
        r2 = 1 - np.sum((y - (m * x + b)) ** 2) / ss if ss else np.nan
        np.testing.assert_allclose(r2, row.R2, atol=1e-7, equal_nan=True)
        title = v.get("display_name", v["sample"])
        legend = v["direction"]
        if any(series[0] == legend for series in panels.get(title, [])):
            title = f"{title} · {ident}"
        ends = np.array([min(x), max(x)])
        fitted = (row.CTE_micro_per_K * ends + row.intercept_microstrain) / 1e4
        panels.setdefault(title, []).append(
            (legend, h.temperature_C, h.microstrain.where(good) / 1e4, ends, fitted)
        )
        limits = [
            min(0.0, y.min() / 1e4, fitted.min()),
            max(0.0, y.max() / 1e4, fitted.max()),
        ]
        extents.setdefault(title, []).extend(limits)
    if not panels:
        raise ValueError(f"No results for {window}")
    return cfg, panels, extents, window


def curve_report(run, cover, output):
    if Path(cover).resolve() == Path(output).resolve():
        raise ValueError("Provide separate filenames for the summary and curve report")
    cfg, panels, extents, window = fit_series(Path(run))
    colors = ("#167277", "#bb6331", "#8150a5", "#466aa2", "#697532")
    # Give equivalent direction sets a common scale, including across pages.
    groups = {
        title: tuple(sorted(s[0] for s in group)) for title, group in panels.items()
    }
    ylimits = {}
    for key in set(groups.values()):
        ys = [v for title in panels if groups[title] == key for v in extents[title]]
        lo, hi = min(ys), max(ys)
        pad = (hi - lo) * 0.035 if hi > lo else 0.001
        ylimits[key] = MaxNLocator(nbins=6, min_n_ticks=3).tick_values(
            lo - pad, hi + pad
        )
    ends = np.concatenate([s[3] for group in panels.values() for s in group])
    xticks = MaxNLocator(nbins=7).tick_values(min(ends), max(ends))
    channels = cfg.get("alignment", {}).get("channels", [])
    source = "、".join(channels)
    xlabel = (
        source + ("平均温度" if len(channels) > 1 else "温度")
        if channels
        else "样品温度"
    ) + "（°C）"
    plt.rcParams.update(
        {
            "font.family": "Microsoft YaHei",
            "pdf.fonttype": 42,
            "axes.unicode_minus": False,
        }
    )
    with TemporaryDirectory() as tmp:
        curvefile = Path(tmp) / "curves.pdf"
        with PdfPages(curvefile) as pdf:
            for fit in (False, True):
                for first in range(0, len(panels), 8):
                    titles = list(panels)[first : first + 8]
                    columns = 2 if len(titles) > 1 else 1
                    nr = math.ceil(len(titles) / columns)
                    fig, axes = plt.subplots(
                        nr, columns, squeeze=False, figsize=(8.27, 11.69)
                    )
                    fig.subplots_adjust(
                        left=0.125,
                        right=0.95,
                        bottom=0.10,
                        top=0.85,
                        hspace=0.57,
                        wspace=0.30,
                    )
                    fig.text(
                        0.07,
                        0.95,
                        "工程应变与温度的线性拟合" if fit else "工程应变随温度的变化",
                        size=18,
                        weight="bold",
                        color="#1c343d",
                    )
                    sub = (
                        f"散点为逐帧方向平均应变，直线为{window}最小二乘拟合。"
                        if fit
                        else "各标距相对于自身首帧归一化，取同方向均值，按采集帧序连线。"
                    )
                    fig.text(0.07, 0.918, sub, size=9, color="#49656b")
                    fig.add_artist(
                        plt.Line2D(
                            [0.07, 0.94],
                            [0.905, 0.905],
                            transform=fig.transFigure,
                            color=colors[0],
                            lw=0.8,
                        )
                    )
                    for ax in axes.flat[len(titles) :]:
                        ax.set_visible(False)
                    for ax, title in zip(axes.flat, titles):
                        for j, (label, x, y, ends_i, pred) in enumerate(panels[title]):
                            color = colors[j % len(colors)]
                            if fit:
                                ax.scatter(
                                    x,
                                    y,
                                    s=7,
                                    marker=("o", "^", "s", "D")[j % 4],
                                    color=color,
                                    alpha=0.48,
                                    linewidths=0,
                                )
                                ax.plot(
                                    ends_i,
                                    pred,
                                    lw=1.25,
                                    color=color,
                                    ls=("-", "--", "-.", ":")[j % 4],
                                    label=label,
                                )
                            else:
                                ax.plot(x, y, color=color, lw=0.9, label=label)
                        ax.set_box_aspect(1.0 if nr <= 2 else 0.65)
                        ax.set_title(title, loc="left", weight="bold", size=11)
                        ax.grid(alpha=0.18)
                        ax.set_axisbelow(True)
                        yt = ylimits[groups[title]]
                        ax.set_yticks(yt)
                        ax.set_ylim(yt[0], yt[-1])
                        ax.set_xticks(xticks)
                        ax.set_xlim(xticks[0], xticks[-1])
                        ax.tick_params(labelsize=8)
                        ax.ticklabel_format(axis="y", style="plain", useOffset=False)
                        ax.legend(ncol=2, fontsize=8, frameon=False, loc="best")
                        ax.spines[["top", "right"]].set_visible(False)
                    fig.text(
                        0.035,
                        0.485,
                        r"工程应变 $\Delta L/L_0$（%）",
                        rotation=90,
                        ha="center",
                        size=11,
                    )
                    fig.text(0.53, 0.065, xlabel, ha="center", size=11)
                    pdf.savefig(fig)
                    plt.close(fig)
        staged = Path(tmp) / "complete.pdf"
        with PdfWriter() as writer:
            writer.append(str(cover))
            writer.append(str(curvefile))
            writer.add_metadata({"/Title": Path(output).stem})
            writer.write(str(staged))
        publish_new([(staged, output)])
