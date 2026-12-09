#!/usr/bin/env python3
"""Figures and tables of the VMTK vs thalweg comparison with the two prunings (NEXT.md 7.8), for analisys/results/<date>_vmtk-vs-thalweg-wall/.

    python statistics_scripts/plots/report_vmtk_vs_thalweg_wall.py --date 2026-11-16 [--force]

The same analyses as report_vmtk_vs_thalweg.py, with a third run: thalweg with `trace.prune: "wall"`
(label `thalwegwall`, configs/thalweg/*_wall_config.json) next to thalweg with `"auto"` (= length pruning
for vessels and airways, label `thalweg`) and VMTK. Reads only the files in
analisys/extractions/<date>_vmtk-vs-thalweg-wall/, written on the server by statistics_scripts/ with
configs/analysis/server_wall.json:
  centerline_comparison.xlsx            compare_centerlines.py, reference (a) = 01_preprocessed.vtk
  centerline_comparison_thalwegref.xlsx compare_centerlines.py --reference-surfaces (the surfaces of
                                        2026-11-12: the boundary does not depend on the pruning), reference (b)
  crossings_by_radius.xlsx              crossings_by_radius.py
Writes figures/*.png and tables.md (every number of REPORT.md, with its source file) into
analisys/results/<date>_vmtk-vs-thalweg-wall/. REPORT.md is written by hand from them. A non-empty figures/
folder is not overwritten (--force).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt                                           # noqa: E402
import numpy as np                                                         # noqa: E402
import pandas as pd                                                        # noqa: E402

import report_vmtk_vs_thalweg as R                                         # noqa: E402  (helpers, style)
from report_vmtk_vs_thalweg import (ANALISYS, INK, MUTED, SLICE_BINS, STRUCTURES, SURFACE, boxes, finish,  # noqa: E402
                                    iqr, pvalue)

PIPES = ("vmtk", "thalweg", "thalwegwall")
NAME = {"vmtk": "VMTK", "thalweg": "thalweg, auto", "thalwegwall": "thalweg, wall"}
COLOR = {"vmtk": "#2a78d6", "thalweg": "#eb6834", "thalwegwall": "#7b4fc4"}
NEW, OLD = "thalwegwall", "thalweg"                                        # wall vs auto


# --------------------------------------------------------------------------- figures
def legend(fig, pipes=PIPES):
    fig.legend(handles=[plt.Line2D([], [], color=COLOR[p], lw=6, label=NAME[p]) for p in pipes],
               loc="upper right", ncol=len(pipes))


def grouped(df, panels, path, title, pipes=PIPES, ncols=None, top=0.88):
    """One panel per metric; per structure one box per run."""
    ncols = ncols or len(panels)
    nrows = -(-len(panels) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.4 * ncols, 3.9 * nrows), squeeze=False)
    w = len(pipes) + 1
    for ax, (metric, ylabel, k) in zip(axes.flat, panels):
        pos, data, colors = [], [], []
        for i, st in enumerate(STRUCTURES):
            g = df[df.structure == st]
            for j, p in enumerate(pipes):
                pos.append(i * w + j)
                data.append(pd.to_numeric(g[f"{metric}_{p}"], errors="coerce").dropna().to_numpy() * k)
                colors.append(COLOR[p])
        boxes(ax, data, pos, colors)
        ax.set_xticks([i * w + (len(pipes) - 1) / 2 for i in range(3)], STRUCTURES)
        ax.set_ylabel(ylabel)
    for ax in list(axes.flat)[len(panels):]:
        ax.axis("off")
    legend(fig, pipes)
    finish(fig, path, title, legend=False, top=top)


def kept_figure(a, path):
    """What wall pruning takes away from the auto tree, per structure, and the surface it leaves unreached."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    ratios = [("leaves", "terminal branches kept (%)"), ("length_mm", "centerline length kept (%)")]
    for ax, (m, ylabel) in zip(axes[:2], ratios):
        data = [(a[a.structure == st][f"{m}_{NEW}"] / a[a.structure == st][f"{m}_{OLD}"]).dropna() * 100
                for st in STRUCTURES]
        boxes(ax, data, range(1, 4), [COLOR[NEW]] * 3)
        ax.set_xticks(range(1, 4), STRUCTURES)
        ax.set_ylabel(ylabel)
        ax.axhline(100, color=MUTED, lw=0.8)
    pos, data, colors = [], [], []
    for i, st in enumerate(STRUCTURES):
        for j, p in enumerate(PIPES):
            pos.append(i * 4 + j)
            data.append(a[a.structure == st][f"missing_area_pct_{p}"].dropna())
            colors.append(COLOR[p])
    boxes(axes[2], data, pos, colors)
    axes[2].set_xticks([i * 4 + 1 for i in range(3)], STRUCTURES)
    axes[2].set_ylabel("surface not reached (%)")
    axes[2].set_yscale("symlog", linthresh=0.1)
    axes[2].set_ylim(0, None)
    legend(fig)
    finish(fig, path, "What wall pruning removes (one value per patient and structure)", legend=False, top=0.88)


def agreement_figure(a, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    w = 4
    panels = [("VMTK length within thalweg (%)", [("matched_vmtk_in_thalweg", OLD), ("matched_vmtk_in_thalwegwall", NEW)]),
              ("thalweg length within VMTK (%)", [("matched_thalweg_in_vmtk", OLD), ("matched_thalwegwall_in_vmtk", NEW)]),
              ("length within the other thalweg run (%)",
               [("matched_thalwegwall_in_thalweg", "wall in auto"), ("matched_thalweg_in_thalwegwall", "auto in wall")])]
    cmap = {"wall in auto": "#a58bdc", "auto in wall": "#f0a37f", OLD: COLOR[OLD], NEW: COLOR[NEW]}
    for ax, (ylabel, cols) in zip(axes, panels):
        pos, data, colors = [], [], []
        for i, st in enumerate(STRUCTURES):
            for j, (c, key) in enumerate(cols):
                pos.append(i * w + j)
                data.append(a[a.structure == st][c].dropna() * 100)
                colors.append(cmap[key])
        boxes(ax, data, pos, colors)
        ax.set_xticks([i * w + 0.5 for i in range(3)], STRUCTURES)
        ax.set_ylabel(ylabel)
    axes[2].legend(handles=[plt.Line2D([], [], color=cmap[k], lw=6, label=k) for k in ("wall in auto", "auto in wall")],
                   loc="lower left")
    axes[0].legend(handles=[plt.Line2D([], [], color=COLOR[p], lw=6, label=NAME[p]) for p in (OLD, NEW)], loc="lower left")
    finish(fig, path, "Agreement of the centerlines (one value per patient and structure)", legend=False, top=0.88)


def precision_figure(a, b, path):
    fig, axes = plt.subplots(1, 4, figsize=(17, 3.9))
    axes[1].sharey(axes[0])
    axes[3].sharey(axes[2])
    panels = [(a, "abs_radius_err_median", "|radius error| (%)", "(a) 01_preprocessed.vtk"),
              (b, "abs_radius_err_median", "|radius error| (%)", "(b) thalweg boundary"),
              (a, "offset_rel_median", "centering offset / radius (%)", "(a) 01_preprocessed.vtk"),
              (b, "offset_rel_median", "centering offset / radius (%)", "(b) thalweg boundary")]
    for ax, (df, m, ylabel, title) in zip(axes, panels):
        pos, data, colors = [], [], []
        for i, st in enumerate(STRUCTURES):
            for j, p in enumerate(PIPES):
                pos.append(i * 4 + j)
                data.append(df[df.structure == st][f"{m}_{p}"].dropna() * 100)
                colors.append(COLOR[p])
        boxes(ax, data, pos, colors)
        ax.set_xticks([i * 4 + 1 for i in range(3)], STRUCTURES)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
    legend(fig)
    finish(fig, path, "Local precision against the two references (lower is better)", legend=False, top=0.86)


def by_slice_figure(a, path):
    """Leaves kept by wall pruning, and unreached surface of auto and wall, by slice spacing."""
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    x = np.arange(len(SLICE_BINS[1]))
    mk = dict(zip(STRUCTURES, ("o", "s", "^")))
    for st in STRUCTURES:
        g = a[a.structure == st]
        kept = (g[f"leaves_{NEW}"] / g[f"leaves_{OLD}"] * 100).groupby(g.sbin, observed=False).median()
        axes[0].plot(x, kept.to_numpy(), marker=mk[st], color=COLOR[NEW], lw=1.5, label=st)
    axes[0].set_ylabel("terminal branches kept by wall (%)")
    axes[0].legend()
    for ax, p in zip(axes[1:], (OLD, NEW)):
        for st in STRUCTURES:
            g = a[a.structure == st]
            v = g[f"missing_area_pct_{p}"].groupby(g.sbin, observed=False).median()
            ax.plot(x, v.to_numpy(), marker=mk[st], color=COLOR[p], lw=1.5, label=st)
        ax.set_ylabel("surface not reached (%)")
        ax.set_title(NAME[p], loc="left", fontsize=10)
        ax.legend()
    for ax in axes:
        ax.set_xticks(x, SLICE_BINS[1])
        ax.set_xlabel("slice spacing (mm)")
    finish(fig, path, "By slice spacing (median per bin)", legend=False, top=0.9)


def crossings_figure(sm, ag, path):
    """Prevalence by radius bin at min depth 0 and 9 mm, three runs, with kappa wall vs auto."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), sharey="row")
    radii = ["<1", "1-2", ">2", "any"]
    for row, depth in enumerate((0, 9)):
        for ax, st in zip(axes[row], STRUCTURES):
            x = np.arange(len(radii))
            q = lambda r, **kw: (sm.structure == st) & (sm.contact == "any") & (sm.radius == r) & (sm.min_depth_mm == depth)  # noqa: E731
            for j, p in enumerate(PIPES):
                v = [sm[q(r) & (sm.pipeline == p)].prevalence_pct.iloc[0] for r in radii]
                ax.bar(x + (j - 1) * 0.27, v, 0.26, color=COLOR[p], edgecolor=SURFACE, linewidth=2)
            for xi, r in zip(x, radii):
                k = ag[(ag.structure == st) & (ag.contact == "any") & (ag.radius == r) & (ag.min_depth_mm == depth)
                       & (ag.pair == "thalweg-thalwegwall")]
                kv = k.kappa_presence.iloc[0] if len(k) else np.nan
                top = sm[q(r)].prevalence_pct.max()
                ax.text(xi, top + 2, f"κ {kv:.2f}" if pd.notna(kv) else "κ –", ha="center", fontsize=8, color=MUTED)
            ax.set_xticks(x, [f"r {r}" if r != "any" else "any r" for r in radii])
            ax.set_title(f"{st}, depth ≥ {depth} mm", loc="left", fontsize=10)
            ax.set_ylim(0, 105)
        axes[row][0].set_ylabel("patients with ≥ 1 crossing (%)")
    legend(fig)
    finish(fig, path, "Crossings by vessel radius and depth (all datasets; κ = auto vs wall, presence per patient)",
           legend=False, top=0.9)


# --------------------------------------------------------------------------- tables
GROUPS = {
    "tree": [("missing_area_pct", "surface not reached (%)", 1, True),
             ("length_mm", "total length (m)", 0.001, None),
             ("leaves", "terminal branches", 1, None),
             ("groups", "branch groups", 1, None),
             ("max_generation", "maximum generation", 1, None),
             ("path_max_mm", "path root → farthest tip (mm)", 1, None),
             ("path_p90_mm", "path root → tip, p90 (mm)", 1, None),
             ("radius_min_mm", "smallest radius (mm)", 1, None),
             ("radius_p05_mm", "radius, 5th percentile (mm)", 1, None)],
    "shape": [("spur_frac", "terminal spurs, new definition (%)", 100, True),
              ("short_leaf_frac", "terminal spurs, old definition (%)", 100, True),
              ("curvature_median", "curvature (rad/mm)", 1, True),
              ("time_s", "run time per structure (s)", 1, True)],
    "precision": [("offset_rel_median", "centering offset / radius (%)", 100, True),
                  ("offset_mm_median", "centering offset (mm)", 1, True),
                  ("abs_radius_err_median", "radius error, absolute (%)", 100, True),
                  ("radius_err_median", "radius error, signed (%)", 100, None),
                  ("outside_frac", "length outside the surface (%)", 100, True)],
}


def three_table(df, metrics, out):
    out.append("| metric | VMTK, median [IQR] | thalweg auto, median [IQR] | thalweg wall, median [IQR] | "
               "wall lower than auto | Wilcoxon p (wall vs auto) |")
    out.append("|---|---|---|---|---|---|")
    for m, name, k, lower_better in metrics:
        v, t, w = (pd.to_numeric(df[f"{m}_{p}"], errors="coerce") for p in PIPES)
        ok = t.notna() & w.notna()
        lower = f"{100 * (w < t)[ok].mean():.0f} %" if lower_better is not None else ""
        out.append(f"| {name} | {iqr(v, k)} | {iqr(t, k)} | {iqr(w, k)} | {lower} | {pvalue(t, w)} |")


def tables(a, b, sm, ag, dropped, ext):
    src = lambda f: f"*Source: `analisys/extractions/{ext}/{f}`*"          # noqa: E731
    cc = src("centerline_comparison.xlsx") + ", sheet `per_structure` (`statistics_scripts/compare_centerlines.py`)"
    out = [f"# Tables: VMTK vs thalweg, length and wall pruning ({ext})", "",
           "Generated by `statistics_scripts/plots/report_vmtk_vs_thalweg_wall.py`. Medians over patient × structure, "
           "[interquartile range]. *auto* = `trace.prune: \"auto\"` (length pruning on vessels and airways); "
           "*wall* = `trace.prune: \"wall\"`. *wall lower than auto* = share of cases where the wall value is lower "
           "(only for measures where lower is better). Wilcoxon signed-rank test on the same cases.", ""]

    out += ["## T1. Cohort", "", cc, "",
            "| dataset | artery | veins | airways | slice spacing, median [range] (mm) |", "|---|---|---|---|---|"]
    for ds, g in a.groupby("dataset"):
        n = g.groupby("structure").size()
        out.append(f"| {ds} | {n.get('artery', 0)} | {n.get('veins', 0)} | {n.get('airways', 0)} | "
                   f"{g.slice_mm.median():.2f} [{g.slice_mm.min():.2f}–{g.slice_mm.max():.2f}] |")
    n = a.groupby("structure").size()
    out.append(f"| **all** | {n['artery']} | {n['veins']} | {n['airways']} | {a.slice_mm.median():.2f} |")

    out += ["", "## T2. What wall pruning removes from the auto tree", "", cc, "",
            "| structure | terminal branches kept, median [IQR] (%) | length kept, median [IQR] (%) | "
            "branch groups kept (%) | auto → wall: terminal branches (median) | auto → wall: length (m, median) | "
            "length removed (mm, median) | of it on VMTK's tree (%, median [IQR]) |",
            "|---|---|---|---|---|---|---|---|"]
    for st in STRUCTURES:
        g = a[a.structure == st]
        removed = g[f"length_mm_{OLD}"] - g[f"length_mm_{NEW}"]
        on_vmtk = (g.matched_vmtk_in_thalweg - g.matched_vmtk_in_thalwegwall) * g.length_mm_vmtk
        out.append(f"| {st} | {iqr(g[f'leaves_{NEW}'] / g[f'leaves_{OLD}'], 100, '{:.1f}')} | "
                   f"{iqr(g[f'length_mm_{NEW}'] / g[f'length_mm_{OLD}'], 100, '{:.1f}')} | "
                   f"{iqr(g[f'groups_{NEW}'] / g[f'groups_{OLD}'], 100, '{:.1f}')} | "
                   f"{g[f'leaves_{OLD}'].median():.0f} → {g[f'leaves_{NEW}'].median():.0f} | "
                   f"{g[f'length_mm_{OLD}'].median() / 1000:.2f} → {g[f'length_mm_{NEW}'].median() / 1000:.2f} | "
                   f"{removed.median():.0f} | {iqr(on_vmtk / removed, 100, '{:.0f}')} |")
    out.append("")
    out.append("*Length removed* = auto's length − wall's length. *On VMTK's tree* = the drop in "
               "`matched_vmtk_in_thalweg` (share of VMTK's length lying within the matching distance of thalweg) "
               "× VMTK's length, divided by the length removed: the part of what wall pruning removes that VMTK "
               "also has. The matching distance is that of `compare_centerlines.py`, so this is approximate.")

    out += ["", "## T3. Agreement between the centerlines", "", cc, "",
            "| structure | measure | wall | auto |", "|---|---|---|---|"]
    for st in STRUCTURES:
        g = a[a.structure == st]
        for label, cw, ca, k, fmt in [("VMTK length within thalweg (%)", "matched_vmtk_in_thalwegwall", "matched_vmtk_in_thalweg", 100, "{:.1f}"),
                                      ("thalweg length within VMTK (%)", "matched_thalwegwall_in_vmtk", "matched_thalweg_in_vmtk", 100, "{:.1f}"),
                                      ("distance VMTK → thalweg, median (mm)", "dist_median_vmtk_to_thalwegwall", "dist_median_vmtk_to_thalweg", 1, "{:.3f}"),
                                      ("distance thalweg → VMTK, p95 (mm)", "dist_p95_thalwegwall_to_vmtk", "dist_p95_thalweg_to_vmtk", 1, "{:.2f}")]:
            out.append(f"| {st} | {label} | {iqr(g[cw], k, fmt)} | {iqr(g[ca], k, fmt)} |")
        out.append(f"| {st} | wall's length within auto (%) | {iqr(g.matched_thalwegwall_in_thalweg, 100, '{:.2f}')} | |")
        out.append(f"| {st} | auto's length within wall (%) | | {iqr(g.matched_thalweg_in_thalwegwall, 100, '{:.1f}')} |")

    for title, group, df, source in [
            ("T4. Completeness and depth", "tree", a, cc),
            ("T5. Spurs, smoothness, run time", "shape", a, cc),
            ("T6a. Local precision against reference (a) `01_preprocessed.vtk`", "precision", a, cc),
            ("T6b. Local precision against reference (b) thalweg's own boundary", "precision", b,
             src("centerline_comparison_thalwegref.xlsx") + ", sheet `per_structure` (`compare_centerlines.py --reference-surfaces`, "
             "the surfaces of 2026-11-12)")]:
        out += ["", f"## {title}", "", source, ""]
        for st in STRUCTURES:
            out += [f"### {st} (n = {(df.structure == st).sum()})", ""]
            three_table(df[df.structure == st], GROUPS[group], out)
            out.append("")

    out += ["## T7. By slice spacing", "", cc, "",
            "| structure | slice (mm) | n | terminal branches kept (%) | unreached surface auto (%) | "
            "unreached surface wall (%) | spurs auto (%) | spurs wall (%) |", "|---|---|---|---|---|---|---|---|"]
    for st in STRUCTURES:
        for sb in SLICE_BINS[1]:
            g = a[(a.structure == st) & (a.sbin == sb)]
            if not len(g):
                continue
            out.append(f"| {st} | {sb} | {len(g)} | {iqr(g[f'leaves_{NEW}'] / g[f'leaves_{OLD}'], 100, '{:.1f}')} | "
                       f"{iqr(g[f'missing_area_pct_{OLD}'])} | {iqr(g[f'missing_area_pct_{NEW}'])} | "
                       f"{iqr(g[f'spur_frac_{OLD}'], 100)} | {iqr(g[f'spur_frac_{NEW}'], 100)} |")

    out += ["", "## T8. By dataset", "", cc, "",
            "| structure | dataset | n | terminal branches kept (%) | unreached surface auto (%) | "
            "unreached surface wall (%) | spurs auto (%) | spurs wall (%) |", "|---|---|---|---|---|---|---|---|"]
    for st in STRUCTURES:
        for ds, g in a[a.structure == st].groupby("dataset"):
            out.append(f"| {st} | {ds} | {len(g)} | {iqr(g[f'leaves_{NEW}'] / g[f'leaves_{OLD}'], 100, '{:.1f}')} | "
                       f"{iqr(g[f'missing_area_pct_{OLD}'])} | {iqr(g[f'missing_area_pct_{NEW}'])} | "
                       f"{iqr(g[f'spur_frac_{OLD}'], 100)} | {iqr(g[f'spur_frac_{NEW}'], 100)} |")

    out += ["", "## T9. Crossings by vessel radius and depth past the fissure", "",
            src("crossings_by_radius.xlsx") + ", sheets `summary` and `agreement`, rows `dataset = all` "
            "(`statistics_scripts/crossings_by_radius.py`). Prevalence = patients with ≥ 1 crossing; κ = Cohen's kappa on "
            "presence per patient, wall vs auto and each vs VMTK; exact = patients with the same count, wall vs auto.", "",
            "| structure | radius | min depth (mm) | VMTK | auto | wall | exact count wall vs auto (%) | κ wall vs auto | "
            "κ VMTK vs auto | κ VMTK vs wall |", "|---|---|---|---|---|---|---|---|---|---|"]

    def kap(q, pair):
        r = ag[q & (ag.pair == pair)]
        return "–" if r.kappa_presence.isna().all() else f"{r.kappa_presence.iloc[0]:.2f}"

    for st in STRUCTURES + ("any",):
        for r in ("any", "<1", "1-2", ">2"):
            for d in (0, 5, 9, 20):
                q = (sm.structure == st) & (sm.contact == "any") & (sm.radius == r) & (sm.min_depth_mm == d)
                prev = [sm[q & (sm.pipeline == p)].prevalence_pct.iloc[0] for p in PIPES]
                qa = (ag.structure == st) & (ag.contact == "any") & (ag.radius == r) & (ag.min_depth_mm == d)
                exact = ag[qa & (ag.pair == "thalweg-thalwegwall")].exact_count_match_pct.iloc[0]
                out.append(f"| {st} | {r} | {d} | {prev[0]:.1f} % | {prev[1]:.1f} % | {prev[2]:.1f} % | {exact:.1f} | "
                           f"{kap(qa, 'thalweg-thalwegwall')} | {kap(qa, 'vmtk-thalweg')} | {kap(qa, 'vmtk-thalwegwall')} |")
    out += ["", "### Per contact, any radius", "",
            "| structure | contact | min depth (mm) | VMTK | auto | wall | κ wall vs auto |", "|---|---|---|---|---|---|---|"]
    for st in STRUCTURES + ("any",):
        for c in ("R-HIF", "R-UOIF", "R-LOIF", "L-major"):
            for d in (0, 9, 20):
                q = (sm.structure == st) & (sm.contact == c) & (sm.radius == "any") & (sm.min_depth_mm == d)
                prev = [sm[q & (sm.pipeline == p)].prevalence_pct.iloc[0] for p in PIPES]
                qa = (ag.structure == st) & (ag.contact == c) & (ag.radius == "any") & (ag.min_depth_mm == d)
                out.append(f"| {st} | {c} | {d} | {prev[0]:.1f} % | {prev[1]:.1f} % | {prev[2]:.1f} % | "
                           f"{kap(qa, 'thalweg-thalwegwall')} |")
    out += ["", "### Crossings not counted (sheet `dropped`)", "", "| pipeline | reason | crossings |", "|---|---|---|"]
    for (pl, reason), n in dropped.groupby(["pipeline", "reason"]).crossings.sum().items():
        out.append(f"| {pl} | {reason} | {n} |")
    return "\n".join(out) + "\n"


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--date", required=True)
    ap.add_argument("--force", action="store_true")
    args = ap.parse_args()
    ext = f"{args.date}_vmtk-vs-thalweg-wall"
    src, out = ANALISYS / "extractions" / ext, ANALISYS / "results" / ext
    figures = out / "figures"
    if figures.exists() and any(figures.iterdir()) and not args.force:
        raise SystemExit(f"{figures} is not empty (--force)")
    figures.mkdir(parents=True, exist_ok=True)

    a = pd.read_excel(src / "centerline_comparison.xlsx", "per_structure")
    b = pd.read_excel(src / "centerline_comparison_thalwegref.xlsx", "per_structure")
    for df in (a, b):
        df["sbin"] = pd.cut(df.slice_mm, SLICE_BINS[0], labels=SLICE_BINS[1])
    sm, ag, dropped = (pd.read_excel(src / "crossings_by_radius.xlsx", sh) for sh in ("summary", "agreement", "dropped"))
    sm, ag = sm[sm.dataset == "all"], ag[ag.dataset == "all"]

    kept_figure(a, figures / "wall_removes.png")
    agreement_figure(a, figures / "agreement.png")
    grouped(a, [("leaves", "terminal branches", 1), ("length_mm", "total centerline length (m)", 0.001),
                ("max_generation", "maximum generation", 1)], figures / "tree_size.png", "Tree size")
    grouped(a, [("spur_frac", "terminal spurs, new definition (%)", 100),
                ("short_leaf_frac", "terminal spurs, old definition (%)", 100),
                ("curvature_median", "curvature (rad/mm)", 1)], figures / "spurs_curvature.png",
            "Terminal spurs and smoothness (lower is better)")
    precision_figure(a, b, figures / "precision_two_references.png")
    by_slice_figure(a, figures / "by_slice.png")
    crossings_figure(sm, ag, figures / "crossings_by_radius.png")
    (out / "tables.md").write_text(tables(a, b, sm, ag, dropped, ext))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
