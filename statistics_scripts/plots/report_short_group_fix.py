#!/usr/bin/env python3
"""Figures and tables of the re-run after the short-group fix (NEXT.md 8), for
analisys/results/<date>_vmtk-vs-thalweg-wall/.

    python statistics_scripts/plots/report_short_group_fix.py --date 2026-12-14 [--force]

Four runs, from configs/analysis/server_2026-12.json:
  vmtk, thalwegwall           VMTK and thalweg with trace.prune "wall", re-run with the fix
                              (vescan-vmtk 1.1.1, vescan-field 1.1.4)
  vmtkold, thalwegwallold     the same two runs before the fix (2026-11-03 and 2026-11-16)
Part 1 measures the fix (each run against its own old run); part 2 is the VMTK vs thalweg wall
comparison on the new runs, with the old pair next to it where it helps.

Reads only analisys/extractions/<date>_vmtk-vs-thalweg-wall/, written on the server by:
  centerline_comparison.xlsx            compare_centerlines.py, reference (a) = 01_preprocessed.vtk
  centerline_comparison_thalwegref.xlsx compare_centerlines.py --reference-surfaces (thalweg's boundary
                                        of 2026-11-12), reference (b)
  crossings_by_radius.xlsx              crossings_by_radius.py
Writes figures/*.png and tables.md (every number of REPORT.md, with its source file) into
analisys/results/<date>_vmtk-vs-thalweg-wall/. REPORT.md is written by hand from them. A non-empty
figures/ folder is not overwritten (--force).
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import matplotlib.pyplot as plt                                           # noqa: E402
import numpy as np                                                         # noqa: E402
import pandas as pd                                                        # noqa: E402

from report_vmtk_vs_thalweg import (ANALISYS, MUTED, SLICE_BINS, STRUCTURES, SURFACE, boxes, finish,  # noqa: E402
                                    iqr, pvalue)

NEW = ("vmtk", "thalwegwall")
OLD = {"vmtk": "vmtkold", "thalwegwall": "thalwegwallold"}
NAME = {"vmtk": "VMTK", "thalwegwall": "thalweg wall", "vmtkold": "VMTK, before the fix",
        "thalwegwallold": "thalweg wall, before the fix"}
COLOR = {"vmtk": "#2a78d6", "thalwegwall": "#7b4fc4", "vmtkold": "#9cc3ee", "thalwegwallold": "#c3b0e6"}


def legend(fig, pipes=NEW, ncol=None):
    fig.legend(handles=[plt.Line2D([], [], color=COLOR[p], lw=6, label=NAME[p]) for p in pipes],
               loc="upper right", ncol=ncol or len(pipes))


def num(s):
    return pd.to_numeric(s, errors="coerce")


# --------------------------------------------------------------------------- figures, part 1: the fix
def fix_figure(a, path):
    """Per run and structure: groups added (%), length added (%), change in crossings per case."""
    fig, axes = plt.subplots(1, 3, figsize=(14, 3.9))
    w = len(NEW) + 1
    for ax, (m, ylabel) in zip(axes[:2], [("groups", "branch groups added (%)"),
                                          ("length_mm", "tree length added (%)")]):
        pos, data, colors = [], [], []
        for i, st in enumerate(STRUCTURES):
            g = a[a.structure == st]
            for j, p in enumerate(NEW):
                pos.append(i * w + j)
                data.append(((num(g[f"{m}_{p}"]) / num(g[f"{m}_{OLD[p]}"]) - 1) * 100).dropna())
                colors.append(COLOR[p])
        boxes(ax, data, pos, colors)
        ax.set_xticks([i * w + 0.5 for i in range(3)], STRUCTURES)
        ax.set_ylabel(ylabel)
    ax = axes[2]
    cats = ["≤ −3", "−2", "−1", "0", "≥ +1"]
    x = np.arange(len(cats))
    for j, p in enumerate(NEW):
        d = (num(a[f"n_crossings_{p}"]) - num(a[f"n_crossings_{OLD[p]}"])).dropna()
        v = [(d <= -3).sum(), (d == -2).sum(), (d == -1).sum(), (d == 0).sum(), (d >= 1).sum()]
        v = np.array(v) / len(d) * 100
        ax.bar(x + (j - 0.5) * 0.4, v, 0.38, color=COLOR[p], edgecolor=SURFACE, linewidth=2)
        for xi, vi in zip(x, v):
            ax.text(xi + (j - 0.5) * 0.4, vi + 1.5, f"{vi:.1f}", ha="center", fontsize=7, color=MUTED)
    ax.set_xticks(x, cats)
    ax.set_xlabel("crossings after − before, per case")
    ax.set_ylabel("cases (%)")
    legend(fig)
    finish(fig, path, "What the fix changes (one value per patient and structure)", legend=False, top=0.88)


def crossings_type_figure(a, dropped, path):
    """Crossings before and after the fix, by type, and those dropped by crossings_by_radius."""
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.9))
    types = [("n_interlobar", "interlobar"), ("n_translobar", "translobar"), ("n_unclassified", "unclassified")]
    x = np.arange(len(types))
    order = [p for n in NEW for p in (OLD[n], n)]
    for j, p in enumerate(order):
        v = [num(a[f"{c}_{p}"]).sum() for c, _ in types]
        axes[0].bar(x + (j - 1.5) * 0.2, v, 0.19, color=COLOR[p], edgecolor=SURFACE, linewidth=1)
    axes[0].set_xticks(x, [t for _, t in types])
    axes[0].set_ylabel("crossings, all cases")
    reasons = sorted(dropped.reason.unique())
    x = np.arange(len(reasons))
    tot = dropped.groupby(["pipeline", "reason"]).crossings.sum()
    for j, p in enumerate(order):
        axes[1].bar(x + (j - 1.5) * 0.2, [tot.get((p, r), 0) for r in reasons], 0.19, color=COLOR[p],
                    edgecolor=SURFACE, linewidth=1)
    axes[1].set_xticks(x, [r.replace(" or ", " or\n").replace(" / ", " /\n") for r in reasons], fontsize=8)
    axes[1].set_ylabel("crossings not counted by radius")
    legend(fig, order, ncol=2)
    finish(fig, path, "Crossings before and after the fix", legend=False, top=0.8)


# --------------------------------------------------------------------------- figures, part 2: VMTK vs wall
def grouped(df, panels, path, title, pipes=NEW, top=0.88):
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.9), squeeze=False)
    w = len(pipes) + 1
    for ax, (metric, ylabel, k) in zip(axes.flat, panels):
        pos, data, colors = [], [], []
        for i, st in enumerate(STRUCTURES):
            g = df[df.structure == st]
            for j, p in enumerate(pipes):
                pos.append(i * w + j)
                data.append(num(g[f"{metric}_{p}"]).dropna().to_numpy() * k)
                colors.append(COLOR[p])
        boxes(ax, data, pos, colors)
        ax.set_xticks([i * w + (len(pipes) - 1) / 2 for i in range(3)], STRUCTURES)
        ax.set_ylabel(ylabel)
    legend(fig, pipes)
    finish(fig, path, title, legend=False, top=top)


def agreement_figure(a, path):
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))
    panels = [("matched_vmtk_in_thalwegwall", "VMTK length within thalweg wall (%)", 100),
              ("matched_thalwegwall_in_vmtk", "thalweg wall length within VMTK (%)", 100),
              ("dist_p95_thalwegwall_to_vmtk", "distance thalweg wall → VMTK, p95 (mm)", 1)]
    for ax, (c, ylabel, k) in zip(axes, panels):
        boxes(ax, [num(a[a.structure == st][c]).dropna() * k for st in STRUCTURES], range(1, 4), [COLOR["thalwegwall"]] * 3)
        ax.set_xticks(range(1, 4), STRUCTURES)
        ax.set_ylabel(ylabel)
    finish(fig, path, "Agreement of the centerlines, after the fix", legend=False, top=0.9)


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
            for j, p in enumerate(NEW):
                pos.append(i * 3 + j)
                data.append(num(df[df.structure == st][f"{m}_{p}"]).dropna() * 100)
                colors.append(COLOR[p])
        boxes(ax, data, pos, colors)
        ax.set_xticks([i * 3 + 0.5 for i in range(3)], STRUCTURES)
        ax.set_ylabel(ylabel)
        ax.set_title(title, loc="left", fontsize=10)
    legend(fig)
    finish(fig, path, "Local precision against the two references (lower is better)", legend=False, top=0.86)


def by_slice_figure(a, path):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.9), sharey=True)
    x = np.arange(len(SLICE_BINS[1]))
    mk = dict(zip(STRUCTURES, ("o", "s", "^")))
    for ax, p in zip(axes, NEW):
        for st in STRUCTURES:
            g = a[a.structure == st]
            v = num(g[f"missing_area_pct_{p}"]).groupby(g.sbin, observed=False).median()
            ax.plot(x, v.to_numpy(), marker=mk[st], color=COLOR[p], lw=1.5, label=st)
        ax.set_title(NAME[p], loc="left", fontsize=10)
        ax.set_xticks(x, SLICE_BINS[1])
        ax.set_xlabel("slice spacing (mm)")
        ax.legend()
    axes[0].set_ylabel("surface not reached (%)")
    axes[0].set_yscale("symlog", linthresh=0.1)
    finish(fig, path, "Surface not reached, by slice spacing (median per bin)", legend=False, top=0.88)


def crossings_figure(sm, ag, path):
    """Prevalence by radius at depth 0 and 9 mm, VMTK and wall after the fix; κ after (and before)."""
    fig, axes = plt.subplots(2, 3, figsize=(14, 6.6), sharey="row")
    radii = ["<1", "1-2", ">2", "any"]
    for row, depth in enumerate((0, 9)):
        for ax, st in zip(axes[row], STRUCTURES):
            x = np.arange(len(radii))
            q = lambda r: (sm.structure == st) & (sm.contact == "any") & (sm.radius == r) & (sm.min_depth_mm == depth)  # noqa: E731
            for j, p in enumerate(NEW):
                v = [sm[q(r) & (sm.pipeline == p)].prevalence_pct.iloc[0] for r in radii]
                ax.bar(x + (j - 0.5) * 0.38, v, 0.36, color=COLOR[p], edgecolor=SURFACE, linewidth=2)
            for xi, r in zip(x, radii):
                qa = (ag.structure == st) & (ag.contact == "any") & (ag.radius == r) & (ag.min_depth_mm == depth)
                kn = ag[qa & (ag.pair == "vmtk-thalwegwall")].kappa_presence.iloc[0]
                ko = ag[qa & (ag.pair == "vmtkold-thalwegwallold")].kappa_presence.iloc[0]
                top = sm[q(r) & sm.pipeline.isin(NEW)].prevalence_pct.max()
                ax.text(xi, top + 2, f"κ {kn:.2f}\n({ko:.2f})", ha="center", fontsize=7, color=MUTED)
            ax.set_xticks(x, [f"r {r}" if r != "any" else "any r" for r in radii])
            ax.set_title(f"{st}, depth ≥ {depth} mm", loc="left", fontsize=10)
            ax.set_ylim(0, 112)
        axes[row][0].set_ylabel("patients with ≥ 1 crossing (%)")
    legend(fig)
    finish(fig, path, "Crossings by vessel radius and depth (all datasets; κ = VMTK vs wall after the fix, "
           "before it in brackets)", legend=False, top=0.9)


# --------------------------------------------------------------------------- tables
FIX_METRICS = [("groups", "branch groups", 1, "{:.0f}"), ("leaves", "terminal branches", 1, "{:.0f}"),
               ("length_mm", "total length (mm)", 1, "{:.0f}"), ("max_generation", "maximum generation", 1, "{:.0f}"),
               ("spur_frac", "terminal spurs, new definition (%)", 100, "{:.2f}"),
               ("short_leaf_frac", "terminal spurs, old definition (%)", 100, "{:.2f}"),
               ("curvature_median", "curvature (rad/mm)", 1, "{:.4f}"),
               ("missing_area_pct", "surface not reached (%)", 1, "{:.3f}"),
               ("offset_rel_median", "centering offset / radius (%)", 100, "{:.2f}"),
               ("n_crossings", "crossings", 1, "{:.0f}"), ("n_interlobar", "interlobar", 1, "{:.0f}"),
               ("n_translobar", "translobar", 1, "{:.0f}"), ("n_unclassified", "unclassified", 1, "{:.0f}"),
               ("time_s", "run time per structure (s)", 1, "{:.0f}")]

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
              ("n_crossings", "crossings per case", 1, None),
              ("n_unclassified", "unclassified crossings per case", 1, True),
              ("time_s", "run time per structure (s)", 1, True)],
    "precision": [("offset_rel_median", "centering offset / radius (%)", 100, True),
                  ("offset_mm_median", "centering offset (mm)", 1, True),
                  ("abs_radius_err_median", "radius error, absolute (%)", 100, True),
                  ("radius_err_median", "radius error, signed (%)", 100, None),
                  ("outside_frac", "length outside the surface (%)", 100, True)],
}


def fix_table(a, out):
    out.append("| structure | metric | run | before, median | after, median | cases changed (%) | higher (%) | "
               "lower (%) | change when changed, median | Wilcoxon p |")
    out.append("|---|---|---|---|---|---|---|---|---|---|")
    for st in STRUCTURES:
        g = a[a.structure == st]
        for m, name, k, fmt in FIX_METRICS:
            for p in NEW:
                n, o = num(g[f"{m}_{p}"]) * k, num(g[f"{m}_{OLD[p]}"]) * k
                ok = n.notna() & o.notna()
                d = (n - o)[ok]
                ch = d[d.abs() > 1e-12]
                out.append(f"| {st} | {name} | {NAME[p]} | {fmt.format(o[ok].median())} | {fmt.format(n[ok].median())} | "
                           f"{100 * len(ch) / max(ok.sum(), 1):.1f} | {100 * (d > 1e-12).mean():.1f} | "
                           f"{100 * (d < -1e-12).mean():.1f} | {fmt.format(ch.median()) if len(ch) else '–'} | "
                           f"{pvalue(o, n)} |")


def two_table(df, metrics, out):
    out.append("| metric | VMTK, median [IQR] | thalweg wall, median [IQR] | wall lower than VMTK | Wilcoxon p | "
               "before the fix: VMTK | before the fix: wall |")
    out.append("|---|---|---|---|---|---|---|")
    for m, name, k, lower_better in metrics:
        v, w = num(df[f"{m}_vmtk"]), num(df[f"{m}_thalwegwall"])
        ok = v.notna() & w.notna()
        lower = f"{100 * (w < v)[ok].mean():.0f} %" if lower_better is not None else ""
        vo, wo = (iqr(df[f"{m}_{OLD[p]}"], k) if f"{m}_{OLD[p]}" in df else "–" for p in NEW)
        out.append(f"| {name} | {iqr(v, k)} | {iqr(w, k)} | {lower} | {pvalue(v, w)} | {vo} | {wo} |")


def tables(a, b, sm, ag, dropped, ext):
    src = lambda f: f"*Source: `analisys/extractions/{ext}/{f}`*"          # noqa: E731
    cc = src("centerline_comparison.xlsx") + ", sheet `per_structure` (`statistics_scripts/compare_centerlines.py`)"
    xr = src("crossings_by_radius.xlsx")
    out = [f"# Tables: the short-group fix, and VMTK vs thalweg wall after it ({ext})", "",
           "Generated by `statistics_scripts/plots/report_short_group_fix.py`. Runs of `configs/analysis/server_2026-12.json`: "
           "*VMTK* and *thalweg wall* after the fix (vescan-vmtk 1.1.1, vescan-field 1.1.4), and the same two runs before it "
           "(VMTK of 2026-11-03, thalweg wall of 2026-11-16). Medians over patient × structure, [interquartile range].", ""]

    out += ["## T1. Cohort", "", cc, "",
            "| dataset | artery | veins | airways | slice spacing, median [range] (mm) |", "|---|---|---|---|---|"]
    for ds, g in a.groupby("dataset"):
        n = g.groupby("structure").size()
        out.append(f"| {ds} | {n.get('artery', 0)} | {n.get('veins', 0)} | {n.get('airways', 0)} | "
                   f"{g.slice_mm.median():.2f} [{g.slice_mm.min():.2f}–{g.slice_mm.max():.2f}] |")
    n = a.groupby("structure").size()
    out.append(f"| **all** | {n['artery']} | {n['veins']} | {n['airways']} | {a.slice_mm.median():.2f} |")

    # ---- part 1
    out += ["", "# Part 1. What the fix changes", "",
            "## T2. The centerlines themselves", "", cc, "",
            "| structure | run | new within old, min (%) | old within new, min (%) | distance new → old, max over cases (mm) | "
            "distance old → new, max over cases (mm) |", "|---|---|---|---|---|---|"]
    for st in STRUCTURES:
        g = a[a.structure == st]
        for p in NEW:
            o = OLD[p]
            out.append(f"| {st} | {NAME[p]} | {100 * num(g[f'matched_{p}_in_{o}']).min():.2f} | "
                       f"{100 * num(g[f'matched_{o}_in_{p}']).min():.2f} | {num(g[f'dist_max_{p}_to_{o}']).max():.3g} | "
                       f"{num(g[f'dist_max_{o}_to_{p}']).max():.3g} |")
    out.append("")
    out.append("*Within* = share of the length lying within the matching distance of the other run "
               "(`matched_<a>_in_<b>`). The fix keeps the short internal groups that were dropped before, so the new "
               "tree has a little more centerline than the old one (distance new → old above 0). The other way:")
    for p in NEW:
        o = OLD[p]
        lost = num(a[f"dist_max_{o}_to_{p}"]) > 0.5
        leaf = lost & (num(a[f"leaves_{p}"]) < num(a[f"leaves_{o}"]))
        out.append(f"- {NAME[p]}: {lost.sum()} of {len(a)} cases have old centerline more than 0.5 mm from the new one; "
                   f"in {leaf.sum()} of them the new tree has fewer terminal branches.")

    out += ["", "## T3. Tree, shape and crossings, before and after the fix", "", cc, "",
            "*Cases changed* = cases where the value is not the same; *higher* / *lower* = share of all cases; "
            "*change when changed* = median of after − before over the changed cases.", ""]
    fix_table(a, out)

    out += ["", "## T4. Crossings by radius and depth, before and after the fix", "",
            xr + ", sheets `summary` and `agreement`, rows `dataset = all`. κ = Cohen's kappa on presence per patient; "
            "exact = patients with the same count.", "",
            "| structure | radius | min depth (mm) | VMTK before | VMTK after | κ | exact (%) | wall before | wall after | κ | exact (%) |",
            "|---|---|---|---|---|---|---|---|---|---|---|"]
    for st in STRUCTURES + ("any",):
        for r in ("any", "<1", "1-2", ">2"):
            for d in (0, 9):
                q = (sm.structure == st) & (sm.contact == "any") & (sm.radius == r) & (sm.min_depth_mm == d)
                qa = (ag.structure == st) & (ag.contact == "any") & (ag.radius == r) & (ag.min_depth_mm == d)
                cells = []
                for p in NEW:
                    pv = lambda x: sm[q & (sm.pipeline == x)].prevalence_pct.iloc[0]            # noqa: E731
                    row = ag[qa & (ag.pair == f"{p}-{OLD[p]}")]
                    k = row.kappa_presence.iloc[0]
                    cells += [f"{pv(OLD[p]):.1f} %", f"{pv(p):.1f} %", "–" if pd.isna(k) else f"{k:.2f}",
                              f"{row.exact_count_match_pct.iloc[0]:.1f}"]
                out.append(f"| {st} | {r} | {d} | " + " | ".join(cells) + " |")

    out += ["", "## T5. Crossings not counted by radius (sheet `dropped`)", "", xr, "",
            "| reason | VMTK before | VMTK after | wall before | wall after |", "|---|---|---|---|---|"]
    tot = dropped.groupby(["pipeline", "reason"]).crossings.sum()
    for r in sorted(dropped.reason.unique()):
        out.append(f"| {r} | " + " | ".join(str(tot.get((p, r), 0)) for n in NEW for p in (OLD[n], n)) + " |")

    out += ["", "## T6. The largest changes in crossings", "", cc, "",
            "| run | dataset | patient | structure | crossings before → after | unclassified before → after | "
            "groups before → after |", "|---|---|---|---|---|---|---|"]
    for p in NEW:
        o = OLD[p]
        d = (num(a[f"n_crossings_{p}"]) - num(a[f"n_crossings_{o}"])).abs()
        for _, r in a.loc[d.sort_values(ascending=False).index[:8]].iterrows():
            out.append(f"| {NAME[p]} | {r.dataset} | `…{str(r.patient)[-6:]}` | {r.structure} | "
                       f"{r[f'n_crossings_{o}']:.0f} → {r[f'n_crossings_{p}']:.0f} | "
                       f"{r[f'n_unclassified_{o}']:.0f} → {r[f'n_unclassified_{p}']:.0f} | "
                       f"{r[f'groups_{o}']:.0f} → {r[f'groups_{p}']:.0f} |")

    # ---- part 2
    out += ["", "# Part 2. VMTK vs thalweg wall, after the fix", "",
            "*wall lower than VMTK* = share of cases where thalweg wall's value is lower (only where lower is better). "
            "Wilcoxon signed-rank test on the same cases. The last two columns are the medians of the same runs before the fix.", ""]
    for title, group, df, source in [
            ("T7. Completeness and depth", "tree", a, cc),
            ("T8. Spurs, smoothness, crossings, run time", "shape", a, cc),
            ("T9a. Local precision against reference (a) `01_preprocessed.vtk`", "precision", a, cc),
            ("T9b. Local precision against reference (b) thalweg's own boundary", "precision", b,
             src("centerline_comparison_thalwegref.xlsx") + ", sheet `per_structure` (`compare_centerlines.py "
             "--reference-surfaces`, the surfaces of 2026-11-12)")]:
        out += [f"## {title}", "", source, ""]
        for st in STRUCTURES:
            out += [f"### {st} (n = {(df.structure == st).sum()})", ""]
            two_table(df[df.structure == st], GROUPS[group], out)
            out.append("")

    out += ["## T10. Agreement between the centerlines", "", cc, "",
            "| structure | measure | after the fix | before the fix |", "|---|---|---|---|"]
    for st in STRUCTURES:
        g = a[a.structure == st]
        for label, cn, co, k, fmt in [
                ("VMTK length within thalweg wall (%)", "matched_vmtk_in_thalwegwall", "matched_vmtkold_in_thalwegwallold", 100, "{:.1f}"),
                ("thalweg wall length within VMTK (%)", "matched_thalwegwall_in_vmtk", "matched_thalwegwallold_in_vmtkold", 100, "{:.1f}"),
                ("F1 of the matched lengths (%)", "matched_f1_vmtk_thalwegwall", "matched_f1_vmtkold_thalwegwallold", 100, "{:.1f}"),
                ("distance VMTK → wall, median (mm)", "dist_median_vmtk_to_thalwegwall", "dist_median_vmtkold_to_thalwegwallold", 1, "{:.3f}"),
                ("distance wall → VMTK, p95 (mm)", "dist_p95_thalwegwall_to_vmtk", "dist_p95_thalwegwallold_to_vmtkold", 1, "{:.2f}")]:
            out.append(f"| {st} | {label} | {iqr(g[cn], k, fmt)} | {iqr(g[co], k, fmt)} |")

    out += ["", "## T11. By slice spacing and by dataset", "", cc, "",
            "| structure | group | n | unreached VMTK (%) | unreached wall (%) | spurs VMTK (%) | spurs wall (%) | "
            "crossings VMTK | crossings wall |", "|---|---|---|---|---|---|---|---|---|"]
    for st in STRUCTURES:
        s = a[a.structure == st]
        parts = [(f"slice {sb} mm", s[s.sbin == sb]) for sb in SLICE_BINS[1]] + list(s.groupby("dataset"))
        for name, g in parts:
            if not len(g):
                continue
            out.append(f"| {st} | {name} | {len(g)} | {iqr(g.missing_area_pct_vmtk)} | {iqr(g.missing_area_pct_thalwegwall)} | "
                       f"{iqr(g.spur_frac_vmtk, 100)} | {iqr(g.spur_frac_thalwegwall, 100)} | "
                       f"{iqr(g.n_crossings_vmtk)} | {iqr(g.n_crossings_thalwegwall)} |")

    out += ["", "## T12. Crossings by vessel radius and depth, VMTK vs wall", "",
            xr + ", sheets `summary` and `agreement`, rows `dataset = all`.", "",
            "| structure | radius | min depth (mm) | VMTK | wall | exact count (%) | κ after the fix | κ before the fix |",
            "|---|---|---|---|---|---|---|---|"]

    def kap(q, pair):
        r = ag[q & (ag.pair == pair)]
        return "–" if r.kappa_presence.isna().all() else f"{r.kappa_presence.iloc[0]:.2f}"

    for st in STRUCTURES + ("any",):
        for r in ("any", "<1", "1-2", ">2"):
            for d in (0, 5, 9, 20):
                q = (sm.structure == st) & (sm.contact == "any") & (sm.radius == r) & (sm.min_depth_mm == d)
                qa = (ag.structure == st) & (ag.contact == "any") & (ag.radius == r) & (ag.min_depth_mm == d)
                prev = [sm[q & (sm.pipeline == p)].prevalence_pct.iloc[0] for p in NEW]
                exact = ag[qa & (ag.pair == "vmtk-thalwegwall")].exact_count_match_pct.iloc[0]
                out.append(f"| {st} | {r} | {d} | {prev[0]:.1f} % | {prev[1]:.1f} % | {exact:.1f} | "
                           f"{kap(qa, 'vmtk-thalwegwall')} | {kap(qa, 'vmtkold-thalwegwallold')} |")
    out += ["", "### Per contact, any radius", "",
            "| structure | contact | min depth (mm) | VMTK | wall | κ after | κ before |", "|---|---|---|---|---|---|---|"]
    for st in STRUCTURES + ("any",):
        for c in ("R-HIF", "R-UOIF", "R-LOIF", "L-major"):
            for d in (0, 9, 20):
                q = (sm.structure == st) & (sm.contact == c) & (sm.radius == "any") & (sm.min_depth_mm == d)
                qa = (ag.structure == st) & (ag.contact == c) & (ag.radius == "any") & (ag.min_depth_mm == d)
                prev = [sm[q & (sm.pipeline == p)].prevalence_pct.iloc[0] for p in NEW]
                out.append(f"| {st} | {c} | {d} | {prev[0]:.1f} % | {prev[1]:.1f} % | "
                           f"{kap(qa, 'vmtk-thalwegwall')} | {kap(qa, 'vmtkold-thalwegwallold')} |")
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

    fix_figure(a, figures / "fix_changes.png")
    crossings_type_figure(a, dropped, figures / "fix_crossings.png")
    grouped(a, [("leaves", "terminal branches", 1), ("length_mm", "total centerline length (m)", 0.001),
                ("max_generation", "maximum generation", 1)], figures / "tree_size.png", "Tree size, after the fix")
    grouped(a, [("spur_frac", "terminal spurs (%)", 100), ("curvature_median", "curvature (rad/mm)", 1),
                ("missing_area_pct", "surface not reached (%)", 1)], figures / "spurs_curvature_unreached.png",
            "Spurs, smoothness and unreached surface, after the fix (lower is better)")
    agreement_figure(a, figures / "agreement.png")
    precision_figure(a, b, figures / "precision_two_references.png")
    by_slice_figure(a, figures / "by_slice.png")
    crossings_figure(sm, ag, figures / "crossings_by_radius.png")
    (out / "tables.md").write_text(tables(a, b, sm, ag, dropped, ext))
    print(f"-> {out}")


if __name__ == "__main__":
    main()
