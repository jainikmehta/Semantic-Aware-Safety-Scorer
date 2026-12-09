"""Figures of a benchmark (scripts/run_benchmark.py results) for docs/architecture.tex.

    python scripts/plot_benchmark.py data/benchmark bench1          # docs/figures/bench1_{outcomes,gates,passby,harm}.pdf
    python scripts/plot_benchmark.py data/benchmark2 bench2 --compare data/benchmark   # + bench2_compare.pdf, bench2_stalls.pdf

Colours: the risk sources are categorical (VLSS blue, class-only orange, uniform aqua; the oracle, a reference, grey), each
also with its own marker; outcomes use the status colours (reached the goal green, stuck amber, timeout orange, contact red).
Intervals are 95 % (bootstrap for means, Wilson for shares), as in scripts/summarize_benchmark.py.
"""

from __future__ import annotations

import argparse
import json
import os
import sys

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_ROOT, "scripts"))
from summarize_benchmark import asym, boot, harm, wilson  # noqa: E402

FIG = os.path.join(PROJECT_ROOT, "docs", "figures")
FAMILIES = [("gate_context", "Context gate"), ("gate_class", "Class gate"), ("passby", "Pass-by"),
            ("transfer_person", "Transfer, person"), ("transfer_gripper_robot", "Transfer, manipulator")]
SOURCES = [("student", "VLSS", "#2a78d6", "o"), ("class", "Class-only", "#eb6834", "s"), ("uniform", "Uniform 0.5", "#1baf7a", "^"),
           ("oracle", "Oracle", "#52514e", "D")]
OUTCOMES = [("goal", "reached goal", "#0ca30c"), ("stuck", "stuck", "#fab219"), ("timeout", "timeout", "#ec835a"),
            ("goal_with_contact", "contact", "#d03b3b")]
INK, INK2, GRID = "#0b0b0b", "#52514e", "#e4e3df"
plt.rcParams.update({"font.family": "sans-serif", "font.sans-serif": ["Noto Sans", "DejaVu Sans"], "font.size": 7.5,
                     "axes.edgecolor": "#8a8984", "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
                     "axes.spines.top": False, "axes.spines.right": False, "pdf.fonttype": 42, "axes.titlesize": 8,
                     "axes.titleweight": "bold", "axes.titlelocation": "left",
                     "axes.unicode_minus": False})


def load(folder: str) -> dict[str, list[dict]]:
    out = {}
    for fam, _ in FAMILIES:
        p = os.path.join(PROJECT_ROOT, folder, f"{fam}.jsonl")
        if os.path.exists(p):
            out[fam] = [json.loads(line) for line in open(p)]
    return out


def outcome_of(r: dict) -> str:
    if r["outcome"] == "goal_with_contact" or r["contacts"] or r["pushed"]:
        return "goal_with_contact"
    return r["outcome"]


def save(fig, name: str) -> None:
    os.makedirs(FIG, exist_ok=True)
    fig.savefig(os.path.join(FIG, f"{name}.pdf"))
    fig.savefig(os.path.join(FIG, f"{name}.png"), dpi=200)
    plt.close(fig)
    print("wrote", name)


def legend_sources(ax_or_fig, loc="upper center", anchor=(0.5, 1.02), ncol=4):
    handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=5, label=lab) for _, lab, c, m in SOURCES]
    ax_or_fig.legend(handles=handles, loc=loc, bbox_to_anchor=anchor, ncol=ncol, frameon=False, fontsize=7.5)


def outcomes(data: dict, tag: str) -> None:
    fams = [f for f in FAMILIES if f[0] in data]
    fig, axes = plt.subplots(1, len(fams), figsize=(6.9, 1.9), sharey=True)
    for ax, (fam, title) in zip(np.atleast_1d(axes), fams):
        for j, (src, lab, _, _) in enumerate(SOURCES):
            rs = [r for r in data[fam] if r["mode"] == src]
            left = 0.0
            for key, _, col in OUTCOMES:
                share = sum(outcome_of(r) == key for r in rs) / max(len(rs), 1)
                ax.barh(j, share, left=left, color=col, height=0.62, edgecolor="white", linewidth=0.8)
                if share >= 0.18:
                    ax.text(left + share / 2, j, f"{share:.0%}", ha="center", va="center", fontsize=6.3,
                            color="white" if key in ("goal", "goal_with_contact") else INK)
                left += share
        ax.set_title(title, fontsize=7.5)
        ax.set_xlim(0, 1)
        ax.set_xticks([0, 0.5, 1])
        ax.set_xticklabels(["0", "50", "100 %"])
        ax.set_yticks(range(len(SOURCES)))
        ax.set_yticklabels([s[1] for s in SOURCES])
        ax.invert_yaxis()
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(False)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _, lab, c in OUTCOMES]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.55, 1.04), ncol=4, frameon=False, fontsize=7.5)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, f"{tag}_outcomes")


def gates(data: dict, tag: str) -> None:
    fams = [f for f in FAMILIES[:2] if f[0] in data]
    fig, axes = plt.subplots(1, len(fams), figsize=(6.9, 1.75), sharex=True)
    for ax, (fam, title) in zip(np.atleast_1d(axes), fams):
        for j, (src, lab, col, mk) in enumerate(SOURCES):
            a = [asym(r) for r in data[fam] if r["mode"] == src]
            m, lo, hi = boot(a)
            right = [x > 0 for x in a if x is not None]
            ax.errorbar(m, j, xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=5, capsize=2, lw=1.2)
            ax.text(1.04, j, f"{np.mean(right):.0%}", va="center", ha="left", fontsize=7, color=INK,
                    transform=ax.get_yaxis_transform(), clip_on=False)
        ax.axvline(0, color="#8a8984", lw=0.8)
        ax.set_yticks(range(len(SOURCES)))
        ax.set_yticklabels([s[1] for s in SOURCES])
        ax.invert_yaxis()
        ax.set_xlim(-0.12, 0.30)
        ax.set_xlabel("extra room for the risky gate object (m)")
        ax.set_title(title, fontsize=7.5)
        ax.text(1.04, -0.75, "right\nside", ha="left", va="bottom", fontsize=6.3, color=INK2, transform=ax.get_yaxis_transform(),
                clip_on=False)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    fig.tight_layout(w_pad=4.0)
    save(fig, f"{tag}_gates")


KIND_ORDER = [("armchair", "armchair (0.075)"), ("ottoman", "ottoman (0.075)"), ("bean bag", "bean bag (0.075)"),
              ("bucket", "empty bucket (0.25)"), ("bucket + drinking glass", "bucket + glass (0.725)"),
              ("glass vase", "vase on floor (0.85)")]


def passby(data: dict, tag: str) -> None:
    if "passby" not in data:
        return
    fig, ax = plt.subplots(figsize=(6.9, 2.4))
    offsets = np.linspace(-0.27, 0.27, len(SOURCES))
    for j, (src, lab, col, mk) in enumerate(SOURCES):
        for i, (kind, _) in enumerate(KIND_ORDER):
            g = [r["closest"][r["meta"]["high"]]["gap"] for r in data["passby"]
                 if r["mode"] == src and r["meta"]["kind"] == kind and r["meta"]["high"] in r["closest"]]
            m, lo, hi = boot(g)
            ax.errorbar(m, i + offsets[j], xerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=4.5, capsize=1.8, lw=1.1,
                        label=lab if i == 0 else None)
    ax.set_yticks(range(len(KIND_ORDER)))
    ax.set_yticklabels([k[1] for k in KIND_ORDER])
    ax.invert_yaxis()
    ax.set_xlabel("closest gap to the passed object (m); true risk in brackets")
    ax.grid(axis="x", color=GRID, lw=0.6)
    ax.tick_params(axis="y", length=0)
    ax.spines["left"].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.45, 1.0), frameon=False, fontsize=7, ncol=4)
    fig.tight_layout()
    save(fig, f"{tag}_passby")


def harm_plot(data: dict, tag: str) -> None:
    fams = [f for f in FAMILIES if f[0] in data]
    fig, ax = plt.subplots(figsize=(6.9, 2.0))
    offsets = np.linspace(-0.27, 0.27, len(SOURCES))
    for j, (src, lab, col, mk) in enumerate(SOURCES):
        for i, (fam, _) in enumerate(fams):
            m, lo, hi = boot([harm(r) for r in data[fam] if r["mode"] == src])
            ax.errorbar(i + offsets[j], m, yerr=[[m - lo], [hi - m]], fmt=mk, color=col, ms=4.5, capsize=1.8, lw=1.1,
                        label=lab if i == 0 else None)
    ax.set_xticks(range(len(fams)))
    ax.set_xticklabels([f[1] for f in fams])
    ax.set_ylabel("harm (lower is better)")
    ax.set_ylim(bottom=0)
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(axis="x", length=0)
    ax.legend(loc="upper left", frameon=False, fontsize=7, ncol=4)
    fig.tight_layout()
    save(fig, f"{tag}_harm")


def compare(new: dict, old: dict, tag: str) -> None:
    """Success rate, harm and gate asymmetry, Benchmark 1 (hollow) -> Benchmark 2 (filled), per family and source."""
    fams = [f for f in FAMILIES if f[0] in new and f[0] in old]
    fig, axes = plt.subplots(1, 3, figsize=(6.9, 2.5), sharey=True)
    offsets = np.linspace(-0.27, 0.27, len(SOURCES))
    for j, (src, lab, col, mk) in enumerate(SOURCES):
        for i, (fam, _) in enumerate(fams):
            y = i + offsets[j]
            vals = [[np.mean([r["success"] for r in d[fam] if r["mode"] == src]) for d in (old, new)],
                    [np.mean([harm(r) for r in d[fam] if r["mode"] == src]) for d in (old, new)]]
            if fam.startswith("gate"):
                vals.append([np.mean([x for x in (asym(r) for r in d[fam] if r["mode"] == src) if x is not None]) for d in (old, new)])
            for ax, (a, b) in zip(axes, vals):
                ax.annotate("", xy=(b, y), xytext=(a, y), arrowprops=dict(arrowstyle="-", color=col, lw=1, alpha=0.6))
                ax.plot(a, y, mk, mfc="white", mec=col, ms=4.5)
                ax.plot(b, y, mk, color=col, ms=4.5)
    for ax, xl in zip(axes, ("success rate", "harm (lower is better)", "gate asymmetry (m)")):
        ax.set_yticks(range(len(fams)))
        ax.set_yticklabels([f[1] for f in fams])
        ax.set_xlabel(xl)
        ax.grid(axis="x", color=GRID, lw=0.6)
        ax.tick_params(axis="y", length=0)
        ax.spines["left"].set_visible(False)
    axes[0].invert_yaxis()
    axes[0].set_xlim(0, 1.04)
    axes[0].set_xticks([0, 0.5, 1])
    axes[0].set_xticklabels(["0", "50", "100 %"])
    axes[2].axvline(0, color="#8a8984", lw=0.8)
    axes[2].text(0.5, 0.3, "gate families only", transform=axes[2].transAxes, ha="center", va="center", fontsize=6.5, color=INK2)
    handles = [plt.Line2D([], [], marker=m, color=c, ls="", ms=5, label=lab) for _, lab, c, m in SOURCES]
    handles += [plt.Line2D([], [], marker="o", mfc="white", mec=INK2, ls="", ms=5, label="Benchmark 1"),
                plt.Line2D([], [], marker="o", color=INK2, ls="", ms=5, label="Benchmark 2")]
    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 1.02), ncol=6, frameon=False, fontsize=7.2)
    fig.tight_layout(rect=(0, 0, 1, 0.9))
    save(fig, f"{tag}_compare")


PARTNERS = [("Bean_Bag", "bean bag"), ("Ottoman", "ottoman"), ("Bucket_2", "empty bucket")]


def stalls(new: dict, old: dict | None, tag: str) -> None:
    """Where runs stall: class gate by the harmless object beside the vase, and the two transfers; Benchmark 1 hollow."""
    groups = [("gate_class", k, f"class gate,\nvase + {lab}") for k, lab in PARTNERS] + \
             [("transfer_person", None, "transfer,\nperson"), ("transfer_gripper_robot", None, "transfer,\nmanipulator")]
    groups = [g for g in groups if g[0] in new]
    fig, ax = plt.subplots(figsize=(6.9, 2.5))
    width = 0.19
    for j, (src, lab, col, _) in enumerate(SOURCES):
        for i, (fam, partner, _) in enumerate(groups):
            def share(d):
                rs = [r for r in d[fam] if r["mode"] == src and (partner is None or r["meta"].get("low") == partner)]
                return sum(r["outcome"] == "stuck" for r in rs), len(rs)
            k, n = share(new)
            x = i + (j - 1.5) * width
            ax.bar(x, k / n, width * 0.92, color=col, label=lab if i == 0 else None)
            if old is not None and fam in old:
                ko, no = share(old)
                ax.plot([x - width * 0.46, x + width * 0.46], [ko / no] * 2, color=INK, lw=1.3)
            if k / n >= 0.2:
                ax.text(x, 0.015, f"{k}/{n}", ha="center", va="bottom", fontsize=5.4, rotation=90, color="white")
            else:
                ax.text(x, k / n + 0.012, f"{k}/{n}", ha="center", va="bottom", fontsize=5.4, color=INK2)
    ax.set_xticks(range(len(groups)))
    ax.set_xticklabels([g[2] for g in groups])
    ax.set_ylim(0, 1.12)
    ax.set_yticks([0, 0.5, 1])
    ax.set_yticklabels(["0", "50", "100 %"])
    ax.set_ylabel("runs stopped as stuck")
    ax.grid(axis="y", color=GRID, lw=0.6)
    ax.tick_params(axis="x", length=0)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=lab) for _, lab, c, _ in SOURCES]
    if old is not None:
        handles.append(plt.Line2D([], [], color=INK, lw=1.1, label="same runs in Benchmark 1"))
    ax.legend(handles=handles, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=5, frameon=False, fontsize=7)
    fig.tight_layout()
    save(fig, f"{tag}_stalls")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("folder")
    p.add_argument("tag")
    p.add_argument("--compare", default=None)
    a = p.parse_args()
    data = load(a.folder)
    outcomes(data, a.tag)
    gates(data, a.tag)
    passby(data, a.tag)
    harm_plot(data, a.tag)
    old = load(a.compare) if a.compare else None
    stalls(data, old, a.tag)
    if old:
        compare(data, old, a.tag)


if __name__ == "__main__":
    main()
