"""Generate PDF diagrams for module 32 (funnel & conversion analysis)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import FancyArrowPatch, FancyBboxPatch, Polygon

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "examples"))
from funnel_demo import END, START, STEPS, WINDOW, first_times, funnel_table, load, mature, mix_decomposition, reached  # noqa: E402

BLUE, RED, GREY, GREEN, ORANGE, PURPLE = "#2563eb", "#dc2626", "#94a3b8", "#059669", "#ea580c", "#7c3aed"
LABEL = {"visit": "Visit", "view_product": "View product", "add_to_cart": "Add to cart",
         "checkout": "Checkout", "purchase": "Purchase"}
ev = load().drop_duplicates()
wide = first_times(ev)
r = reached(wide)
t = funnel_table(r)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def box(ax, x0, y0, text, fc, w=2.2, h=0.9, fs=9.5):
    ax.add_patch(FancyBboxPatch((x0 - w / 2, y0 - h / 2), w, h, boxstyle="round,pad=.05", fc=fc, ec="#334155"))
    ax.text(x0, y0, text, ha="center", va="center", fontsize=fs)


def arrow(ax, a, b, color="#334155"):
    ax.add_patch(FancyArrowPatch(a, b, arrowstyle="-|>", mutation_scale=14, color=color, lw=1.5))


# 1. The funnel itself: trapezoids, step and overall conversion, users lost
fig, ax = plt.subplots(figsize=(11, 5.6))
ax.set_xlim(-1.25, 1.9); ax.set_ylim(-0.2, len(STEPS) + 0.2); ax.axis("off")
n0 = t.users.iloc[0]
for i, s in enumerate(STEPS):
    y = len(STEPS) - 1 - i
    w_top = t.users.iloc[i] / n0
    w_bot = t.users.iloc[i + 1] / n0 if i + 1 < len(STEPS) else w_top
    ax.add_patch(Polygon([(-w_top / 2 * 2, y + .9), (w_top / 2 * 2, y + .9), (w_bot / 2 * 2, y + .1),
                          (-w_bot / 2 * 2, y + .1)], closed=True, fc=plt.cm.Blues(0.85 - 0.13 * i), ec="white"))
    ax.text(0, y + .5, f"{LABEL[s]}\n{int(t.users.iloc[i]):,} users", ha="center", va="center", fontsize=10,
            color="white" if i < 3 else "#0f172a", weight="bold")
    if i:
        ax.text(1.12, y + .72, f"step: {t.step_conv.iloc[i]:.0%}   overall: {t.overall_conv.iloc[i]:.1%}",
                fontsize=9.5, va="center")
        ax.text(1.12, y + .38, f"lost before this step: {int(t.lost.iloc[i]):,}", fontsize=9, color=RED, va="center")
ax.text(-1.25, len(STEPS) + .05, "The checkout funnel: 8,000 visitors, 4 weeks (ordered funnel)", fontsize=13, weight="bold")
ax.text(-1.25, -.15, "step conversion = users at this step / users at the previous step     "
        "overall conversion = users at this step / visitors", fontsize=9, color="#475569")
fig.tight_layout(); fig.savefig(OUT / "funnel_chart.pdf"); plt.close(fig)

# 2. Funnel by device: same until checkout, then mobile collapses
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.6), gridspec_kw={"width_ratios": [1.4, 1]})
ax = axes[0]
x = np.arange(len(STEPS) - 1)
for k, (d, col) in enumerate([("desktop", BLUE), ("mobile", ORANGE)]):
    sc = funnel_table(r[wide.device == d]).step_conv.iloc[1:]
    bars = ax.bar(x + (k - .5) * .38, sc.values, .38, color=col, label=d)
    for b_, v in zip(bars, sc.values):
        ax.text(b_.get_x() + b_.get_width() / 2, v + .01, f"{v:.0%}", ha="center", fontsize=8.5)
ax.set_xticks(x, [f"-> {LABEL[s]}" for s in STEPS[1:]])
ax.set_ylim(0, 1); ax.set_ylabel("step conversion"); ax.legend(frameon=False); clean(ax)
ax.set_title("Step conversion by device: the gap is at the very last step", loc="left", fontsize=11, weight="bold")
ax.annotate("mobile payment\nform problem", xy=(3 + .19, .47), xytext=(2.35, .8), fontsize=9, color=RED,
            arrowprops=dict(arrowstyle="->", color=RED))
ax = axes[1]
for d, col in [("desktop", BLUE), ("mobile", ORANGE)]:
    ov = funnel_table(r[wide.device == d]).overall_conv
    ax.plot(range(len(STEPS)), ov.values, "-o", color=col, lw=2, label=d)
ax.set_xticks(range(len(STEPS)), [LABEL[s] for s in STEPS], rotation=25, ha="right")
ax.set_yscale("log"); ax.set_ylabel("overall conversion (log scale)"); clean(ax)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))
ax.set_title("Overall conversion: lines split at the end", loc="left", fontsize=11, weight="bold")
ax.legend(frameon=False)
fig.tight_layout(); fig.savefig(OUT / "funnel_by_device.pdf"); plt.close(fig)

# 3. Time to convert + the conversion window problem
bought = wide.purchase.notna()
hours = ((wide.purchase - wide.visit)[bought].dt.total_seconds() / 3600).sort_values()
fig, axes = plt.subplots(1, 2, figsize=(12.5, 4.4))
ax = axes[0]
ax.plot(hours.values, np.arange(1, len(hours) + 1) / len(hours), color=PURPLE, lw=2.2)
ax.set_xscale("log"); ax.set_xlim(0.01, 24 * 9)
for h, lab in [(1, "1 h"), (24, "1 day"), (168, "7 days = window")]:
    share = (hours <= h).mean()
    ax.axvline(h, color=GREY, ls="--", lw=1)
    ax.text(h * 1.1, share - .08, f"{lab}\n{share:.0%} of buyers", fontsize=8.5)
ax.set_xlabel("hours from visit to purchase (log scale)"); ax.set_ylabel("share of buyers who have bought")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); clean(ax)
ax.set_title("Time to convert: most buy fast, a long tail comes back", loc="left", fontsize=11, weight="bold")
ax = axes[1]
in_window = bought & ((wide.purchase - wide.visit) <= WINDOW)
day = (wide.visit - START).dt.days
daily = in_window.groupby(day).mean()
m = mature(wide)
cols = [GREEN if d_ < (END - WINDOW - START).days else RED for d_ in daily.index]
ax.bar(daily.index + 1, daily.values, color=cols)
ax.axvline((END - WINDOW - START).days + .5, color="#334155", ls="--")
ax.text((END - WINDOW - START).days + .9, daily.max() * .98, "window not\ncomplete yet", fontsize=9, color=RED, va="top")
ax.set_ylim(0, daily.max() * 1.25)
ax.text(1, daily.max() * 1.15, f"visits with a complete window: {in_window[m].mean():.1%} converted", fontsize=9, color=GREEN)
ax.set_xlabel("day of visit (export at the end of day 28)"); ax.set_ylabel("converted within 7 days")
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); clean(ax)
ax.set_title("Recent visitors look worse: their 7 days are not over", loc="left", fontsize=11, weight="bold")
fig.tight_layout(); fig.savefig(OUT / "conversion_window.pdf"); plt.close(fig)

# 4. Rate vs mix: every source is flat, the overall rate falls
week = ((wide.visit - START).dt.days // 7) + 1
full = m & (week <= 3)
rate, share, total, re, me = mix_decomposition(wide[full], in_window[full], "source", 1, 3)
SRC = {"ads": RED, "organic": BLUE, "email": GREEN}
fig, axes = plt.subplots(1, 3, figsize=(14, 4.3), gridspec_kw={"width_ratios": [1.2, 1, 1]})
ax = axes[0]
for s_, col in SRC.items():
    ax.plot(rate.index, rate[s_], "-o", color=col, lw=1.8, label=s_)
ax.plot(total.index, total.values, "-s", color="#0f172a", lw=3, label="overall")
ax.set_xticks([1, 2, 3], ["week 1", "week 2", "week 3"]); ax.set_ylim(0, .23)
ax.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); clean(ax)
ax.set_title("Conversion: each source flat, overall falls", loc="left", fontsize=10.5, weight="bold")
ax.legend(frameon=False, fontsize=8.5, ncol=2)
ax = axes[1]
bottom = np.zeros(3)
for s_, col in SRC.items():
    ax.bar([1, 2, 3], share[s_].values, bottom=bottom, color=col, alpha=.8, label=s_)
    for i, v in enumerate(share[s_].values):
        ax.text(i + 1, bottom[i] + v / 2, f"{v:.0%}", ha="center", va="center", color="white", fontsize=9)
    bottom += share[s_].values
ax.set_xticks([1, 2, 3], ["week 1", "week 2", "week 3"]); ax.set_yticks([]); clean(ax)
ax.set_title("Traffic mix: ads grow from 22% to 40%", loc="left", fontsize=10.5, weight="bold")
ax = axes[2]
vals = [total[1], re, me, total[3]]
labels = ["week 1", "rate\neffect", "mix\neffect", "week 3"]
starts = [0, total[1], total[1] + re, 0]
colors = [GREY, ORANGE, RED, GREY]
for i, (v, s0, c) in enumerate(zip(vals, starts, colors)):
    ax.bar(i, v, bottom=s0, color=c)
    ax.text(i, s0 + max(v, 0) + .002, f"{v * 100:+.1f} pt" if i in (1, 2) else f"{v:.1%}", ha="center", fontsize=9)
ax.set_ylim(.08, .12); ax.set_xticks(range(4), labels); ax.set_yticks([]); clean(ax)
ax.set_title("Bridge: the drop is mostly mix", loc="left", fontsize=10.5, weight="bold")
fig.tight_layout(); fig.savefig(OUT / "mix_vs_rate.pdf"); plt.close(fig)

# 5. Cheat sheet: from event log to decision
fig, ax = plt.subplots(figsize=(12, 5.2))
ax.set_xlim(0, 12); ax.set_ylim(0.3, 6); ax.axis("off")
ax.text(.2, 5.6, "Funnel analysis: from raw events to a decision", fontsize=14, weight="bold")
steps = [("1. Event log\none row per event\nuser, event, time", "#e0e7ff"),
         ("2. Clean\ndrop duplicates, bots,\ntest accounts", "#fef3c7"),
         ("3. First time per step\npivot: user x step", "#dcfce7"),
         ("4. Reached?\nordered: each step\nafter the previous", "#fce7f3"),
         ("5. Count & divide\nstep / overall\nconversion, lost", "#e0f2fe")]
for i, (txt, c) in enumerate(steps):
    box(ax, 1.25 + i * 2.35, 4.3, txt, c, w=2.05, h=1.15, fs=9)
    if i:
        arrow(ax, (1.25 + (i - 1) * 2.35 + 1.08, 4.3), (1.25 + i * 2.35 - 1.08, 4.3))
traps = [("Window", "Count a conversion only within N days of the visit,\n"
          "and only for visits whose N days are over."),
         ("Order", "Strict order hides shortcuts (deep links). Compare\nthe ordered and unordered funnel."),
         ("Segments", "Split by device, source, country. The average funnel\nhides one broken segment."),
         ("Mix", "Overall rate can move while every segment is flat.\nSplit change into rate effect + mix effect."),
         ("Size it", "Users at the step x gap to the best segment x value\n= upper bound on what a fix is worth.")]
for i, (k, v) in enumerate(traps):
    col = i % 2
    row = i // 2
    x0, y0 = .3 + col * 6, 2.95 - row * 0.9
    ax.text(x0, y0, k, fontsize=10.5, weight="bold", color=PURPLE, va="top")
    ax.text(x0 + 1.35, y0, v, fontsize=9, va="top")
ax.text(6.3, .95, "Biggest drop in % is not always the best target:\nlook at users LOST and how close the step is to money.",
        fontsize=9.5, color=RED)
fig.savefig(OUT / "funnel_cheatsheet.pdf"); plt.close(fig)

# 6. Git corner: the funnel of a commit
fig, ax = plt.subplots(figsize=(12.5, 4.6))
ax.set_xlim(0, 12.5); ax.set_ylim(0.2, 5.2); ax.axis("off")
ax.text(.2, 4.85, "Git corner: the funnel of a commit - how far did it get?", fontsize=13.5, weight="bold")
stages = [("committed\n(local branch)", "#e0e7ff", "git log\nfeature"),
          ("pushed\n(origin/feature)", "#fef3c7", "git branch -r\n--contains <sha>"),
          ("in a pull\nrequest", "#dcfce7", "git log\nmain..origin/feature"),
          ("merged\ninto main", "#fce7f3", "git merge-base\n--is-ancestor\n<sha> origin/main"),
          ("released\n(tag)", "#e0f2fe", "git tag\n--contains <sha>")]
for i, (txt, c, cmd) in enumerate(stages):
    w = 2.15 - i * .18
    box(ax, 1.3 + i * 2.45, 3.4, txt, c, w=w, h=1.0, fs=10)
    ax.text(1.3 + i * 2.45, 2.55, cmd, ha="center", va="top", fontsize=8.3, family="monospace", color="#1e293b")
    if i:
        arrow(ax, (1.3 + (i - 1) * 2.45 + (2.15 - (i - 1) * .18) / 2 + .05, 3.4), (1.3 + i * 2.45 - w / 2 - .05, 3.4))
ax.text(.3, 1.35, "Drop-offs: commits that never leave your laptop, branches that are never merged, merges never released.",
        fontsize=9.5)
ax.text(.3, .9, "git branch --no-merged main      git log --oneline main..feature      "
        "git log --ancestry-path <sha>..main --merges", fontsize=8.8, family="monospace", color=PURPLE)
ax.text(.3, .45, "'--is-ancestor' prints nothing: read the exit code (0 = yes, 1 = no), e.g.  ... && echo merged",
        fontsize=9, color="#475569")
fig.savefig(OUT / "git_commit_funnel.pdf"); plt.close(fig)

print("wrote", ", ".join(sorted(p.name for p in OUT.glob("*.pdf"))))
