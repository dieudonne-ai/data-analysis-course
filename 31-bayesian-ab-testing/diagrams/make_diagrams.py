"""Generate PDF diagrams for module 31 (Bayesian A/B testing)."""
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import FancyBboxPatch
from scipy import stats

OUT = Path(__file__).resolve().parent
sys.path.insert(0, str(OUT.parent / "examples"))
from bayes_ab import DAYS, LOSS_THRESHOLD, compare, counts, load, posterior  # noqa: E402

BLUE, RED, GREY, GREEN, ORANGE, PURPLE = "#2563eb", "#dc2626", "#94a3b8", "#059669", "#ea580c", "#7c3aed"
COL = {"A": BLUE, "B": ORANGE}
df = load()
c = counts(df)
x = np.linspace(0.06, 0.18, 1200)


def clean(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)


def box(ax, x0, y0, fc, w, h):
    ax.add_patch(FancyBboxPatch((x0 - w / 2, y0 - h / 2), w, h, boxstyle="round,pad=.05", fc=fc, ec="#334155"))


def pct(ax):
    ax.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0))


# 1. Prior x likelihood -> posterior (variant B, day 1 then all 14 days)
day1 = counts(df[df.day == 1])["B"]
prior = (10, 90)
fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.2), sharey=False)
for ax, (title, conv_n) in zip(axes[:2], [("after day 1", day1), ("after 14 days", c["B"])]):
    pr = stats.beta(*prior).pdf(x)
    lik = stats.binom.pmf(conv_n[0], conv_n[1], x)
    lik = lik / (lik.sum() * (x[1] - x[0]))                               # scale the likelihood so it can be drawn as a density
    post = posterior(*conv_n, prior).pdf(x)
    ax.plot(x, pr, color=GREY, lw=2, ls="--", label=f"prior Beta{prior}: 'about 10%, unsure'")
    ax.plot(x, lik, color=GREEN, lw=2, label=f"data: {conv_n[0]} of {conv_n[1]} converted")
    ax.fill_between(x, post, color=ORANGE, alpha=.3)
    ax.plot(x, post, color=ORANGE, lw=2.4, label=f"posterior Beta({prior[0] + conv_n[0]}, {prior[1] + conv_n[1] - conv_n[0]})")
    ax.set_title(f"Variant B {title}", loc="left", fontsize=10, weight="bold")
    ax.set_xlabel("conversion rate"); ax.set_yticks([]); pct(ax); clean(ax)
    ax.legend(frameon=False, fontsize=8, loc="upper right" if title == "after day 1" else "upper left")
axes[2].axis("off")
axes[2].text(0, .95, "Bayes' rule for a conversion rate\n", fontsize=11, weight="bold", va="top")
axes[2].text(0, .82, "posterior  ∝  prior  x  likelihood\n\n"
             "Beta(a, b)  +  k conversions out of n\n"
             "      =  Beta(a + k,  b + n - k)\n\n"
             "- the prior acts like a+b 'fake visitors'\n"
             "  seen before the test (here 100)\n"
             "- little data: posterior sits between\n  prior and data (day 1)\n"
             "- lots of data: the data wins (day 14)\n"
             "- Beta(1, 1) = flat prior = 'no opinion'", fontsize=9.5, va="top", family="monospace")
fig.suptitle("Prior + data = posterior: the update is just adding counts", x=.02, ha="left", weight="bold")
fig.tight_layout(); fig.savefig(OUT / "bayes_update.pdf", bbox_inches="tight"); plt.close(fig)

# 2. Posteriors of A and B, and the distribution of the lift
res = compare(c)
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.6))
for k in ("A", "B"):
    post = posterior(*c[k])
    lo, hi = post.ppf([.025, .975])
    a0.plot(x, post.pdf(x), color=COL[k], lw=2.4, label=f"{k}: mean {post.mean():.1%}, 95% CrI [{lo:.1%}, {hi:.1%}]")
    band = (x >= lo) & (x <= hi)
    a0.fill_between(x[band], post.pdf(x[band]), color=COL[k], alpha=.15)
a0.set_xlim(.08, .155); pct(a0); a0.set_yticks([]); clean(a0)
a0.set_xlabel("conversion rate"); a0.legend(frameon=False, fontsize=9, loc="upper right")
a0.set_title("Posterior of each variant (flat prior)", loc="left", fontsize=10, weight="bold")
diff = res["pb"] - res["pa"]
bins = np.linspace(-.03, .06, 120)
h, edges = np.histogram(diff, bins=bins, density=True)
mids = (edges[:-1] + edges[1:]) / 2
a1.bar(mids, h, width=edges[1] - edges[0], color=np.where(mids > 0, ORANGE, BLUE), alpha=.75)
a1.axvline(0, color="#334155", lw=1)
a1.text(.025, h.max() * .85, f"P(B > A) = {res['p_b_better']:.0%}\n(area to the right of 0)", fontsize=10, color=ORANGE, weight="bold")
a1.text(-.029, h.max() * .85, f"P(A > B) = {1 - res['p_b_better']:.0%}", fontsize=10, color=BLUE, weight="bold")
lo, hi = res["lift_ci"]
a1.annotate("", xy=(hi, h.max() * .08), xytext=(lo, h.max() * .08), arrowprops=dict(arrowstyle="<->", color="#334155"))
a1.text((lo + hi) / 2, h.max() * .12, f"95% interval [{lo:+.1%}, {hi:+.1%}]", ha="center", fontsize=8.5)
a1.xaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=0)); a1.set_yticks([]); clean(a1)
a1.set_xlabel("lift = rate B - rate A (percentage points)")
a1.set_title("200,000 draws of (B - A): the whole uncertainty in one picture", loc="left", fontsize=10, weight="bold")
fig.suptitle("Same data as module 12: z-test p = 0.11 ('not significant'), yet P(B > A) = 94%. Both are true - they answer different questions.",
             x=.02, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "posteriors.pdf", bbox_inches="tight"); plt.close(fig)

# 3. Day by day: P(B > A) and expected loss
rows = []
for d in range(1, DAYS + 1):
    r = compare(counts(df[df.day <= d]), draws=50_000, seed=d)
    rows.append((d, r["p_b_better"], r["loss_ship_b"], r["loss_keep_a"]))
d_, p_, ls_, lk_ = map(np.array, zip(*rows))
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13, 4.4))
a0.plot(d_, p_, "o-", color=ORANGE, lw=2)
a0.axhline(.95, color=GREY, ls=":"); a0.text(1, .96, "95%", fontsize=8.5, color="#475569")
a0.axhline(.5, color=GREY, ls=":"); a0.text(1, .51, "50% = coin flip", fontsize=8.5, color="#475569")
a0.set_ylim(0, 1); a0.set_xlabel("day of the test"); a0.set_ylabel("P(B > A)")
a0.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0)); clean(a0)
a0.set_title("Probability that B is better, updated every day", loc="left", fontsize=10, weight="bold")
a1.semilogy(d_, ls_, "o-", color=ORANGE, lw=2, label="expected loss if we ship B")
a1.semilogy(d_, lk_, "s-", color=BLUE, lw=2, label="expected loss if we keep A")
a1.axhline(LOSS_THRESHOLD, color=RED, ls="--"); a1.text(1, LOSS_THRESHOLD * 1.15, f"threshold {LOSS_THRESHOLD:.1%}: 'a loss we can live with'",
                                                         fontsize=8.5, color=RED)
first = int(d_[np.argmax(ls_ < LOSS_THRESHOLD)])
a1.annotate(f"day {first}: rule fires...\nbut day 7 it is above again", xy=(first, ls_[first - 1]), xytext=(7.5, .006), fontsize=8.5,
            arrowprops=dict(arrowstyle="->", color="#475569"))
a1.yaxis.set_major_formatter(matplotlib.ticker.PercentFormatter(1.0, decimals=2))
a1.set_xlabel("day of the test"); clean(a1); a1.legend(frameon=False, fontsize=9, loc="lower left")
a1.set_title("Expected loss = E[max(other - chosen, 0)]: the risk of a choice", loc="left", fontsize=10, weight="bold")
fig.suptitle("Decide with a pre-registered rule and a minimum duration - early days are noisy", x=.02, ha="left", weight="bold")
fig.tight_layout(); fig.savefig(OUT / "daily_updates.pdf", bbox_inches="tight"); plt.close(fig)

# 4. Prior sensitivity
priors = [("flat Beta(1,1)", (1, 1), GREY), ("weak Beta(10,90)", (10, 90), GREEN),
          ("strong Beta(500,4500)", (500, 4500), PURPLE), ("wrong & strong Beta(300,700)", (300, 700), RED)]
fig, axes = plt.subplots(1, 4, figsize=(15, 3.8), sharey=False)
xx = np.linspace(.05, .35, 1500)
for ax, (name, pr, col) in zip(axes, priors):
    ax.plot(xx, stats.beta(*pr).pdf(xx), color=col, ls="--", lw=1.6, label="prior")
    for k in ("A", "B"):
        ax.plot(xx, posterior(*c[k], pr).pdf(xx), color=COL[k], lw=2.2, label=f"posterior {k}")
    r = compare(c, pr, draws=100_000)
    ax.set_title(f"{name}\nP(B > A) = {r['p_b_better']:.0%}", loc="left", fontsize=9.5, weight="bold")
    ax.set_xlim(.05, .35 if pr == (300, 700) else .2); pct(ax); ax.set_yticks([]); clean(ax)
axes[0].legend(frameon=False, fontsize=8)
fig.suptitle("The same prior goes on both arms. A strong prior (worth more visitors than the test) pulls both towards it and shrinks the difference.",
             x=.02, ha="left", fontsize=10)
fig.tight_layout(); fig.savefig(OUT / "prior_sensitivity.pdf", bbox_inches="tight"); plt.close(fig)

# 5. Cheat sheet: frequentist vs Bayesian
fig, ax = plt.subplots(figsize=(12.5, 6.6)); ax.axis("off"); ax.set_xlim(0, 12.5); ax.set_ylim(0, 6.8)
rows = [("Question answered", "If A = B, how surprising\nis data like this? (p-value)", "Given the data, how likely\nis B better? P(B > A)"),
        ("Inputs", "data + significance level α", "data + prior (Beta(1,1) = none)"),
        ("Interval", "95% confidence interval:\n95% of such intervals cover the truth", "95% credible interval:\n95% probability the rate is inside"),
        ("Decision", "p < α  -> reject 'no difference'", "expected loss < threshold -> ship"),
        ("Peeking", "inflates false positives", "STILL inflates false wins with a\nfixed threshold - plan the duration"),
        ("Module 12 data", "z = 1.59, p = 0.11", "P(B > A) = 94%, loss 0.02 pt")]
ax.text(.2, 6.45, "", fontsize=1)
box(ax, 3.1 + 2.4, 6.3, "#e2e8f0", 3.4, .5); ax.text(5.5, 6.3, "Frequentist (module 12)", ha="center", va="center", weight="bold")
box(ax, 9.6, 6.3, "#ffedd5", 3.9, .5); ax.text(9.6, 6.3, "Bayesian (this module)", ha="center", va="center", weight="bold")
for i, (lab, f, b) in enumerate(rows):
    y = 5.45 - i * .88
    ax.text(.2, y, lab, fontsize=10, weight="bold", va="center")
    ax.text(5.5, y, f, fontsize=9, ha="center", va="center")
    ax.text(9.6, y, b, fontsize=9, ha="center", va="center")
    ax.plot([.2, 12.3], [y - .44, y - .44], color="#e2e8f0", lw=1)
ax.text(.2, .2, "Recipe: Beta(1 + conversions, 1 + non-conversions) per arm -> draw 100k samples each -> mean(B > A), percentiles of B - A,"
        "\nmean(max(A - B, 0)). For revenue per visitor or averages, use a normal / bootstrap posterior (module 27) instead of Beta.",
        fontsize=9, color="#475569")
ax.set_title("Bayesian vs frequentist A/B testing cheat sheet", loc="left", fontsize=13, weight="bold")
fig.savefig(OUT / "bayes_cheatsheet.pdf", bbox_inches="tight"); plt.close(fig)

# 6. Git corner: configuration layers (defaults -> system -> global -> local -> -c)
fig, (a0, a1) = plt.subplots(1, 2, figsize=(13.5, 5), gridspec_kw=dict(width_ratios=[1, 1.1]))
a0.set_xlim(0, 10); a0.set_ylim(0, 6.4); a0.axis("off")
layers = [("built-in defaults", "what git does with no config", "#f1f5f9"),
          ("--system   /etc/gitconfig", "every user on this machine", "#e2e8f0"),
          ("--global   ~/.gitconfig", "you, in every repository", "#dbeafe"),
          ("--local    .git/config", "this repository only", "#dcfce7"),
          ("git -c key=value <cmd>", "this one command only", "#ffedd5")]
for i, (name, scope, fc) in enumerate(layers):
    y = .7 + i * 1.12
    box(a0, 4.6, y, fc, 8.2, .8)
    a0.text(.8, y + .1, name, fontsize=9.5, weight="bold", family="monospace", va="center")
    a0.text(.8, y - .23, scope, fontsize=8.5, color="#475569", va="center")
a0.annotate("", xy=(9.5, 5.3), xytext=(9.5, .5), arrowprops=dict(arrowstyle="->", color=RED, lw=2))
a0.text(9.65, 2.9, "later layer\nwins", fontsize=8.5, color=RED, rotation=90, va="center")
a0.set_title("Like a prior updated by data: each layer overrides the one below", loc="left", fontsize=10, weight="bold")
cmds = """git config --list --show-origin --show-scope  # every value + where from
git config --show-origin user.email   # which file sets it?
git config user.email                 # the value that wins
git config --local user.email me@work.example
git config --global init.defaultBranch main
git config --global --edit            # open ~/.gitconfig
git config --unset --local core.pager # remove one key
git -c core.pager=cat log -3          # override for one run
git config --global alias.st 'status -sb'

# ~/.gitconfig: a different identity per folder
[includeIf "gitdir:~/work/"]
    path = ~/.gitconfig-work"""
a1.axis("off"); a1.text(0, 1, cmds, family="monospace", fontsize=8.5, va="top")
a1.text(0, .02, "Never commit secrets (tokens) into a config file.\n.git/config is NOT versioned: teammates do not get it.", fontsize=8.5,
        color="#475569")
a1.set_title("Inspecting and setting config", loc="left", fontsize=10, weight="bold")
fig.tight_layout(); fig.savefig(OUT / "git_config_layers.pdf", bbox_inches="tight"); plt.close(fig)
print("diagrams written to", OUT)
