"""Module 32 - Funnel & conversion analysis from a raw event log.

Run: python 32-funnel-analysis/examples/funnel_demo.py
Creates data/funnel_events.csv the first time (simulated, so the truth is known).
One row per event: user_id, event, timestamp, device, source.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).resolve().parents[2] / "data" / "funnel_events.csv"
SEED = 32
N = 8_000
START = pd.Timestamp("2026-10-05")             # a Monday; the log covers 4 weeks
WEEKS = 4
END = START + pd.Timedelta(weeks=WEEKS)        # we export the log at this moment
WINDOW = pd.Timedelta(days=7)                  # a visit "converts" if it buys within 7 days
STEPS = ["visit", "view_product", "add_to_cart", "checkout", "purchase"]
AOV = 45.0                                     # average order value in EUR
pd.set_option("display.width", 120)

# --- the simulated truth -------------------------------------------------------------
# Probability of moving to the next step, per source (view) and device (purchase).
P_VIEW = {"organic": 0.65, "ads": 0.45, "email": 0.75}
P_CART = {"organic": 0.42, "ads": 0.30, "email": 0.50}
P_CHECKOUT = 0.62
P_PURCHASE = {"desktop": 0.78, "mobile": 0.48}  # the mobile payment form is broken-ish
ADS_SHARE = [0.20, 0.30, 0.40, 0.50]           # the marketing team buys more ads every week
P_MOBILE = 0.6
P_DEEP_LINK = 0.20                             # email users who land directly on their saved cart


def make_events(seed=SEED):
    rng = np.random.default_rng(seed)
    rows = []
    for uid in range(1, N + 1):
        week = (uid - 1) * WEEKS // N
        ads = ADS_SHARE[week]
        source = rng.choice(["ads", "organic", "email"], p=[ads, (1 - ads) * 0.7, (1 - ads) * 0.3])
        device = "mobile" if rng.random() < P_MOBILE else "desktop"
        t = START + pd.Timedelta(weeks=week) + pd.Timedelta(seconds=float(rng.uniform(0, 7 * 86400)))
        events = [("visit", t)]
        deep_link = source == "email" and rng.random() < P_DEEP_LINK
        if deep_link:                                              # skips view_product
            t += pd.Timedelta(seconds=float(rng.exponential(20)))
            events.append(("add_to_cart", t))
            reached_cart = True
        else:
            reached_cart = False
            if rng.random() < P_VIEW[source]:
                t += pd.Timedelta(seconds=float(rng.exponential(60)))
                events.append(("view_product", t))
                if rng.random() < P_CART[source]:
                    t += pd.Timedelta(seconds=float(rng.exponential(300)))
                    events.append(("add_to_cart", t))
                    reached_cart = True
        if reached_cart and rng.random() < P_CHECKOUT:
            # a third of shoppers come back later (hours or days) to check out
            later = rng.random() < 0.35
            t += pd.Timedelta(seconds=float(rng.exponential(2 * 86400 if later else 600)))
            events.append(("checkout", t))
            if rng.random() < P_PURCHASE[device]:
                t += pd.Timedelta(seconds=float(rng.exponential(180)))
                events.append(("purchase", t))
        for e, ts in events:
            if ts < END:                                            # not yet happened at export time
                rows.append((uid, e, ts.floor("s"), device, source))
    df = pd.DataFrame(rows, columns=["user_id", "event", "timestamp", "device", "source"])
    # real logs are messy: a few duplicate events (double clicks)
    dup = df.sample(frac=0.02, random_state=seed)
    return pd.concat([df, dup]).sort_values(["timestamp", "user_id"]).reset_index(drop=True)


def load():
    if not DATA.exists():
        DATA.parent.mkdir(exist_ok=True)
        make_events().to_csv(DATA, index=False)
    return pd.read_csv(DATA, parse_dates=["timestamp"])


def first_times(ev):
    """One row per user, one column per step: the FIRST time the user did that step (NaT if never)."""
    wide = ev.pivot_table(index="user_id", columns="event", values="timestamp", aggfunc="min")
    wide = wide.reindex(columns=STEPS)
    users = ev.groupby("user_id")[["device", "source"]].first()
    return users.join(wide)


def reached(wide, ordered=True):
    """Boolean table: did each user reach each step? Ordered = every earlier step done, in time order."""
    out = pd.DataFrame(index=wide.index)
    prev_ok, prev_t = pd.Series(True, index=wide.index), None
    for s in STEPS:
        ok = wide[s].notna()
        if ordered:
            ok &= prev_ok
            if prev_t is not None:
                ok &= wide[s] >= prev_t
        out[s] = ok
        prev_ok, prev_t = ok, wide[s]
    return out


def funnel_table(r):
    users = r.sum()
    t = pd.DataFrame({"users": users})
    t["step_conv"] = users / users.shift(1)               # of those at the previous step
    t["overall_conv"] = users / users.iloc[0]             # of all visitors
    t["lost"] = users.shift(1) - users                    # users who stopped right before this step
    return t


def fmt(t):
    f = t.copy()
    for c in ("step_conv", "overall_conv"):
        f[c] = f[c].map(lambda v: "" if pd.isna(v) else f"{v:6.1%}")
    f["lost"] = f["lost"].map(lambda v: "" if pd.isna(v) else f"{int(v):5d}")
    return f.to_string()


def mature(wide):
    """Visits whose full 7-day window ended before the export."""
    return wide["visit"] + WINDOW <= END


def mix_decomposition(wide, conv, seg, a, b):
    """Split the change in overall conversion between period a and b into a rate effect and a mix effect."""
    week = ((wide.visit - START).dt.days // 7) + 1
    g = pd.DataFrame({"week": week, "seg": wide[seg], "conv": conv})
    rate = g.groupby(["week", "seg"]).conv.mean().unstack()
    share = g.groupby("week").seg.value_counts(normalize=True).unstack()
    total = (rate * share).sum(axis=1)
    rate_effect = ((rate.loc[b] - rate.loc[a]) * share.loc[a]).sum()     # same mix, new rates
    mix_effect = ((share.loc[b] - share.loc[a]) * rate.loc[b]).sum()     # new mix, at the new rates
    return rate, share, total, rate_effect, mix_effect


def main():
    ev = load()
    print(f"1. The raw event log: {len(ev):,} rows, {ev.user_id.nunique():,} users, "
          f"{ev.timestamp.min():%Y-%m-%d} to {ev.timestamp.max():%Y-%m-%d}")
    print(ev.head(6).to_string(index=False))
    n_dup = ev.duplicated().sum()
    ev = ev.drop_duplicates()
    print(f"   removed {n_dup} exact duplicate rows (double clicks)")

    wide = first_times(ev)
    r = reached(wide)
    bought = wide.purchase.notna()                        # bought by ANY path (used from section 5 on)
    print("\n2. The funnel (ordered: each step after the previous one)")
    print(fmt(funnel_table(r)))

    t = funnel_table(r)
    worst = t.step_conv.idxmin()
    most_lost = t.lost.idxmax()
    print(f"   lowest step conversion: -> {worst} ({t.step_conv[worst]:.1%})   "
          f"most users lost: -> {most_lost} ({int(t.lost[most_lost])})")

    ru = reached(wide, ordered=False)
    print("\n3. Ordered vs unordered funnel")
    for s in STEPS:
        print(f"   {s:<13} ordered {r[s].sum():5d}   unordered {ru[s].sum():5d}")
    skip = ru.add_to_cart & ~ru.view_product
    print(f"   {skip.sum()} users added to cart without viewing a product "
          f"(sources: {wide.loc[skip, 'source'].value_counts().to_dict()}) -> email deep links to a saved cart")

    print("\n4. Funnel by device (step conversion)")
    by_dev = {d: funnel_table(r[wide.device == d]).step_conv for d in ("desktop", "mobile")}
    print(pd.DataFrame(by_dev).iloc[1:].map(lambda v: f"{v:6.1%}").to_string())
    ck = r.checkout
    tab = pd.crosstab(wide.device[ck], r.purchase[ck])
    chi2, p, _, _ = stats.chi2_contingency(tab)
    print(f"   checkout -> purchase: chi-square = {chi2:.1f}, p = {p:.1g}   (module 08)")

    print("\n5. Funnel by source (overall conversion visit -> purchase)")
    by_src = pd.DataFrame({"visit": r.visit, "purchase": bought}).groupby(wide.source).agg(visitors=("visit", "sum"), buyers=("purchase", "sum"))
    by_src["conv"] = by_src.buyers / by_src.visitors
    print(by_src.assign(conv=by_src.conv.map(lambda v: f"{v:.1%}")).to_string())

    print("\n6. Time to convert (buyers only, visit -> purchase)")
    buy = bought
    hours = (wide.purchase - wide.visit)[buy].dt.total_seconds() / 3600
    print(f"   median {hours.median() * 60:.0f} min, mean {hours.mean():.1f} h (the mean is pulled up by a long tail)")
    for lim, lab in [(1, "1 hour"), (24, "1 day"), (72, "3 days"), (168, "7 days")]:
        print(f"   bought within {lab:<7}: {(hours <= lim).mean():6.1%} of buyers")

    print("\n7. Conversion window: recent visitors have not had their 7 days yet")
    in_window = buy & ((wide.purchase - wide.visit) <= WINDOW)
    week = ((wide.visit - START).dt.days // 7) + 1
    m = mature(wide)
    age = (END - wide.visit).dt.total_seconds() / 86400            # days between the visit and the export
    bucket = pd.cut(age, [0, 1, 3, 7, 99], labels=["< 1 day", "1-3 days", "3-7 days", "> 7 days"])
    tab = in_window.groupby(bucket, observed=True).agg(visitors="size", conv="mean")
    print("   visit age at export   visitors   conversion so far")
    for k, row in tab.iterrows():
        print(f"   {k:<20} {int(row.visitors):9d}   {row.conv:8.1%}")
    print(f"   The youngest visits look worst only because their buyers have not come back yet.\n"
          f"   Fair rule: only count visits whose 7-day window is complete (before {END - WINDOW:%Y-%m-%d}): "
          f"{m.mean():.0%} of visits, conversion {in_window[m].mean():.1%}.")
    wk = pd.DataFrame({"naive": in_window, "w": week}).groupby("w").naive.mean()
    print("   by visit week, naive: " + "  ".join(f"w{k} {v:.1%}" for k, v in wk.items())
          + "  <- week 4 is not finished")

    print("\n8. Why did conversion fall from week 1 to week 3? Rates vs traffic mix")
    full = m & (week <= 3)                                 # weeks with a complete window for everyone
    rate, share, total, re, me = mix_decomposition(wide[full], in_window[full], "source", 1, 3)
    print("   conversion by source and week:")
    print(rate.map(lambda v: f"{v:6.1%}").to_string())
    print("   traffic share by source:")
    print(share.map(lambda v: f"{v:6.0%}").to_string())
    print(f"   overall: week 1 {total[1]:.1%} -> week 3 {total[3]:.1%} ({(total[3] - total[1]) * 100:+.1f} pt)")
    print(f"   = rate effect {re * 100:+.1f} pt + mix effect {me * 100:+.1f} pt   -> mostly MORE ADS TRAFFIC, not a worse site")

    print("\n9. Sizing the opportunity: fix mobile checkout")
    mob = (wide.device == "mobile") & r.checkout
    gap = by_dev["desktop"]["purchase"] - by_dev["mobile"]["purchase"]
    extra = mob.sum() * gap
    weeks_obs = WEEKS
    print(f"   {mob.sum()} mobile checkouts x {gap:.1%} gap to desktop = {extra:.0f} extra orders in {weeks_obs} weeks")
    print(f"   = about {extra / weeks_obs * 52 * AOV:,.0f} EUR a year at {AOV:.0f} EUR per order (upper bound: desktop users may differ)")


if __name__ == "__main__":
    main()
