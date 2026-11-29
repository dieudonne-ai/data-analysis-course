"""Module 31 - Bayesian A/B testing: P(B beats A), expected loss and priors.

Run: python 31-bayesian-ab-testing/examples/bayes_ab.py
Uses data/ab_test.csv from module 12 (create it with 12-ab-testing/examples/make_data.py if missing).
Visitors arrived in user_id order over 14 days, so we can also replay the test day by day.
"""
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats

DATA = Path(__file__).resolve().parents[2] / "data" / "ab_test.csv"
DAYS = 14
DRAWS = 200_000                         # Monte Carlo draws from each posterior
LOSS_THRESHOLD = 0.001                  # we accept losing at most 0.1 point of conversion by choosing wrong
rng = np.random.default_rng(31)


def load():
    df = pd.read_csv(DATA)
    df["day"] = (df.user_id - 1) * DAYS // len(df) + 1        # 1..14, about 286 visitors a day
    return df


def counts(df):
    g = df.groupby("group").converted.agg(n="size", conv="sum")
    return {k: (int(r.conv), int(r.n)) for k, r in g.iterrows()}


def posterior(conv, n, prior=(1, 1)):
    """Beta prior + binomial data -> Beta posterior. The update is just adding counts."""
    a0, b0 = prior
    return stats.beta(a0 + conv, b0 + n - conv)


def compare(c, prior=(1, 1), draws=DRAWS, seed=0):
    """Sample both posteriors and summarise the decision quantities."""
    r = np.random.default_rng(seed)
    pa = posterior(*c["A"], prior).rvs(draws, random_state=r)
    pb = posterior(*c["B"], prior).rvs(draws, random_state=r)
    diff = pb - pa
    return {
        "p_b_better": (diff > 0).mean(),
        "lift_mean": diff.mean(),
        "lift_ci": np.percentile(diff, [2.5, 97.5]),
        "rel_lift_ci": np.percentile(diff / pa, [2.5, 97.5]),
        "loss_ship_b": np.maximum(pa - pb, 0).mean(),         # what we lose on average if we ship B and A was better
        "loss_keep_a": np.maximum(pb - pa, 0).mean(),         # what we lose on average if we keep A and B was better
        "pa": pa, "pb": pb,
    }


def main():
    if not DATA.exists():
        raise SystemExit("data/ab_test.csv missing: run python 12-ab-testing/examples/make_data.py first")
    df = load()
    c = counts(df)
    (ca, na), (cb, nb) = c["A"], c["B"]

    print("1. The data (same as module 12)")
    print(f"   A: {ca}/{na} = {ca / na:.2%}   B: {cb}/{nb} = {cb / nb:.2%}")
    pool = (ca + cb) / (na + nb)
    z = (cb / nb - ca / na) / np.sqrt(pool * (1 - pool) * (1 / na + 1 / nb))
    print(f"   frequentist z-test: z = {z:.2f}, p = {2 * stats.norm.sf(abs(z)):.3f}  -> 'not significant'")

    print("\n2. Prior + data = posterior (Beta-Binomial, flat prior Beta(1, 1))")
    for k in ("A", "B"):
        post = posterior(*c[k])
        lo, hi = post.ppf([0.025, 0.975])
        print(f"   {k}: Beta(1 + {c[k][0]}, 1 + {c[k][1] - c[k][0]}) -> mean {post.mean():.2%}, 95% credible interval [{lo:.2%}, {hi:.2%}]")

    print("\n3. Comparing the posteriors by simulation")
    res = compare(c)
    lo, hi = res["lift_ci"]
    rlo, rhi = res["rel_lift_ci"]
    print(f"   P(B > A)               = {res['p_b_better']:.1%}")
    print(f"   lift B - A             = {res['lift_mean']:+.2%}  95% interval [{lo:+.2%}, {hi:+.2%}]")
    print(f"   relative lift          = 95% interval [{rlo:+.0%}, {rhi:+.0%}]")
    print(f"   P(lift > +1 point)     = {(res['pb'] - res['pa'] > 0.01).mean():.1%}")

    print("\n4. Expected loss: the cost of being wrong, not just the chance")
    print(f"   ship B -> expected loss {res['loss_ship_b']:.4%}   keep A -> expected loss {res['loss_keep_a']:.4%}")
    decision = "ship B" if res["loss_ship_b"] < LOSS_THRESHOLD else "keep testing"
    print(f"   rule: ship B when its expected loss < {LOSS_THRESHOLD:.1%} -> {decision}")

    print("\n5. Prior sensitivity: how much does the prior matter?")
    priors = {"flat Beta(1,1)": (1, 1), "weak, centred on 10% Beta(10,90)": (10, 90),
              "strong, centred on 10% Beta(500,4500)": (500, 4500), "wrong and strong Beta(300,700)": (300, 700)}
    for name, pr in priors.items():
        r = compare(c, pr, draws=100_000)
        pa_mean = posterior(*c["A"], pr).mean()
        print(f"   {name:<38} mean A {pa_mean:.2%} | P(B > A) {r['p_b_better']:.1%} | loss ship B {r['loss_ship_b']:.4%}")
    print("   -> a weak prior barely matters; a prior worth more visitors than the data (5000 vs 2000) pulls both arms together")

    print("\n6. Day-by-day updating (yesterday's posterior is today's prior)")
    print("   day  visitors   A rate   B rate   P(B>A)   loss ship B   decision")

    for d in range(1, DAYS + 1):
        cd = counts(df[df.day <= d])
        r = compare(cd, draws=50_000, seed=d)
        dec = "ship B" if r["loss_ship_b"] < LOSS_THRESHOLD else "wait"
        rate = {k: v[0] / v[1] for k, v in cd.items()}
        print(f"   {d:>3}  {sum(v[1] for v in cd.values()):>8}   {rate['A']:6.2%}   {rate['B']:6.2%}   {r['p_b_better']:6.1%}"
              f"   {r['loss_ship_b']:10.4%}   {dec}")

    print("   updating daily with the full data gives the SAME posterior as one update at the end - order does not matter")

    print("\n7. A/A check: how often does a 95% threshold fire when there is no difference?")
    hits_end, hits_peek = 0, 0
    sims = 400
    for s in range(sims):
        r = np.random.default_rng(1000 + s)
        conv = r.random((2, na)) < 0.11                         # both arms really convert at 11%
        peeked = False
        for d in range(1, DAYS + 1):
            m = na * d // DAYS
            cc = {"A": (int(conv[0, :m].sum()), m), "B": (int(conv[1, :m].sum()), m)}
            p = compare(cc, draws=4_000, seed=s * 100 + d)["p_b_better"]
            if p > 0.95:
                peeked = True
            if d == DAYS and p > 0.95:
                hits_end += 1
        hits_peek += peeked
    print(f"   look once at the end:   P(B>A) > 95% in {hits_end / sims:.1%} of A/A tests")
    print(f"   look every day, stop at first 95%: {hits_peek / sims:.1%} of A/A tests -> peeking still inflates false wins")


if __name__ == "__main__":
    main()
