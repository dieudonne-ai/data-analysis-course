# Module 32 – Funnel & Conversion Analysis (bonus)

An online shop asks two questions every Monday: *"Where do we lose our customers?"* and *"Why did conversion drop last week?"* Both are funnel questions. A **funnel** is a sequence of steps a user must go through to reach a goal – here: visit → view a product → add to cart → checkout → purchase. In this module you will:

- turn a raw **event log** (one row per click) into a funnel table;
- read **step conversion**, **overall conversion** and **users lost**;
- compare an **ordered** funnel with an unordered one;
- split the funnel by **segment** (device, traffic source) and test the gap;
- measure **time to convert** and use a fair **conversion window**;
- explain a drop in overall conversion as a **rate effect** plus a **mix effect**;
- put a money value on fixing a step.

Data: `data/funnel_events.csv` (created the first time you run the script). 8,000 visitors over 4 weeks, 17,183 events, simulated so we know the truth: the mobile payment form is bad (48 % of mobile checkouts end in a purchase vs 78 % on desktop), and the marketing team buys more ads every week.

Run it: `python 32-funnel-analysis/examples/funnel_demo.py` (numpy, pandas, scipy).
Rebuild the diagrams: `python 32-funnel-analysis/diagrams/make_diagrams.py`.

## 1. From an event log to "who reached what"
Diagram: [`diagrams/funnel_cheatsheet.pdf`](diagrams/funnel_cheatsheet.pdf)

Web and app data rarely arrive as one row per user. They arrive as an **event log**: one row per thing that happened.
```
 user_id        event           timestamp  device  source
     844        visit 2026-10-05 00:02:05  mobile organic
     844 view_product 2026-10-05 00:02:12  mobile organic
    1326        visit 2026-10-05 00:02:19 desktop organic
   removed 337 exact duplicate rows (double clicks)
```
Clean first (module 04): duplicates from double clicks, bots, your own test accounts. Then **pivot** to one row per user and one column per step, keeping the *first* time each step happened:
```python
wide = ev.pivot_table(index="user_id", columns="event", values="timestamp", aggfunc="min")
wide = wide.reindex(columns=STEPS)            # visit, view_product, add_to_cart, checkout, purchase
```
A user **reached** a step in an *ordered* funnel if they reached the previous step **and** did this step after it:
```python
ok = wide[step].notna() & reached_previous & (wide[step] >= wide[previous_step])
```

## 2. Reading the funnel
Diagram: [`diagrams/funnel_chart.pdf`](diagrams/funnel_chart.pdf)
```
              users step_conv overall_conv   lost
visit          8000                 100.0%
view_product   4569     57.1%        57.1%   3431
add_to_cart    1828     40.0%        22.9%   2741
checkout       1112     60.8%        13.9%    716
purchase        683     61.4%         8.5%    429
```
- **Step conversion** = users at this step ÷ users at the previous step. It tells you how good *this step* is.
- **Overall conversion** = users at this step ÷ visitors. The last row (8.5 %) is "the" conversion rate.
- **Lost** = how many people stopped just before this step.
- Overall conversion is the **product** of the step conversions: 0.571 × 0.400 × 0.608 × 0.614 = 8.5 %. Improving any step by 10 % improves the final rate by 10 %.
- Which step to fix? The lowest step conversion (add to cart, 40 %) and the most users lost (view product, 3,431) point to different steps. Ask a third question too: **how close is the step to money?** Someone who reached checkout has already shown strong intent; winning them back is often cheaper than convincing a casual visitor.

## 3. Ordered vs unordered funnels
```
   add_to_cart   ordered  1828   unordered  2154
   purchase      ordered   683   unordered   804
   326 users added to cart without viewing a product (sources: {'email': 326}) -> email deep links to a saved cart
```
The strict funnel says 683 buyers, but 804 people actually bought. The missing 121 came from a "you left something in your cart" email that links **straight to the cart**: they never fired `view_product`, so the ordered funnel drops them.
- Use the **ordered** funnel to judge each step of one path.
- Use "did they buy at all?" (**unordered**) for business totals – from section 5 on, the script counts every buyer.
- A big gap between the two is a finding in itself: users take shortcuts you did not design for.

## 4. Segments: the average funnel hides one broken step
Diagram: [`diagrams/funnel_by_device.pdf`](diagrams/funnel_by_device.pdf)
```
             desktop  mobile
view_product   57.7%   56.7%
add_to_cart    40.4%   39.7%
checkout       62.3%   59.8%
purchase       82.7%   46.0%
   checkout -> purchase: chi-square = 151.7, p = 8e-35   (module 08)
```
Every step looks the same on both devices – except the last one. Mobile users want to buy as much as desktop users; something in the mobile payment page stops them. You would never see this in the overall funnel.
```python
ck = r.checkout                                          # users who reached checkout
tab = pd.crosstab(wide.device[ck], r.purchase[ck])       # device x bought
chi2, p, _, _ = stats.chi2_contingency(tab)
```
Always split the funnel by **device, traffic source, country, new vs returning, app version**. Look for a step where one segment falls away from the others.

By source (visitor → purchase, any path):
```
         visitors  buyers   conv
ads          2823     150   5.3%
email        1546     289  18.7%
organic      3631     365  10.1%
```
Email visitors already know the shop; ads bring colder traffic. Different sources *should* convert differently – keep this in mind for section 6.

## 5. Time to convert and the conversion window
Diagram: [`diagrams/conversion_window.pdf`](diagrams/conversion_window.pdf)
```
6. Time to convert (buyers only, visit -> purchase)
   median 24 min, mean 14.2 h (the mean is pulled up by a long tail)
   bought within 1 hour :  66.0% of buyers
   bought within 1 day  :  81.6% of buyers
   bought within 7 days :  99.1% of buyers
```
Two thirds of buyers finish in one session; the rest come back hours or days later. So "converted" needs a **window**: *bought within 7 days of the visit*. Pick it from this table (here 7 days catches 99 % of buyers).

The window creates a trap. On export day, someone who visited yesterday has had only 1 of their 7 days:
```
   visit age at export   visitors   conversion so far
   < 1 day                    272       5.9%
   1-3 days                   579       7.8%
   3-7 days                  1149       8.5%
   > 7 days                  6000      10.6%
   by visit week, naive: w1 11.3%  w2 11.1%  w3 9.5%  w4 8.0%  <- week 4 is not finished
```
"Conversion fell to 8 % this week!" is often just this effect. **Rule: only report conversion for visits whose window is over** (visits more than 7 days old). It is the same idea as censoring in survival analysis (module 30) and cohorts in module 25.

## 6. Rate effect vs mix effect
Diagram: [`diagrams/mix_vs_rate.pdf`](diagrams/mix_vs_rate.pdf)

Even with complete windows, conversion fell from 11.3 % (week 1) to 9.5 % (week 3). Is the site getting worse?
```
   conversion by source and week:      traffic share by source:
seg      ads   email organic           seg      ads   email organic
1       5.3%   19.7%   10.1%           1        22%     24%     54%
2       5.8%   19.0%   10.7%           2        29%     21%     49%
3       4.7%   17.7%   10.6%           3        40%     18%     42%
   overall: week 1 11.3% -> week 3 9.5% (-1.8 pt)
   = rate effect -0.3 pt + mix effect -1.5 pt   -> mostly MORE ADS TRAFFIC, not a worse site
```
Overall conversion = Σ (share of segment × conversion of segment). It can move for two reasons:
- **rate effect**: segments convert differently (same mix, new rates) – `Σ (rate₃ − rate₁) × share₁`;
- **mix effect**: the traffic changes composition (more of a low-converting source) – `Σ (share₃ − share₁) × rate₃`.

The two add up exactly to the total change. Here 1.5 of the 1.8 points come from buying more ads traffic, which converts at ~5 %. The product team should not panic; the marketing team should check the cost per *order*, not per visit. (This is a gentle form of Simpson's paradox: the direction of the overall number can even be opposite to every segment.)

## 7. Sizing the opportunity
```
   645 mobile checkouts x 36.6% gap to desktop = 236 extra orders in 4 weeks
   = about 138,134 EUR a year at 45 EUR per order (upper bound: desktop users may differ)
```
**Users at the step × gap to the best segment × value per conversion.** It is an *upper bound*: mobile users may never reach desktop's rate. Still, it turns "mobile is worse" into "fixing the mobile payment page is worth up to ~140k EUR a year" – which is what gets a fix prioritised. Then prove it with an A/B test (modules 12 and 31).

## 8. Checklist for a funnel analysis
1. Define the steps and the goal with the product team; write down the event name for each step.
2. Clean the log: duplicates, bots, internal users, events with impossible timestamps.
3. Pivot to the first time per user per step; decide ordered or unordered.
4. Report users, step conversion, overall conversion and users lost.
5. Choose a conversion window from the time-to-convert curve; exclude visits whose window is not over.
6. Split by segments; test the biggest gaps (chi-square, module 08).
7. When the overall rate moves, split the change into rate and mix effects before blaming the product.
8. Size the opportunity in money, then validate the fix with an A/B test.

## Git corner: the funnel of a commit
Diagram: [`diagrams/git_commit_funnel.pdf`](diagrams/git_commit_funnel.pdf)

A change also goes through a funnel: committed locally → pushed → in a pull request → merged into main → released. Each stage has drop-offs (work that never left a laptop, branches never merged). Git can tell you how far a commit got:
```bash
git branch --contains <sha>                     # local branches that include this commit
git branch -r --contains <sha>                  # ...on the remote: has it been pushed?
git log --oneline main..feature                 # commits on feature that main does not have yet
git merge-base --is-ancestor <sha> main && echo "merged" || echo "not in main"
git tag --contains <sha>                        # which releases shipped it (empty = not released)
git branch --no-merged main                     # branches whose work never reached main
git log --ancestry-path <sha>..main --merges --oneline   # the merge(s) that carried <sha> into main
```
- `--is-ancestor` prints nothing; it answers with its **exit code** (0 = yes, 1 = no), perfect for scripts.
- `main..feature` means "reachable from feature but not from main" – the work still in the funnel.
- In this course every module goes through the full funnel: branch → commit → push → pull request → merge into main.

More commands are in the [Git notes](../git-notes/README.md#the-funnel-of-a-commit---contains---is-ancestor-and---ancestry-path).

## Exercises
1. Change the conversion window to 1 day. How do the funnel and the week-by-week conversion change? Which window would you pick and why?
2. Build the funnel separately for `new` traffic (ads, organic) and `email`. Where does email's advantage come from – early steps or late steps?
3. Compute 95 % confidence intervals for mobile and desktop checkout → purchase rates (module 07). Do they overlap?
4. Redo the rate/mix decomposition with `device` instead of `source`. Is there a device mix effect?
5. Using the simulation in `make_events`, set the mobile purchase rate to 0.78 and re-run. Does the opportunity estimate shrink to about zero?
6. In this repository, pick the commit that added module 31 (`git log --oneline -- 31-bayesian-ab-testing | tail -1`). Check with `git merge-base --is-ancestor` that it is in main, and find the merge commit that brought it in with `--ancestry-path`.
