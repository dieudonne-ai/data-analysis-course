# Module 31 – Bayesian A/B Testing (bonus)

In module 12 the new checkout button (B) converted 12.25 % against 10.65 % for the old one (A), and the z-test said **p = 0.11: not significant**. A manager then asks the natural question: *"So what is the chance that B is better?"* The p-value cannot answer that. Bayesian statistics can: **P(B > A) = 94 %**. In this module you will:

- update a **prior** with data to get a **posterior** (the Beta-Binomial model);
- compute **P(B > A)**, a credible interval for the lift, and the chance the lift is "big enough";
- decide with **expected loss**, which weighs *how likely* a mistake is by *how costly* it is;
- check how much the **prior** matters;
- update the result **day by day**, and see why peeking is still dangerous.

Data: `data/ab_test.csv` from module 12 (4,000 visitors; visitors arrived in `user_id` order over 14 days). The truth is known because it was simulated: A converts at 10 %, B at 12.5 %.

Run it: `python 31-bayesian-ab-testing/examples/bayes_ab.py` (numpy, pandas, scipy).
Rebuild the diagrams: `python 31-bayesian-ab-testing/diagrams/make_diagrams.py`.

## 1. Prior + data = posterior
Diagram: [`diagrams/bayes_update.pdf`](diagrams/bayes_update.pdf)

Bayes' rule: **posterior ∝ prior × likelihood**. What you believed before, times how well each possible value explains the data.

For a conversion rate there is a shortcut. If the prior is a **Beta(a, b)** distribution and you see **k conversions out of n visitors**, the posterior is again a Beta:

  Beta(a, b) + data  →  **Beta(a + k, b + n − k)**

The update is just adding counts. You can read a and b as "fake visitors" seen before the test: Beta(10, 90) means "about 10 %, worth 100 visitors of evidence". **Beta(1, 1)** is flat – every rate from 0 to 100 % equally likely – the usual "no opinion" prior.
```python
from scipy import stats

def posterior(conv, n, prior=(1, 1)):
    a0, b0 = prior
    return stats.beta(a0 + conv, b0 + n - conv)
```
```
2. Prior + data = posterior (Beta-Binomial, flat prior Beta(1, 1))
   A: Beta(1 + 213, 1 + 1787) -> mean 10.69%, 95% credible interval [9.37%, 12.08%]
   B: Beta(1 + 245, 1 + 1755) -> mean 12.29%, 95% credible interval [10.89%, 13.76%]
```
- A **credible interval** says what people *think* a confidence interval says: "there is a 95 % probability that B's rate is between 10.9 % and 13.8 %" (given the model and prior).
- With little data (day 1 in the diagram: 16 of 144) the posterior sits between prior and data. With lots of data (2,000 visitors) the data wins and the prior hardly matters.

## 2. P(B > A): just count the samples
Diagram: [`diagrams/posteriors.pdf`](diagrams/posteriors.pdf)

There is no simple formula for "B's rate minus A's rate", but you do not need one. Draw many samples from each posterior (Monte Carlo, module 27) and do arithmetic on the samples:
```python
pa = posterior(213, 2000).rvs(200_000)
pb = posterior(245, 2000).rvs(200_000)
diff = pb - pa
(diff > 0).mean()                       # P(B > A)
np.percentile(diff, [2.5, 97.5])        # 95% interval for the lift
(diff > 0.01).mean()                    # P(lift > 1 point) - is it worth it?
```
```
3. Comparing the posteriors by simulation
   P(B > A)               = 94.3%
   lift B - A             = +1.60%  95% interval [-0.38%, +3.58%]
   relative lift          = 95% interval [-3%, +37%]
   P(lift > +1 point)     = 72.3%
```
- **p = 0.11 and P(B > A) = 94 % are both correct.** The p-value asks "if A and B were equal, how surprising is this data?". P(B > A) asks "given this data, how likely is B better?". Different questions, different numbers.
- The 95 % interval for the lift is almost the same as module 12's confidence interval (−0.4 to +3.6 points). With a flat prior and plenty of data, the two schools usually agree on the numbers – they disagree on how to *read* them.
- "B is better" is not enough to ship: B might be better by 0.1 point and cost a lot to build. `P(lift > 1 point) = 72 %` answers the business question.

## 3. Expected loss: deciding, not just testing
Diagram: [`diagrams/daily_updates.pdf`](diagrams/daily_updates.pdf)

P(B > A) = 94 % means a 6 % chance that B is worse. But *how much* worse? If it is worse by 0.05 point, nobody cares. **Expected loss** combines the chance and the size of a mistake:

  loss(ship B) = average of max(rate A − rate B, 0) over the samples
```python
loss_ship_b = np.maximum(pa - pb, 0).mean()     # 0 in samples where B wins, the gap where A wins
loss_keep_a = np.maximum(pb - pa, 0).mean()
```
```
4. Expected loss: the cost of being wrong, not just the chance
   ship B -> expected loss 0.0243%   keep A -> expected loss 1.6205%
   rule: ship B when its expected loss < 0.1% -> ship B
```
- Shipping B costs us on average 0.024 conversion points if we are wrong; keeping A costs 1.6 points. The choice is easy.
- The **threshold** (here 0.1 point) is a business decision made *before* the test: "a loss we can live with". Convert it to money: 0.1 point × 100,000 visitors a month × 50 EUR per order = 5,000 EUR a month.
- Expected loss handles the "too close to call" case well: if A and B are nearly identical, both losses are tiny and it does not matter which you pick – so you can stop early and move on.

## 4. How much does the prior matter?
Diagram: [`diagrams/prior_sensitivity.pdf`](diagrams/prior_sensitivity.pdf)
```
5. Prior sensitivity: how much does the prior matter?
   flat Beta(1,1)                         mean A 10.69% | P(B > A) 94.3% | loss ship B 0.0248%
   weak, centred on 10% Beta(10,90)       mean A 10.62% | P(B > A) 93.9% | loss ship B 0.0260%
   strong, centred on 10% Beta(500,4500)  mean A 10.19% | P(B > A) 81.2% | loss ship B 0.0532%
   wrong and strong Beta(300,700)         mean A 17.10% | P(B > A) 86.1% | loss ship B 0.0693%
```
- Put the **same prior on both arms**. Then the prior cannot favour B; it can only pull both arms towards the same value, which makes them look *more alike* (that is why P(B > A) drops with a strong prior).
- A weak prior (100 fake visitors vs 2,000 real ones) changes nothing. A prior worth 5,000 visitors is stronger than the test itself: it dominates.
- Good default: a **weak prior based on history** ("our checkout converts around 10 %, rarely below 5 % or above 20 %") – Beta(10, 90). It mostly helps in the first days, when a handful of visitors can produce silly estimates.
- Always report a sensitivity check like the table above. If the decision flips with a reasonable prior, you do not have enough data.

## 5. Day-by-day updating – and the peeking trap
```
6. Day-by-day updating (yesterday's posterior is today's prior)
   day  visitors   A rate   B rate   P(B>A)   loss ship B   decision
     1       286   12.68%   11.11%    34.5%      2.4211%   wait
     ...
     6      1715   10.53%   12.47%    89.4%      0.0771%   ship B
     7      2000   10.98%   12.16%    79.7%      0.1605%   wait
     ...
    14      4000   10.65%   12.25%    94.6%      0.0236%   ship B
```
- The Bayesian update is **sequential**: yesterday's posterior is today's prior. Updating every day, or once at the end with all the data, gives exactly the same posterior.
- On **day 1**, A looks better (P(B > A) = 34 %). Early days are noise.
- The rule fires on day 6, then *un*-fires on day 7. Watching every day and stopping at the first "ship" is tempting.

A common claim is that Bayesian tests are "immune to peeking". The simulation says otherwise:
```
7. A/A check: how often does a 95% threshold fire when there is no difference?
   look once at the end:   P(B>A) > 95% in 2.5% of A/A tests
   look every day, stop at first 95%: 15.5% of A/A tests -> peeking still inflates false wins
```
In 400 simulated A/A tests (both arms really convert at 11 %), "declare B the winner when P(B > A) > 95 %" fires in 2.5 % of tests if you look once, but in **15.5 %** if you look every day. The posterior is still a correct summary each day – but a decision rule with a fixed threshold, checked 14 times, gets 14 chances to be fooled. What helps:
- fix a **minimum duration** (at least one full week, to cover weekday/weekend patterns) and a **maximum** before you start;
- decide with **expected loss** and a small threshold, rather than P(B > A);
- write the rule down before the test (same as module 12).

## 6. Frequentist or Bayesian?
Diagram: [`diagrams/bayes_cheatsheet.pdf`](diagrams/bayes_cheatsheet.pdf)

| | Frequentist (module 12) | Bayesian (this module) |
|---|---|---|
| Answers | How surprising is the data if A = B? | How likely is B better, and by how much? |
| Extra input | significance level α | a prior |
| Interval | confidence interval | credible interval |
| Decision rule | p < α | expected loss < threshold |
| Easy to explain | "significant / not significant" | "94 % chance B is better; risk 0.02 pt" |
| Peeking | inflates false positives | also inflates false wins with a fixed threshold |

Neither is "right". With a flat prior and enough data the numbers are close. The Bayesian version is easier to explain to a business audience and leads directly to a decision; the frequentist version is the standard in science and regulated fields. Many teams report both.

**Beyond conversion rates**: for revenue per visitor, time on page or other averages, there is no Beta shortcut. Use a normal approximation (posterior ≈ Normal(mean, standard error)) or the bootstrap (module 27) to get samples, then compute P(B > A) and expected loss exactly the same way.

## 7. Checklist for a Bayesian A/B test
1. Before the test: choose the metric, the prior (weak, from history), the loss threshold, and minimum and maximum durations.
2. Randomise properly (module 12) – Bayes does not fix a broken split.
3. Posterior per arm: Beta(a + conversions, b + non-conversions).
4. Draw samples; report P(B > A), the lift with a 95 % interval, P(lift > meaningful size), expected loss of each choice.
5. Decide with expected loss after the minimum duration.
6. Show a prior sensitivity check.
7. Do not present P(B > A) = 94 % as "94 % sure the lift is 1.6 points" – it is about the *sign* of the lift, not its size.

## Git corner: configuration layers
Diagram: [`diagrams/git_config_layers.pdf`](diagrams/git_config_layers.pdf)

Git settings work a bit like a prior updated by data: there is a default, and each more specific layer overrides the one before it. From weakest to strongest: built-in defaults → `--system` (`/etc/gitconfig`, every user on the machine) → `--global` (`~/.gitconfig`, you, everywhere) → `--local` (`.git/config`, this repository) → `git -c key=value` (this one command).
```bash
git config --list --show-origin --show-scope   # every setting, with the file and scope it comes from
git config --show-origin user.email            # which file sets my email here?
git config user.email                          # the value that wins in this repository
git config --local user.email me@work.example  # this repository only (written to .git/config)
git config --global init.defaultBranch main    # every new repository starts on 'main'
git config --global --edit                     # open ~/.gitconfig in your editor
git config --unset --local core.pager          # remove one key from one layer
git -c core.pager=cat log -3                   # override for a single command
git config --global alias.st 'status -sb'      # 'git st' = short status with branch
```
Use a different identity for work projects automatically, with a conditional include in `~/.gitconfig`:
```ini
[includeIf "gitdir:~/work/"]
    path = ~/.gitconfig-work        # contains [user] email = me@work.example
```
- "Why does git use the wrong email?" → `git config --show-origin user.email` answers in one line.
- `.git/config` is **not** versioned: a teammate who clones the repository does not get your local settings. Team-wide rules belong in committed files (`.gitattributes`, `.gitignore`, hooks set up by a script).
- Never put passwords or tokens in a config file you might share; use a credential helper.

More commands are in the [Git notes](../git-notes/README.md#configuration-layers---show-origin-includeif-and--c).

## Exercises
1. Recompute P(B > A) with only the first 3 days of data. Then with a Beta(10, 90) prior. How different are they, and why?
2. Find the smallest number of visitors per arm (same rates 10.65 % / 12.25 %) at which P(B > A) reaches 99 %.
3. Change the loss threshold to 0.01 point. On which day would the rule fire? Is that test long enough to trust?
4. Run the A/A simulation with "decide on expected loss < 0.1 point" instead of P(B > A) > 95 %. How often do you ship B? Does it matter, given that A and B are identical?
5. Use `data/order_values.csv` and treat the channels `web` and `app` as A and B. Build the posterior of the mean order value with the bootstrap (module 27), then compute P(app > web) and the expected loss in EUR.
6. Run `git config --list --show-origin --show-scope` in this repository. Which settings come from the local layer? Set a `--local` alias, confirm it works, and remove it with `--unset`.
