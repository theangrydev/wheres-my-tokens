# Where's My Tokens?

**Find out what's actually burning through your Claude Code session limits.**

Claude Code tells you "80% used" but not *why*. The usage bar doesn't break down which project, model, or token type is eating your session limit, and it says nothing at all about the separate weekly cap. This tool parses your local `~/.claude/` data to show you exactly where your budget goes, and fits simple models to your real rate-limit events, to see what comes before a limit.

There are **two** limits, they behave differently, and which one binds you depends entirely on how you work. Short bursty sessions hit the 5-hour one; anything running continuously hits the weekly one and never sees the other. `analyze` fits them separately.

## The Surprising Finding

**What you write to the cache says more about whether you'll hit a limit than what your usage costs.** That comes from logistic regression over 2.4M real turns and every rate-limit event in them, up to December 2026, fitted separately for each limit:

| model | 5-hour limit | weekly limit |
|---|---:|---:|
| all four token types | **0.777** | **0.802** |
| **cache creation only** | 0.772 | 0.689 |
| cost + cache creation | 0.770 | 0.687 |
| cost-weighted (API $) | 0.664 | 0.647 |
| cache **reads** only | 0.565 | 0.648 |

*(AUC: 0.5 is a coin toss, 1 is perfect. 119 windows that hit the 5-hour limit and 2,668 that didn't; 48 and 300 for the weekly one.)*

- **Cache creation is the best single sign, for both limits.** For the 5-hour limit it does nearly as well alone as all four token types together.
- **Dollar cost adds nothing to it.** On its own, cache creation beats cost by 0.11 on the 5-hour limit. On the weekly one it does by 0.04, which could be chance with only 48 hits. Pair the two and cost's coefficient is negative for the 5-hour limit (-0.25) and about zero for the weekly one (-0.04).
- **Cache reads say little.** They are 97% of all tokens, but on their own they are close to a coin toss for the 5-hour limit. With the other token types in the model, more reads go with slightly *fewer* 5-hour hits (-0.18) and slightly more weekly ones (+0.30).
- **The weekly limit is less clear.** All four token types together do much better than any one of them, but largely because more *input* goes with *fewer* hits (-1.08). A limit is unlikely to work like that. Nearly all of the input falls between late May and early September, so it may only mark a time when the limit was harder to reach.

**This is a pattern in one person's data, not Anthropic's formula**, which isn't published. The limits may also have changed over the year of hits that it covers. Run `wheres-my-tokens analyze` to see what yours says.

**5-hour session limit**: one feature does almost all the work.

![Logistic Regression, 5-hour limit](img/5h/logistic_regression.png)

**Weekly limit**: cache creation has the largest coefficient. The bars show size only, and input's is negative.

![Logistic Regression, weekly limit](img/1w/logistic_regression.png)

**How far to trust the scores:** each is measured on the same windows that the model was fitted on, which flatters the models with more features. The weekly windows also overlap (see `analyze` below), so read those scores as a ranking, and don't compare them with the 5-hour ones.

**Version 0.1.0 published a stronger finding**, with scores up to 0.96 for the weekly limit. It also compared the hits with windows from before the first one and after the last one, when that limit may not have been in force, and it miscounted some requests and limits (see the [changes](CHANGELOG.md)). There is more data now too.

## Understand Your Usage

Run `wheres-my-tokens visualize` to generate shareable charts of your actual consumption:

![Daily Usage](img/daily_usage.png)

## Install

```bash
# Option 1: pipx (recommended — no venv needed)
pipx install git+https://github.com/theangrydev/wheres-my-tokens.git

# Option 2: pip in a venv
git clone https://github.com/theangrydev/wheres-my-tokens.git
cd wheres-my-tokens
python3 -m venv .venv && source .venv/bin/activate
pip install -e .
```

## Quick Start

```bash
# What's eating my limits? (start here)
wheres-my-tokens limits

# Quick overview
wheres-my-tokens summary

# Generate shareable charts
wheres-my-tokens visualize

# Run all reports
wheres-my-tokens all
```

It only reads your files, and sends nothing anywhere. It writes the charts to `./output`, and a cache to `~/.cache/wheres-my-tokens`. `wheres-my-tokens clean` deletes both, and leaves alone anything else in that folder.

## A Worked Example

Try it on made-up data first. In a clone of this repository:

```bash
python3 examples/make_sample.py sample
wheres-my-tokens --profile sample/.claude limits
```

The sample has two projects, with 150 turns of the same work in each. In `shop` they are all in one long session. In `blog` they are in five short ones, with a subagent of 20 turns on a small model.

```text
Project         Limit Cost  % of Total  Cache Written  Turns  Avg Cost/Turn
──────────────  ──────────  ──────────  ─────────────  ─────  ─────────────
/home/ada/shop      $11.38       61.0%         407.2K    150          $0.08
/home/ada/blog       $7.27       39.0%         545.2K    170          $0.04
```

**The long session costs over half as much again for the same work.** Every turn reads the whole conversation from the cache again, so each turn costs more than the one before:

```text
Turn Position  Samples  Avg Cost/Turn  vs First 10
─────────────  ───────  ─────────────  ───────────
turns 1-10          60          $0.05         1.0x
turns 11-25         90          $0.05         0.9x
turns 26-50         50          $0.05         1.0x
turns 51-100        50          $0.07         1.4x
turns 100+          50          $0.10         1.9x
```

**But the short sessions write more to the cache**, as each one starts by writing its context again. That matters, because cache creation is the best single sign of a limit hit (see above). So the advice at the end of the report has two sides:

```text
  1. Start fresh sessions more often (up to 22% less)
     Every turn reads the whole conversation again. In 1 long session, the
     turns after the 50th cost $4.01 more than at the price of the first 25.
     Do it between tasks, not in the middle of one: a fresh session writes
     its context to the cache again.
```

### What the numbers mean

- **A turn** is one request to the model. One prompt of yours can take many turns, as Claude calls its tools.
- **Limit cost** is what the tokens would cost on the API. It is not what you pay on a subscription, and not the limit's own formula, which isn't published. It puts all the token types on one scale.
- **Cache written** is the context that a turn added to the cache. **Cache read** is the context that it reused.
- **"Up to 22% less"** is the most that a change could save, and not a promise. The recommendations overlap, so don't add them up.

## What You'll Learn

### `limits` — The main report
Shows where your limit budget goes (cost-weighted token usage), broken down by:
- **Action type**: writing code, running commands, text responses...
- **Model**: which models cost the most per turn
- **Project**: which codebases consume the most budget
- **Session length**: cost per turn grows in longer sessions

Ends with ranked recommendations based on your actual data.

### `summary` — Quick overview
Total tokens, model breakdown, per-profile stats.

### `daily` — Trends over time
Daily usage, spike days, day-of-week patterns.

### `visualize` — Shareable charts

Generate shareable PNG charts displaying your usage data.

#### Sessions by duration vs cost
![Session Bubble](img/session_bubble.png)

#### Model usage migration over time
![Model Timeline](img/model_timeline.png)

*(Note: The Daily Usage chart at the top of this document is also generated by this command)*

### `analyze` — Advanced
Compare the windows that hit a limit with those that didn't, using your actual rate-limit events. Generates budget timelines, scatter plots, and logistic regression charts.

```bash
wheres-my-tokens analyze                    # both limits (default)
wheres-my-tokens analyze --window 5h        # the 5-hour session limit only
wheres-my-tokens analyze --window 1w        # the weekly limit only
wheres-my-tokens analyze --group-by dir     # per directory, not per account
```

Each window writes its charts to its own `output/<window>/` subdirectory, so the two passes never overwrite each other and can be compared side by side.

A caveat on the weekly fit: control windows are sampled daily rather than weekly, because a week-long window stepped by a week yields only ~45 controls per account per year. Those controls overlap and so are not independent samples — read the weekly AUC as a ranking, not as a calibrated probability, and don't compare its confidence to the 5-hour model's.

#### Budget at each rate-limit hit over time

Grey dots are windows that did *not* hit a limit, so a gap between the two clouds would mean that cost decides it. There isn't one: they overlap for both limits, which is why cost alone predicts hits badly.

![Budget Timeline, 5-hour limit](img/5h/budget_timeline.png)
![Budget Timeline, weekly limit](img/1w/budget_timeline.png)

#### Feature correlations with limit hits
![Calibration Scatter, 5-hour limit](img/5h/calibration_scatter.png)

*(Note: The Logistic Regression charts shown earlier are also generated by this command. Each window writes a full set to `output/<window>/`; only the 5-hour scatter is reproduced here.)*

## Filtering

These go before the name of the report:

```bash
wheres-my-tokens --since 2026-12-01 limits          # from that day on
wheres-my-tokens --until 2026-12-31 limits          # up to that day, included
wheres-my-tokens --project my-app limits            # specific project
wheres-my-tokens --model opus limits                # specific model
wheres-my-tokens --profile-filter claude-other all  # specific profile
wheres-my-tokens -n 5 limits                        # the top 5 projects and sessions
```

Days are in your own time zone. `analyze` needs all your data, so it takes only `--profile-filter`.

## Configuration

The tool comes with [settings](wheres_my_tokens/config.yaml) that list the price of each model. To change them, write a file with only what differs:

```yaml
top_n: 10
output_dir: ./charts
pricing:
  my-model:                   # In USD per million tokens
    input: 4.0
    output: 20.0
    cache_creation_5m: 5.0    # Cache writes that are kept for 5 minutes
    cache_creation_1h: 8.0    # and for 1 hour
    cache_read: 0.2
```

```bash
wheres-my-tokens --config my.yaml limits
```

## Troubleshooting

- **"No Claude Code profiles found"**: it looks for folders in your home folder whose names start with `.claude`. Name any other one with `--profile`, as often as you need.
- **"No prices for ..., so its costs are a guess"**: the model is newer than this version. Add its prices as shown above.
- **There is less data than you expected**: Claude Code deletes old transcripts, after 30 days unless you change `cleanupPeriodDays` in its settings. The tool can only count those that are still there.
- **"Not enough ... limit events"**: `analyze` needs at least 5 hits of a limit to say anything about it.
- **The numbers look out of date**: files that changed are read again by themselves. `--refresh-cache` reads all of them again.

## How It Works

Streams through `~/.claude/projects/**/*.jsonl` files, counts each `requestId` once (resuming or forking a session copies its history to a new file), and builds a database of API turns with token breakdowns. The first run reads all of them, which takes seconds for most people and minutes for millions of turns. Later runs use a pickle cache, and read only the files that changed.

Uses rate-limit messages in the transcripts as ground-truth calibration points for the limit model.

**Budgets are per ACCOUNT, not per directory.** Several profile directories can be logged into the same account (`~/.claude`, `~/.claude-work`, or a fleet of agents all using one login). They then share one budget, and every one of them logs the *same* limit event independently. `analyze` resolves each directory to its account via the OAuth email in `.claude.json` and aggregates there. Pass `--group-by dir` for the old per-directory view, but expect it to undercount: a window filtered to the single directory that happened to log the error misses the usage from every sibling directory that helped cause it.

## Gotchas worth knowing (learned the hard way)

Some of these cost weeks of silently wrong output. They generalise well beyond this tool.

**A string-matching classifier fails silently, so it needs an alarm.** Anthropic reworded the limit message in mid-2026: `"You've hit your limit"` became `"You've hit your weekly limit"` and `"You've hit your session limit"`. The classifier tested for the old substring, which matches neither. Every event for months fell through to `unknown`, downstream stages filter on the type, and the result was not an error — it was empty charts and a timeline that quietly stopped months earlier. `analyze` now warns when >2% of events are unclassified and prints the unmatched text. That alarm found a *second* rename on its first run.

**Don't infer a category from an incidental detail.** The old code decided weekly-vs-session by whether the message quoted a date, on the theory that only weekly resets are far enough out to need one. Both directions are wrong: a session limit hit late in the evening quotes tomorrow's date because the reset crosses midnight, and a weekly limit that resets today quotes a bare time. It now computes the actual reset delta from the message and the event timestamp.

**Don't mix two populations in one model.** The 5-hour and weekly limits are separate buckets with separate causes. Labelling the 5 hours before a *weekly* hit as a positive teaches the model that ordinary usage hits limits, as those 5 hours are usually unremarkable. When version 0.1.0 separated them, every model variant gained roughly 0.14 AUC. They now get separate fits, separate windows and separate output directories.

**Correlation is not discrimination.** For the 5-hour limit, cache *reads* are the second-strongest correlate of budget-at-limit, and the *weakest* single discriminator between a window that hit the limit and one that didn't. They are 97% of all tokens, so they correlate with everything. The biggest number on the dashboard was the least useful one to optimise.

**Count the event, not the log lines.** One limit produces a retry message every few minutes for as long as it holds — days, for a weekly limit — and every profile directory sharing the account logs all of them. Naively that is hundreds of near-identical rows in the training set. Every retry quotes the *same* reset time, so the quoted reset is the event's real identity.

## Requirements

- Python 3.10+
- Claude Code local data in `~/.claude/`

## License

MIT
