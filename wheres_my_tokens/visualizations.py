"""Generate shareable charts using matplotlib."""

import sys
from collections import Counter, defaultdict
from datetime import date
from pathlib import Path

from .formatting import format_tokens
from .models import Turn, each_day


def generate_all(ctx):
    """Generate all visualizations to the output directory."""
    output_dir = Path(ctx.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print(f"Generating visualizations to {output_dir}/\n", file=sys.stderr)

    _gen_daily_by_token_type(ctx, output_dir)
    _gen_session_bubble(ctx, output_dir)
    _gen_model_timeline(ctx, output_dir)

    print(f"\nDone! Charts saved to {output_dir}/", file=sys.stderr)


def daily_token_types(turns: list[Turn]) -> tuple[list[date], dict[str, list[int]]]:
    """Tokens of each type on each day, with zeros for days without usage."""
    totals = defaultdict(Counter)
    for t in turns:
        totals[t.day].update({
            "input": t.input_tokens, "output": t.output_tokens,
            "cache_create": t.cache_creation_input_tokens,
            "cache_read": t.cache_read_input_tokens,
        })
    days = each_day(min(totals), max(totals))
    return days, {kind: [totals[day][kind] if day in totals else 0 for day in days]
                  for kind in ("input", "output", "cache_create", "cache_read")}


def daily_model_tokens(turns: list[Turn],
                       top: int = 8) -> tuple[list[date], dict[str, list[int]]]:
    """Tokens of the most used models on each day, and of the others together."""
    by_model = Counter()
    for t in turns:
        by_model[t.model] += t.total_tokens
    shown = [model for model, _ in by_model.most_common(top)]

    by_day = defaultdict(Counter)
    for t in turns:
        by_day[t.model if t.model in shown else "Other models"][t.day] += t.total_tokens
    days = each_day(min(t.day for t in turns), max(t.day for t in turns))
    names = shown + (["Other models"] if len(by_model) > len(shown) else [])
    return days, {name: [by_day[name][day] for day in days] for name in names}


def bubble_sizes(turn_counts: list[int], largest: int = 1200, smallest: int = 10) -> list[float]:
    """Areas in proportion to the turns, however many the longest session has."""
    most = max(turn_counts)
    return [max(largest * count / most, smallest) for count in turn_counts]


def pyplot():
    """matplotlib, set to write files without needing a screen."""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    return plt


def _date_axis(ax):
    """Dates about as often as they fit, for a few days or for a year."""
    import matplotlib.dates as mdates
    locator = mdates.AutoDateLocator()
    ax.xaxis.set_major_locator(locator)
    ax.xaxis.set_major_formatter(mdates.ConciseDateFormatter(locator))


def _save(plt, path):
    plt.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close()
    print(f"  Saved: {path}", file=sys.stderr)


def _gen_daily_by_token_type(ctx, output_dir):
    """Daily usage with one subplot per token type, aggregated across all models."""
    days, totals = daily_token_types(ctx.turns)

    # Only show token types that have data
    active_types = [
        (label, color, totals[key]) for key, label, color in [
            ("cache_read", "Cache Read", "#e74c3c"),
            ("cache_create", "Cache Create", "#f39c12"),
            ("input", "Input", "#2ecc71"),
            ("output", "Output", "#3498db"),
        ] if any(totals[key])
    ]
    if not active_types:
        return

    plt = pyplot()
    fig, axes = plt.subplots(len(active_types), 1, figsize=(14, 3.5 * len(active_types)),
                             sharex=True, squeeze=False)

    for ax, (label, color, tokens) in zip(axes[:, 0], active_types):
        values = [n / 1e9 for n in tokens]
        ax.fill_between(days, values, alpha=0.6, color=color)
        ax.plot(days, values, color=color, linewidth=1.5, alpha=0.8)
        ax.set_ylabel("Tokens (B)", fontsize=10)
        ax.set_title(f"{label} ({format_tokens(sum(tokens))} total)", fontsize=12, fontweight="bold")
        ax.grid(True, alpha=0.2)
        _date_axis(ax)

    axes[-1, 0].set_xlabel("Date", fontsize=11)
    plt.suptitle("Daily Token Usage by Token Type", fontsize=14, fontweight="bold", y=1.01)
    plt.tight_layout()
    _save(plt, output_dir / "daily_usage.png")


def _gen_session_bubble(ctx, output_dir):
    """Bubble chart: sessions by duration, cost, and turn count."""
    sessions = [s for s in ctx.sessions if s.duration_seconds > 0 and s.estimated_cost_usd > 0]
    if not sessions:
        return

    plt = pyplot()
    durations = [s.duration_seconds / 60 for s in sessions]
    costs = [s.estimated_cost_usd for s in sessions]
    sizes = bubble_sizes([s.turn_count for s in sessions])

    # Log scales, as a few sessions are thousands of times larger than most
    fig, ax = plt.subplots(figsize=(12, 7))
    scatter = ax.scatter(durations, costs, s=sizes, alpha=0.5,
                          c=[s.total_tokens for s in sessions], norm="log",
                          cmap="YlOrRd", edgecolors="gray", linewidth=0.5)
    ax.set_xscale("log")
    ax.set_yscale("log")

    ax.set_xlabel("Duration (minutes)", fontsize=12)
    ax.set_ylabel("Estimated Cost (USD)", fontsize=12)
    ax.set_title("Sessions: Duration vs Cost (bubble size = turns)", fontsize=14, fontweight="bold")

    cbar = plt.colorbar(scatter, ax=ax, shrink=0.8)
    cbar.set_label("Total Tokens")
    ax.grid(True, alpha=0.3)

    plt.tight_layout()
    _save(plt, output_dir / "session_bubble.png")


def _gen_model_timeline(ctx, output_dir):
    """Timeline showing model usage over time."""
    days, models = daily_model_tokens(ctx.turns)

    plt = pyplot()
    # Neighbours in this order can be told apart with any kind of colour vision.
    # The last one is for the other models.
    colors = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2",
              "#ec4647", "#95a5a6"]

    fig, ax = plt.subplots(figsize=(14, 6))
    bottom = [0] * len(days)
    for (model, tokens), color in zip(models.items(), colors):
        values = [n / 1e9 for n in tokens]
        ax.bar(days, values, bottom=bottom, color=color,
               label=model[:25], width=0.8)
        bottom = [b + v for b, v in zip(bottom, values)]

    ax.set_ylabel("Tokens (Billions)", fontsize=12)
    ax.set_title("Model Usage Over Time", fontsize=14, fontweight="bold")
    ax.legend(fontsize=9, loc="upper left")
    _date_axis(ax)

    plt.tight_layout()
    _save(plt, output_dir / "model_timeline.png")
