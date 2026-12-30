"""Daily usage breakdown report."""

from collections import defaultdict
from datetime import timedelta

from ..config import turn_cost
from ..formatting import (
    format_cost, format_number, format_tokens,
    section_header, subsection_header, table, sparkline,
)
from ..models import each_day

TREND_DAYS = 90  # As many as fit on one line


def run(ctx):
    turns = ctx.turns
    config = ctx.config

    print(section_header("Daily Usage Report"))

    # Aggregate by day
    days = defaultdict(lambda: {
        "tokens": 0, "output": 0,
        "turns": 0, "sessions": set(), "cost": 0.0, "models": defaultdict(int),
    })

    for t in turns:
        d = days[t.day]
        d["tokens"] += t.total_tokens
        d["output"] += t.output_tokens
        d["turns"] += 1
        d["sessions"].add(t.session_id)
        d["models"][t.model] += 1
        d["cost"] += turn_cost(config, t)

    first, last = min(days), max(days)

    print(subsection_header("Last 30 Days"))
    rows = []
    for day in sorted(day for day in days if day > last - timedelta(days=30)):
        d = days[day]
        top_model = max(d["models"], key=d["models"].get)
        rows.append([
            day.isoformat(),
            format_number(len(d["sessions"])),
            format_number(d["turns"]),
            format_tokens(d["tokens"]),
            format_tokens(d["output"]),
            format_cost(d["cost"]),
            top_model[:20],
        ])
    print(table(
        ["Date", "Sessions", "Turns", "Total Tokens", "Output", "Est. Cost", "Top Model"],
        rows, "lrrrrrr"
    ))

    # Sparkline of daily totals, with a gap for each day without usage
    print(subsection_header("Daily Token Trend"))
    shown = each_day(max(first, last - timedelta(days=TREND_DAYS - 1)), last)
    totals = [days[day]["tokens"] if day in days else 0 for day in shown]
    active = [total for total in totals if total]
    print(f"  {shown[0]} {sparkline(totals)} {shown[-1]}")
    print(f"  Busiest day: {format_tokens(max(totals))}  "
          f"Average: {format_tokens(sum(active) / max(len(active), 1))} "
          f"on each of {len(active)} days with usage, of {len(shown)}")
    print()

    print(subsection_header("Top 10 Spike Days"))
    rows = []
    for day, d in sorted(days.items(), key=lambda kv: -kv[1]["tokens"])[:10]:
        rows.append([
            day.isoformat(),
            format_tokens(d["tokens"]),
            format_number(d["turns"]),
            format_number(len(d["sessions"])),
            format_cost(d["cost"]),
        ])
    print(table(["Date", "Total Tokens", "Turns", "Sessions", "Est. Cost"], rows, "lrrrr"))

    print(subsection_header("Day of Week Pattern"))
    names = ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"]
    rows = []
    for weekday, name in enumerate(names):
        tokens = [d["tokens"] for day, d in days.items() if day.weekday() == weekday]
        rows.append([name, format_number(len(tokens)), format_tokens(sum(tokens)),
                     format_tokens(sum(tokens) / max(len(tokens), 1))])
    print(table(["Day", "Active Days", "Total Tokens", "Avg/Active Day"], rows, "lrrr"))
