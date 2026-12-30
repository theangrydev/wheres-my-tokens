"""Limit Impact Analysis — What's eating your 5-hour session limit?

Adds the four token types up by their API prices, to compare one kind of work
with another. That is not the limit's own formula: in the README's data, cache
creation alone predicts limit hits better than cost does, so the project table
shows it too.

This report shows:
1. Where your limit budget goes (by project, action, model)
2. Which patterns burn through limits fastest
3. Concrete recommendations, ranked by their share of the budget
"""

import os
import textwrap
from collections import defaultdict
from math import fsum

from ..config import turn_cost
from ..formatting import (
    format_cost, format_number, format_pct, format_tokens,
    section_header, subsection_header, table, bar_chart,
)

# With the names that older versions of Claude Code used
SUBAGENT_TOOLS = {"Agent", "Task"}
EDITING_TOOLS = {"Edit", "MultiEdit", "NotebookEdit"}
WRITING_TOOLS = EDITING_TOOLS | {"Write"}


def _main_conversations(turns):
    """The turns of each conversation, without those of its subagents.

    A subagent has a conversation of its own, which starts small, so its turns
    say nothing about how the main one grows. A session and its forks are one
    conversation, as the forks go on from where the history ends.
    """
    conversations = defaultdict(list)
    for t in turns:
        if not t.is_sidechain:
            conversations[t.conversation].append(t)
    return conversations.values()


def run(ctx):
    turns = ctx.turns
    sessions = ctx.sessions
    config = ctx.config
    top_n = ctx.top_n

    print(section_header("LIMIT IMPACT ANALYSIS"))
    print("  What's eating your 5-hour session limit?\n")

    print("  Costs are what these tokens would cost on the API. That is not what")
    print("  you pay, and not the limit's own formula, which is not published. It")
    print("  puts all the token types on one scale, to show what uses the most.\n")

    _budget_breakdown(turns, config, top_n)
    _cost_by_action(turns, config)
    _cost_by_model(turns, config)
    _thinking_vs_response(turns, config)
    _session_cost_ranking(sessions, top_n)
    _cost_per_turn_growth(turns, config)
    _what_to_change(turns, config)


def _budget_breakdown(turns, config, top_n):
    """Show where limit budget goes by project."""
    print(subsection_header("Where Your Limit Budget Goes"))

    total_cost = fsum(turn_cost(config, t) for t in turns)
    print(f"  Total estimated limit cost: {format_cost(total_cost)}\n")

    # By project
    proj_stats = defaultdict(lambda: {"cost": 0.0, "turns": 0, "cache_written": 0})
    for t in turns:
        p = proj_stats[t.project_path]
        p["cost"] += turn_cost(config, t)
        p["turns"] += 1
        p["cache_written"] += t.cache_creation_input_tokens

    print(f"  By Project (Top {top_n}):\n")
    sorted_projects = sorted(proj_stats.items(), key=lambda kv: -kv[1]["cost"])
    rows = []
    for proj, d in sorted_projects[:top_n]:
        avg_per_turn = d["cost"] / d["turns"] if d["turns"] > 0 else 0
        rows.append([
            _shorten(proj, 40),
            format_cost(d["cost"]),
            format_pct(d["cost"], total_cost),
            format_tokens(d["cache_written"]),
            format_number(d["turns"]),
            format_cost(avg_per_turn),
        ])
    print(table(
        ["Project", "Limit Cost", "% of Total", "Cache Written", "Turns", "Avg Cost/Turn"],
        rows, "lrrrrr"
    ))
    print("  Look at the tokens written to the cache too. In the README's data they")
    print("  predicted limit hits better than the cost did.\n")


def _cost_by_action(turns, config):
    """What actions consume the most limit budget?"""
    print(subsection_header("Limit Cost by Action Type"))
    print("  What is Claude spending your limit budget on?\n")

    categories = defaultdict(lambda: {"cost": 0.0, "turns": 0})

    for t in turns:
        if not t.tool_uses:
            if t.has_thinking:
                cat = "Thinking + text response"
            else:
                cat = "Text response (no tools)"
        elif not SUBAGENT_TOOLS.isdisjoint(t.tool_uses):
            cat = "Spawning subagent"
        elif not WRITING_TOOLS.isdisjoint(t.tool_uses):
            cat = "Writing/editing code"
        elif "Read" in t.tool_uses:
            cat = "Planning after reading files"
        elif "Bash" in t.tool_uses:
            cat = "Running & analyzing commands"
        elif "Grep" in t.tool_uses or "Glob" in t.tool_uses:
            cat = "Searching codebase"
        elif any("mcp__" in tool for tool in t.tool_uses):
            cat = "MCP tool calls"
        else:
            cat = "Other tool calls"

        c = categories[cat]
        c["cost"] += turn_cost(config, t)
        c["turns"] += 1

    total_cost = fsum(c["cost"] for c in categories.values())

    rows = []
    labels = []
    values = []
    for cat in sorted(categories, key=lambda c: -categories[c]["cost"]):
        c = categories[cat]
        avg = c["cost"] / c["turns"] if c["turns"] > 0 else 0
        rows.append([
            cat[:30],
            format_cost(c["cost"]),
            format_pct(c["cost"], total_cost),
            format_number(c["turns"]),
            format_cost(avg),
        ])
        labels.append(cat[:25])
        values.append(c["cost"])

    print(table(
        ["Action", "Limit Cost", "% of Budget", "Turns", "Avg Cost/Turn"],
        rows, "lrrrr"
    ))
    print(bar_chart(labels[:8], values[:8], format_value=format_cost))


def _cost_by_model(turns, config):
    """Compare limit cost by model."""
    print(subsection_header("Limit Cost by Model"))
    print("  Does model choice affect limit consumption?\n")

    model_stats = defaultdict(lambda: {"cost": 0.0, "turns": 0})
    for t in turns:
        if t.model == "<synthetic>":
            continue
        m = model_stats[t.model]
        m["cost"] += turn_cost(config, t)
        m["turns"] += 1

    total_cost = fsum(m["cost"] for m in model_stats.values())

    rows = []
    for model in sorted(model_stats, key=lambda m: -model_stats[m]["cost"]):
        s = model_stats[model]
        avg = s["cost"] / s["turns"] if s["turns"] > 0 else 0
        rows.append([
            model[:28],
            format_cost(s["cost"]),
            format_pct(s["cost"], total_cost),
            format_number(s["turns"]),
            format_cost(avg),
        ])
    print(table(["Model", "Limit Cost", "% of Budget", "Turns", "Avg Cost/Turn"], rows, "lrrrr"))

    # Highlight if one model costs much more per turn
    avgs = {m: model_stats[m]["cost"] / model_stats[m]["turns"]
            for m in model_stats if model_stats[m]["turns"] > 100}
    if len(avgs) >= 2:
        most = max(avgs, key=avgs.get)
        least = min(avgs, key=avgs.get)
        ratio = avgs[most] / avgs[least] if avgs[least] > 0 else 0
        if ratio > 1.5:
            print(f"  A turn of {most[:20]} costs {ratio:.1f}x as much as one of {least[:20]}.")
            print(f"  Using {least[:20]} for simple tasks would reduce limit usage.\n")


def _thinking_vs_response(turns, config):
    """Break down limit cost into thinking vs non-thinking turns."""
    print(subsection_header("Thinking vs Non-Thinking Turns"))

    thinking_turns = [t for t in turns if t.has_thinking]
    non_thinking = [t for t in turns if not t.has_thinking and t.output_tokens > 0]

    if not thinking_turns:
        print("  No extended thinking detected in your data.\n")
        return

    think_cost = fsum(turn_cost(config, t) for t in thinking_turns)
    non_think_cost = fsum(turn_cost(config, t) for t in non_thinking)
    total = think_cost + non_think_cost

    think_avg = think_cost / len(thinking_turns)
    non_think_avg = non_think_cost / len(non_thinking) if non_thinking else 0

    print(f"  Turns with thinking:    {format_number(len(thinking_turns))} "
          f"({format_cost(think_cost)} total, avg {format_cost(think_avg)}/turn)")
    print(f"  Turns without thinking: {format_number(len(non_thinking))} "
          f"({format_cost(non_think_cost)} total, avg {format_cost(non_think_avg)}/turn)")

    if non_think_avg > 0:
        ratio = think_avg / non_think_avg
        print(f"\n  A turn with thinking costs {ratio:.1f}x as much as one without.")
        if ratio > 3:
            print(f"  Extended thinking is a major limit driver — {format_pct(think_cost, total)} of budget.")
            print(f"  For routine tasks, consider disabling extended thinking.")
    print()


def _session_cost_ranking(sessions, top_n):
    """Rank sessions by limit cost."""
    print(subsection_header(f"Most Expensive Sessions (Top {top_n})"))

    total_cost = fsum(s.estimated_cost_usd for s in sessions)

    sorted_sessions = sorted(sessions, key=lambda s: -s.estimated_cost_usd)[:top_n]
    rows = []
    for s in sorted_sessions:
        avg_per_turn = s.estimated_cost_usd / s.turn_count if s.turn_count > 0 else 0
        rows.append([
            s.session_id[:12],
            _shorten(s.project_path, 30),
            ", ".join(sorted(s.models))[:20],
            format_number(s.turn_count),
            format_cost(s.estimated_cost_usd),
            format_pct(s.estimated_cost_usd, total_cost),
            format_cost(avg_per_turn),
        ])
    print(table(
        ["Session", "Project", "Model", "Turns", "Cost", "% Total", "Cost/Turn"],
        rows, "lllrrrr"
    ))


def _cost_per_turn_growth(turns, config):
    """Show how cost per turn changes as sessions get longer."""
    print(subsection_header("Cost Growth Over Session Length"))
    print("  Does limit consumption per turn increase in longer sessions?\n")

    # Bucket turns by position in session
    buckets = defaultdict(list)
    for conversation in _main_conversations(turns):
        if max(t.position for t in conversation) < 19:
            continue
        for t in conversation:
            i = t.position
            cost = turn_cost(config, t)
            if i < 10:
                buckets["turns 1-10"].append(cost)
            elif i < 25:
                buckets["turns 11-25"].append(cost)
            elif i < 50:
                buckets["turns 26-50"].append(cost)
            elif i < 100:
                buckets["turns 51-100"].append(cost)
            else:
                buckets["turns 100+"].append(cost)

    if not buckets:
        print("  No session with 20 turns or more to tell from.\n")
        return

    rows = []
    bucket_order = ["turns 1-10", "turns 11-25", "turns 26-50", "turns 51-100", "turns 100+"]
    first = buckets.get("turns 1-10")  # A filter can leave them out
    first_avg = fsum(first) / len(first) if first else 0
    for bucket in bucket_order:
        if bucket in buckets:
            vals = buckets[bucket]
            avg = fsum(vals) / len(vals)
            rows.append([
                bucket,
                format_number(len(vals)),
                format_cost(avg),
                f"{avg / first_avg:.1f}x" if first_avg > 0 else "n/a",
            ])
    print(table(["Turn Position", "Samples", "Avg Cost/Turn", "vs First 10"], rows, "lrrr"))
    print()


def _what_to_change(turns, config):
    """Concrete recommendations, ranked by the share of the budget they concern.

    What a change would save can't be known, only what it can't exceed: the
    difference if every turn had been the cheaper kind.
    """
    print(subsection_header("What to Change — Ranked by Limit Impact"))

    costs = {id(t): turn_cost(config, t) for t in turns}
    total_cost = fsum(costs.values())
    recommendations = []  # (cost, what that cost is, title, detail)

    def total(some_turns):
        return fsum(costs[id(t)] for t in some_turns)

    def average(some_turns):
        return total(some_turns) / len(some_turns) if some_turns else 0

    def compare(expensive, cheap, times, title, detail):
        """Recommend the cheap kind of turn if the expensive one costs much more."""
        high, low = average(expensive), average(cheap)
        if low > 0 and high > low * times:
            recommendations.append((
                (high - low) * len(expensive), "up to {:.0f}% less", title,
                detail.format(ratio=f"{high / low:.1f}x as much")))

    # 1. Subagents. Without them the main conversation would do the work, so
    # their whole cost is not what could be saved.
    subagent_cost = total(t for t in turns if t.is_sidechain)
    recommendations.append((
        subagent_cost, "{:.0f}% of the budget goes here", "Reduce subagent spawning",
        f"Subagents used {format_cost(subagent_cost)}. Each one builds up a context of its own. "
        f"Stay in the main conversation for sequential work."
    ))

    # 2. Thinking
    compare([t for t in turns if t.has_thinking],
            [t for t in turns if not t.has_thinking and t.output_tokens > 0], 2,
            "Reduce extended thinking on simple tasks",
            "A turn with thinking costs {ratio} as one without. "
            "Use simpler prompts or a smaller model for routine file operations.")

    # 3. The model that costs the most per turn
    by_model = defaultdict(list)
    for t in turns:
        by_model[t.model].append(t)
    common = [model for model in by_model if len(by_model[model]) > 100]
    if common:
        high = max(common, key=lambda m: average(by_model[m]))
        low = min(common, key=lambda m: average(by_model[m]))
        compare(by_model[high], by_model[low], 1.5,
                f"Use {low[:20]} for routine tasks",
                f"A turn of {high[:20]} costs {{ratio}} as one of {low[:20]}.")

    # 4. Long sessions cost more per turn
    excess = 0
    long_sessions = 0
    for conversation in _main_conversations(turns):
        early = average([t for t in conversation if t.position < 25])
        late = [t for t in conversation if t.position >= 50]
        if early > 0 and average(late) > early * 1.3:
            excess += total(late) - early * len(late)
            long_sessions += 1
    recommendations.append((
        excess, "up to {:.0f}% less", "Start fresh sessions more often",
        f"Every turn reads the whole conversation again. In {long_sessions} long "
        f"session{'' if long_sessions == 1 else 's'}, the turns after the 50th cost "
        f"{format_cost(excess)} more than at the price of the first 25. "
        f"Do it between tasks, not in the middle of one: a fresh session writes its "
        f"context to the cache again."
    ))

    # 5. Whole files written, against edits. Some of them were new files, which
    # can't be edited, so this too is the most it could be.
    writes = [t for t in turns if "Write" in t.tool_uses]
    compare(writes, [t for t in turns if not EDITING_TOOLS.isdisjoint(t.tool_uses)
                     and "Write" not in t.tool_uses], 1.5,
            "Prefer Edit over Write for modifications",
            "A turn that writes a whole file costs {ratio} as one that edits. "
            "Edit sends only the change; Write sends the full file.")

    # Too small to matter, or no cost at all
    recommendations = [r for r in recommendations if r[0] > total_cost * 0.05]
    recommendations.sort(key=lambda r: -r[0])

    if not recommendations:
        print("  No significant optimization opportunities detected.\n")
        return

    for i, (cost, meaning, title, detail) in enumerate(recommendations, 1):
        print(f"  {i}. {title} ({meaning.format(cost / total_cost * 100)})")
        print(textwrap.fill(detail, 76, initial_indent="     ", subsequent_indent="     "))
        print()

    if len(recommendations) > 1:
        print("  These overlap, so the percentages can't be added up.\n")


def _shorten(path: str, max_len: int) -> str:
    home = os.path.expanduser("~")
    if path == home or path.startswith(home + os.sep):
        path = "~" + path[len(home):]
    if len(path) > max_len:
        return "..." + path[-(max_len - 3):]
    return path
