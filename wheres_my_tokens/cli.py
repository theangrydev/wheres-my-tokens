"""CLI entry point with argparse subcommands."""

import argparse
import sys
import time
from datetime import date, datetime
from pathlib import Path

from . import __version__
from .cache import load_with_cache
from .config import ConfigError, discover_profiles, guessed_pricing, load_config, turn_cost
from .models import Turn, Session

# Every file that the reports write to the output folder, for clean to delete
CHARTS = ["daily_usage.png", "session_bubble.png", "model_timeline.png"] + [
    f"{window}/{chart}.png"
    for window in ("5h", "1w")
    for chart in ("calibration_scatter", "budget_timeline", "logistic_regression")
]


def build_sessions(turns: list[Turn], config: dict) -> list[Session]:
    """Aggregate turns into sessions."""
    by_session: dict[str, list[Turn]] = {}
    for t in turns:
        by_session.setdefault(t.session_id, []).append(t)

    sessions = []
    for sid, session_turns in by_session.items():
        session_turns.sort(key=lambda t: t.timestamp)
        first = session_turns[0]
        s = Session(
            session_id=sid,
            profile_name=first.profile_name,
            project_dir=first.project_dir,
            project_path=first.project_path,
        )
        for t in session_turns:
            s.models.add(t.model)
            s.turn_count += 1
            s.total_input_tokens += t.input_tokens
            s.total_output_tokens += t.output_tokens
            s.total_cache_creation_tokens += t.cache_creation_input_tokens
            s.total_cache_read_tokens += t.cache_read_input_tokens
            if s.first_timestamp is None or t.timestamp < s.first_timestamp:
                s.first_timestamp = t.timestamp
            if s.last_timestamp is None or t.timestamp > s.last_timestamp:
                s.last_timestamp = t.timestamp
            for tool in t.tool_uses:
                s.tool_call_counts[tool] = s.tool_call_counts.get(tool, 0) + 1
            if t.has_thinking:
                s.thinking_turn_count += 1
            s.estimated_cost_usd += turn_cost(config, t)
        sessions.append(s)
    return sessions


def apply_filters(turns: list[Turn], args) -> list[Turn]:
    """Apply CLI filter arguments to turns."""
    filtered = turns
    if hasattr(args, "since") and args.since:
        filtered = [t for t in filtered if t.day >= args.since]
    if hasattr(args, "until") and args.until:
        filtered = [t for t in filtered if t.day <= args.until]
    if hasattr(args, "project") and args.project:
        pat = args.project.lower()
        filtered = [t for t in filtered if pat in t.project_path.lower()]
    if hasattr(args, "model") and args.model:
        pat = args.model.lower()
        filtered = [t for t in filtered if pat in t.model.lower()]
    return filtered


def _day(text: str) -> date:
    try:
        return datetime.strptime(text, "%Y-%m-%d").date()
    except ValueError:
        raise argparse.ArgumentTypeError(f"{text!r} is not a date like YYYY-MM-DD") from None


def _positive(text: str) -> int:
    if not text.isdecimal() or int(text) == 0:
        raise argparse.ArgumentTypeError(f"{text!r} is not a whole number above 0")
    return int(text)


def main(argv=None):
    for stream in (sys.stdout, sys.stderr):
        # Windows can have an encoding without the characters of the bars. Print
        # a question mark for those, and not an error in place of the report.
        if hasattr(stream, "reconfigure"):
            stream.reconfigure(errors="replace")
    try:
        _main(argv)
    except ConfigError as e:
        print(f"Error: {e}", file=sys.stderr)
        sys.exit(1)


def _main(argv):
    parser = argparse.ArgumentParser(
        prog="wheres-my-tokens",
        description=(
            "Find out what's eating your Claude Code session limits. "
            "Parses local Claude Code data to show where tokens go "
            "and what to change."
        ),
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    parser.add_argument("--profile", dest="profiles", action="append",
                        help="Claude profile directory (default: auto-discover)")
    parser.add_argument("--no-cache", action="store_true",
                        help="Skip loading/saving parsed data cache")
    parser.add_argument("--refresh-cache", action="store_true",
                        help="Force re-parse all files")
    parser.add_argument("--config", type=str, default=None,
                        help="Your own settings file, for prices, output_dir and top_n")
    parser.add_argument("--since", type=_day, help="Only data from this day on (YYYY-MM-DD)")
    parser.add_argument("--until", type=_day,
                        help="Only data up to and including this day (YYYY-MM-DD)")
    parser.add_argument("--project", type=str, help="Filter by project name")
    parser.add_argument("--model", type=str, help="Filter by model name")
    parser.add_argument("--profile-filter", type=str, dest="profile_filter",
                        help="Filter by profile name")
    parser.add_argument("-n", type=_positive, default=None, help="Top-N items in reports")
    parser.add_argument("--output-dir", type=str, default=None,
                        help="Output directory for charts")

    subs = parser.add_subparsers(dest="command", help="Report to generate")

    # Core reports
    subs.add_parser("limits", help="What's eating your session limit? (start here)")
    subs.add_parser("summary", help="Quick usage overview")
    subs.add_parser("daily", help="Usage trends over time")
    subs.add_parser("visualize", help="Generate shareable charts")

    # Advanced
    analyze_p = subs.add_parser(
        "analyze",
        help="Reverse-engineer limit formula: regression, scatter plots, budget timeline")
    analyze_p.add_argument(
        "--window", choices=["5h", "1w", "both"], default="both",
        help="Which limit bucket to calibrate against: the 5h session limit, "
             "the 1w weekly limit, or both (default). They are separate buckets "
             "with separate causes, so each gets its own fit and writes charts "
             "to its own output/<window>/ subdirectory.")
    analyze_p.add_argument(
        "--group-by", choices=["account", "dir"], dest="group_by", default="account",
        help="Aggregate windows per account (default) or per profile directory. "
             "Limits are per account, so 'dir' splits a shared budget and "
             "undercounts the usage behind each limit event.")

    subs.add_parser("all", help="Run all text reports")
    subs.add_parser("clean", help="Delete generated output and caches")

    args = parser.parse_args(argv)

    if not args.command:
        # Default to limits report (the main thing users want)
        print("Usage: wheres-my-tokens <command>\n", file=sys.stderr)
        print("Reports:", file=sys.stderr)
        print("  limits      What's eating your session limit? (start here)", file=sys.stderr)
        print("  summary     Quick usage overview", file=sys.stderr)
        print("  daily       Usage trends over time", file=sys.stderr)
        print("  visualize   Generate shareable charts\n", file=sys.stderr)
        print("Advanced:", file=sys.stderr)
        print("  analyze     Reverse-engineer limit formula: regression, scatter plots, budget timeline\n", file=sys.stderr)
        print("Other:", file=sys.stderr)
        print("  all         Run all text reports", file=sys.stderr)
        print("  clean       Delete generated output and caches\n", file=sys.stderr)
        print("Run 'wheres-my-tokens limits' to get started.", file=sys.stderr)
        return

    # Handle clean command early (doesn't need data loading)
    if args.command == "clean":
        _run_clean(config_path=Path(args.config) if args.config else None,
                   output_dir=args.output_dir)
        return

    if args.command == "analyze" and any([args.project, args.model, args.since, args.until]):
        print("Error: --project, --model, --since, and --until filters cannot be used with the 'analyze' command.", file=sys.stderr)
        print("The statistical calibration requires your complete, unfiltered token history to calculate limit budgets accurately.", file=sys.stderr)
        sys.exit(1)

    # Load config
    config_path = Path(args.config) if args.config else None
    config = load_config(config_path)
    top_n = args.n or config["top_n"]
    output_dir = Path(args.output_dir or config["output_dir"]).expanduser()

    # Discover profiles
    profiles = discover_profiles(args.profiles)
    if not profiles:
        print("No Claude Code profiles found. Check ~/.claude* directories.", file=sys.stderr)
        sys.exit(1)
    if args.profile_filter:
        # Before loading: a request that is in two profiles counts for the first
        # one, which can be the one that the filter leaves out
        names = [p.name for p in profiles]
        profiles = [p for p in profiles if args.profile_filter.lower() in p.name.lower()]
        if not profiles:
            raise ConfigError(f"No profile has {args.profile_filter!r} in its name: "
                              f"there are {', '.join(names)}")

    print(f"Found {len(profiles)} profile(s): {', '.join(p.label for p in profiles)}",
          file=sys.stderr)

    # Load data
    t0 = time.time()
    turns = load_with_cache(
        profiles,
        use_cache=not args.no_cache,
        refresh=args.refresh_cache,
    )
    elapsed = time.time() - t0
    print(f"  Loaded {len(turns)} turns in {elapsed:.1f}s", file=sys.stderr)

    turns = apply_filters(turns, args)
    if not turns:
        print("No data after applying filters.", file=sys.stderr)
        sys.exit(1)

    print(f"  Analyzing {len(turns)} turns...\n", file=sys.stderr)

    # A missing price is otherwise invisible, as the reports still print a cost
    for model, entry in guessed_pricing(config, (t.model for t in turns)).items():
        print(f"  Warning: no prices for {model}, so its costs are a guess "
              f"(using {entry}). Add it to your own settings file and pass that "
              f"with --config.", file=sys.stderr)

    # Build sessions
    sessions = build_sessions(turns, config)

    # Dispatch
    ctx = ReportContext(turns=turns, sessions=sessions, config=config,
                        profiles=profiles, top_n=top_n, output_dir=output_dir,
                        window=getattr(args, "window", "both"),
                        group_by=getattr(args, "group_by", "account"))

    text_reports = ["limits", "summary", "daily"]

    if args.command == "all":
        for cmd in text_reports:
            _run_report(cmd, ctx)
    elif args.command == "visualize":
        _run_visualize(ctx)
    else:
        _run_report(args.command, ctx)


class ReportContext:
    """Shared context passed to all report modules."""
    def __init__(self, turns, sessions, config, profiles, top_n, output_dir,
                 window="both", group_by="account"):
        self.turns = turns
        self.sessions = sessions
        self.config = config
        self.profiles = profiles
        self.top_n = top_n
        self.output_dir = output_dir
        self.window = window
        self.group_by = group_by


def _run_report(name: str, ctx: ReportContext):
    report_map = {
        "limits": "wheres_my_tokens.reports.limit_impact",
        "summary": "wheres_my_tokens.reports.summary",
        "daily": "wheres_my_tokens.reports.daily",
        "analyze": "wheres_my_tokens.reports.analyze",
    }
    module_name = report_map.get(name)
    if not module_name:
        print(f"Unknown report: {name}", file=sys.stderr)
        return
    import importlib
    mod = importlib.import_module(module_name)
    mod.run(ctx)


def _run_visualize(ctx: ReportContext):
    from .visualizations import generate_all
    ctx.output_dir.mkdir(parents=True, exist_ok=True)
    generate_all(ctx)


def _run_clean(config_path=None, output_dir=None):
    """Delete the charts and the cache, and nothing else.

    The output folder can be any folder the user names, so only the files that
    this tool writes may go, and a folder only if that leaves it empty.
    """
    from .cache import get_cache_path

    config = load_config(config_path)
    out = Path(output_dir or config["output_dir"]).expanduser()

    cleaned = []

    charts = [out / name for name in CHARTS if (out / name).is_file()]
    # analyze makes these even when it has too few limits to draw a chart
    folders = [folder for folder in sorted({(out / name).parent for name in CHARTS} - {out})
               if folder.is_dir()]
    for chart in charts:
        chart.unlink()
    if charts:
        cleaned.append(f"{len(charts)} charts: {out}")
    if charts or folders:
        for folder in [*folders, out]:
            try:
                folder.rmdir()
                cleaned.append(f"folder: {folder}")
            except OSError:
                pass  # Something else is in it, or it is the current folder

    # Delete pickle cache
    cache_path = get_cache_path()
    if cache_path.exists():
        size = cache_path.stat().st_size / 1024 / 1024
        cache_path.unlink()
        cleaned.append(f"cache ({size:.1f} MB): {cache_path}")

    if cleaned:
        print("Cleaned:")
        for item in cleaned:
            print(f"  {item}")
    else:
        print("Nothing to clean.")
