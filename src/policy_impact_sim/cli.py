"""Command-line interface.

Examples::

    policy-impact-sim                                  # every scenario, terminal table
    policy-impact-sim --scenario sandbox_pilot         # one scenario
    policy-impact-sim --runs 5000 --seed 7             # more precision, new draw
    policy-impact-sim --output-html report.html        # standalone HTML report
    policy-impact-sim --output-json results.json --quiet
    policy-impact-sim --list-scenarios
    policy-impact-sim --empirical-baseline          # the 3,091-case prior table
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from pathlib import Path

from . import __version__
from .report import render_empirical_baseline, render_terminal_all, write_html, write_json
from .scenarios import SCENARIOS, load_scenarios
from .simulator import SimulationConfig, simulate_scenarios

__all__ = ["build_parser", "main"]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="policy-impact-sim",
        description=(
            "Monte Carlo policy and regulatory impact simulator: compares policy "
            "alternatives across business, SMEs, citizens and the regulator."
        ),
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "Scenario keys: " + ", ".join(SCENARIOS) + "\n"
            "Values are illustrative model inputs, not official estimates."
        ),
    )
    parser.add_argument(
        "--scenario",
        "-s",
        action="append",
        metavar="KEY",
        help="scenario key to simulate (repeatable; default: all)",
    )
    parser.add_argument(
        "--list-scenarios",
        action="store_true",
        help="list the built-in scenarios and exit",
    )
    parser.add_argument(
        "--empirical-baseline",
        action="store_true",
        help="print the 3,091-case empirical baseline that the empirical_3091 "
        "scenario uses, and exit",
    )
    parser.add_argument(
        "--runs", "-n", type=int, default=2000, help="Monte Carlo iterations (default 2000)"
    )
    parser.add_argument("--seed", type=int, default=20261206, help="random seed (default 20261206)")
    parser.add_argument(
        "--horizon", type=int, default=None, help="evaluation horizon in years (default 5)"
    )
    parser.add_argument(
        "--discount-rate",
        type=float,
        default=0.045,
        help="annual discount rate as a fraction (default 0.045)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="confidence level for intervals, e.g. 0.95 (default)",
    )
    parser.add_argument(
        "--output-html", metavar="PATH", help="write a standalone HTML report to PATH"
    )
    parser.add_argument("--output-json", metavar="PATH", help="write results as JSON to PATH")
    parser.add_argument("--no-color", action="store_true", help="disable ANSI colours")
    parser.add_argument(
        "--quiet", "-q", action="store_true", help="suppress the terminal table"
    )
    parser.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    """Run the command line interface; returns a process exit code."""
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.list_scenarios:
        for key, scenario in SCENARIOS.items():
            print(f"{key:<24} {scenario.title}")
            print(f"{'':<24} {scenario.summary}")
        return 0

    if args.empirical_baseline:
        print(render_empirical_baseline())
        return 0

    try:
        scenarios = load_scenarios(args.scenario)
    except KeyError as error:
        print(f"error: {error.args[0]}", file=sys.stderr)
        return 2

    try:
        config = SimulationConfig(
            runs=args.runs,
            seed=args.seed,
            discount_rate=args.discount_rate,
            confidence_level=args.confidence,
            horizon=args.horizon,
        )
    except ValueError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2

    started = time.perf_counter()
    results = simulate_scenarios(scenarios, config)
    elapsed = time.perf_counter() - started

    if not args.quiet:
        print(render_terminal_all(results, color=False if args.no_color else None))
        print()
        print(f"Simulated {len(results)} scenario(s) × {config.runs:,} runs in {elapsed:.2f}s.")

    did_something = False
    if args.output_html:
        path = write_html(
            args.output_html,
            results,
            title="Policy impact report",
        )
        print(f"HTML report written to {Path(path).resolve()}", file=sys.stderr)
        did_something = True
    if args.output_json:
        path = write_json(args.output_json, results)
        print(f"JSON results written to {Path(path).resolve()}", file=sys.stderr)
        did_something = True

    if args.quiet and not did_something:
        print(render_terminal_all(results, color=False if args.no_color else None))
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
