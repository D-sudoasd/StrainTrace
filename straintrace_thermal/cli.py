"""Headless, explicit steps for thermal expansion measurements."""

import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    parser = argparse.ArgumentParser(prog="straintrace thermal")
    commands = parser.add_subparsers(dest="step", required=True)
    align = commands.add_parser(
        "align", help="verify clocks and align TIFFs to thermometer records"
    )
    check = commands.add_parser(
        "check", help="check candidate gauges on selected native frames"
    )
    measure = commands.add_parser(
        "measure", help="track reviewed gauges and fit temperature windows"
    )
    report = commands.add_parser(
        "report", help="verify one run and export new PDF files"
    )
    for cmd in (align, check, measure):
        cmd.add_argument("config", type=Path)
    for cmd in (check, measure):
        cmd.add_argument("alignment", type=Path)
    check.add_argument("--frames", nargs="+", type=int, required=True)
    report.add_argument("run", type=Path)
    options = report.add_mutually_exclusive_group()
    options.add_argument("--summary-only", action="store_true")
    options.add_argument("--detailed-output", type=Path)
    for cmd in (align, check, measure, report):
        cmd.add_argument("output", type=Path)
    args = parser.parse_args(argv)
    try:
        if args.step == "report":
            from .report import report as export

            export(
                args.run,
                args.output,
                summary_only=args.summary_only,
                detailed_output=args.detailed_output,
            )
        elif args.step == "measure":
            from .measure import run

            run(args.config, args.alignment, args.output)
        else:
            if args.step == "align":
                from .align import align as compute

                cfg = json.loads(args.config.read_text(encoding="utf-8-sig"))
                data = compute(
                    (args.config.parent / cfg["images"]).resolve(), cfg["alignment"]
                )
            else:
                from .check_regions import check as inspect

                data = inspect(args.config, args.alignment, args.frames)
            data.to_csv(args.output, mode="x", index=False, encoding="utf-8-sig")
    except (
        ValueError,
        KeyError,
        TypeError,
        OSError,
        AssertionError,
        RuntimeError,
        ImportError,
    ) as exc:
        print(f"thermal {args.step}: {exc}", file=sys.stderr)
        return 2
    return 0
