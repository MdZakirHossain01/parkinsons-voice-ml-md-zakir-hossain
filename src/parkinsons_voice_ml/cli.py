"""Command line interface: python -m parkinsons_voice_ml.cli <command>."""

from __future__ import annotations

import argparse
import sys

from . import DISCLAIMER
from .config import PROTOCOLS, load_config
from .data import build_manifest, download, load, write_manifest
from .eda import write_eda_tables
from .models import DISPLAY_NAMES


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="parkinsons_voice_ml", description=DISCLAIMER)
    parser.add_argument("--root", default=".", help="repository root (holds configs/)")
    commands = parser.add_subparsers(dest="command", required=True)
    get = commands.add_parser("download", help="fetch the UCI dataset")
    get.add_argument("--force", action="store_true")
    commands.add_parser("validate", help="check the data and write the manifest")
    commands.add_parser("eda", help="write tables 1-5")
    one = commands.add_parser("reproduce", help="run one protocol with one seed")
    one.add_argument("--protocol", choices=PROTOCOLS, required=True)
    one.add_argument("--seed", type=int, required=True)
    one.add_argument("--models", nargs="+", choices=list(DISPLAY_NAMES))
    commands.add_parser("run-all", help="every protocol and seed, all tables and figures")
    commands.add_parser("figures", help="redraw figures from saved results")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    try:
        config = load_config(args.root)
        if args.command == "download":
            path = download(config, force=args.force)
            print(f"dataset at {path}")
            return 0
        df = load(config.raw_path)
        if args.command == "validate":
            write_manifest(config, df)
            manifest = build_manifest(config, df)
            for key in ("rows", "columns", "n_features", "class_counts", "speaker_codes",
                        "speaker_codes_by_class", "duplicate_rows", "missing_values", "sha256"):
                print(f"{key}: {manifest.get(key)}")
            return 0
        if args.command == "eda":
            write_eda_tables(config, df)
            return 0

        # Imported here so that download/validate work without the modelling stack loading.
        from .plots import write_figures
        from .reporting import all_protocols, run

        if args.command == "figures":
            write_figures(config, df)
            return 0
        write_manifest(config, df)
        write_eda_tables(config, df)
        if args.command == "reproduce":
            run(config, df, [args.protocol], [args.seed], args.models)
        else:
            run(config, df, all_protocols(config), config.evaluation["seeds"])
        write_figures(config, df)
        print(DISCLAIMER)
        return 0
    except (FileNotFoundError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
