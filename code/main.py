"""Pipeline for analysis of heart rate variability."""


import argparse
from pathlib import Path

from modules.hrv_pipeline import HrvPipeline
from modules.sources import CsvSource, Source


def parse_args() -> argparse.Namespace:
    """Parses command line arguments."""
    parser = argparse.ArgumentParser(description="HRV analysis pipeline")
    subparsers = parser.add_subparsers(dest="source", required=True)

    csv_parser = subparsers.add_parser("csv", help="read RR intervals from a csv file")
    csv_parser.add_argument(
        "input_file_path",
        type=Path,
        help="path to directory with csv files or single csv file containing RR intervals",
    )

    parser.add_argument(
        "--output", default="data_folder/processed_data", help="path to directory for output"
    )

    return parser.parse_args()


def create_source(args: argparse.Namespace) -> Source:
    """Creates source to process input files of corresponding format."""
    if args.source == "csv":
        return CsvSource(args.input_file_path)
    raise NotImplementedError("No builder was defined for the chosen source.")


if __name__ == "__main__":
    args = parse_args()
    source = create_source(args)
    pipeline = HrvPipeline(source, args.output)
    pipeline.run()
