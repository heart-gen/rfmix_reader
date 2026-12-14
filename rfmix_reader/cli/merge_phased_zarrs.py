import argparse

from .. import __version__
from ..processing.phase import merge_phased_zarrs

MERGE_DESCRIPTION = (
    "Merge per-chromosome phased Zarr outputs produced by phase_rfmix_chromosome_to_zarr."
)


def build_parser() -> argparse.ArgumentParser:
    """The ``merge-phased-zarrs`` argument parser."""
    parser = argparse.ArgumentParser(prog="merge-phased-zarrs", description=MERGE_DESCRIPTION)
    parser.add_argument(
        "output_path",
        type=str,
        help="Destination path for the merged Zarr store.",
    )
    parser.add_argument(
        "chrom_zarr_paths",
        nargs="+",
        help="Paths to per-chromosome phased Zarr stores to merge.",
    )
    parser.add_argument(
        "--sort",
        action=argparse.BooleanOptionalAction,
        default=True,
        help=(
            "Sort by chromosome and variant_position after concatenation "
            "(default: enabled)."
        ),
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
        help="Show the version of the program and exit.",
    )
    return parser


def main(argv=None) -> None:
    args = build_parser().parse_args(argv)
    merge_phased_zarrs(args.chrom_zarr_paths, args.output_path, sort=args.sort)


if __name__ == "__main__":
    main()
