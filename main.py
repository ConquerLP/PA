import argparse
import sys
from pathlib import Path

from excel_io import load_path, save_path
from trajectory_planning import (
    DEFAULT_PATH_LIMITS,
    CalculationOptions,
    Variant,
    calculate_path,
)
from trajectory_plotter import (
    sample_reference_path,
    show_plots,
    show_variant_plots,
)

VARIANTS = []
for variant in Variant:
    VARIANTS.append(variant.value)


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Read and export path data from Excel."
    )
    parser.add_argument("inputfile", type=Path, help="Input Excel file/path")
    parser.add_argument(
        "-o",
        "--output",
        type=Path,
        default=Path("ouput.xlsx"),
        help="Output Excel file/path (default: ouput.xlsx)",
        required=False,
    )
    parser.add_argument(
        "variant",
        nargs="?",
        choices=VARIANTS,
        help="Variant to calculate (default: variant2)",
    )
    parser.add_argument(
        "-all",
        "--all",
        action="store_true",
        help="Calculate all three variants",
    )
    check_options = parser.add_mutually_exclusive_group()
    check_options.add_argument(
        "-yes-check",
        "--yes-check",
        dest="check",
        action="store_true",
        help="Check and rescale the final trajectory (default)",
    )
    check_options.add_argument(
        "-no-check",
        "--no-check",
        dest="check",
        action="store_false",
        help="Skip the final trajectory check and rescaling",
    )
    parser.set_defaults(check=True)
    args = parser.parse_args()
    if args.all and args.variant is not None:
        parser.error("-all cannot be combined with an explicit variant")

    if args.all:
        outputs = {}
        for variant in VARIANTS:
            filename = f"{args.output.stem}_{variant}{args.output.suffix}"
            outputs[variant] = args.output.with_name(filename)
    else:
        outputs = {args.variant or Variant.VARIANT2.value: args.output}

    try:
        for output in outputs.values():
            if args.inputfile.resolve() == output.resolve() or (
                args.inputfile.exists()
                and output.exists()
                and args.inputfile.samefile(output)
            ):
                raise ValueError("Input and output files must be different.")
        segments, total_length = load_path(args.inputfile)
        limits = DEFAULT_PATH_LIMITS
        results = {}
        for variant in outputs:
            options = CalculationOptions(Variant(variant), check=args.check)
            try:
                results[variant] = calculate_path(
                    segments,
                    total_length,
                    options,
                    limits,
                )
            except ValueError as error:
                raise ValueError(f"{variant}: {error}") from error
        for variant, output in outputs.items():
            save_path(output, *results[variant])

        reference_path = sample_reference_path(segments, total_length)
        if args.all:
            return show_variant_plots(
                results, limits, args.inputfile, reference_path
            )
        return show_plots(
            *next(iter(results.values())),
            limits,
            args.inputfile,
            reference_path,
        )
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    sys.exit(main())
