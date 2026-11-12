import argparse
from pathlib import Path
import sys

from excel_io import load_path, save_path

from roboMath2 import calculate_path
from roboMath2 import string_to_CalculationFlags

def main() -> int:
    parser = argparse.ArgumentParser(description="Read and export path data from Excel.")
    parser.add_argument("inputfile", type=Path, help="Input Excel file/path")
    parser.add_argument(
        "-o", "--output", type=Path, default=Path("ouput.xlsx"),
        help="Output Excel file/path (default: ouput.xlsx)",
        required=False
    )
    parser.add_argument(
        "variant", type=str, nargs="?", default="variant1",
        choices=["variant1", "variant2"],
    )
    parser.add_argument(
        "alpha", type=str, nargs="?", default="after",
        choices=["after", "before"],
    )
    args = parser.parse_args()
    try:
        if args.inputfile.resolve() == args.output.resolve() or (
            args.output.exists() and args.inputfile.samefile(args.output)
        ):
            raise ValueError("Input and output files must be different.")
        segments, total_length = load_path(args.inputfile)
        flags = string_to_CalculationFlags(args.variant, args.alpha)
        values, total_time, optimal_velocity = calculate_path(segments, total_length, flags)
        save_path(args.output, values, total_time, optimal_velocity)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
