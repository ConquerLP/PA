import argparse
from pathlib import Path
import sys

import numpy as np
from scipy.interpolate import PPoly

from excel_io import load_path, save_path

from roboMath2 import calculate_path
from roboMath2 import string_to_CalculationFlags

def prepare_plot_splines(values, total_time):
    rows = np.asarray(values, dtype=float)
    segment_times = np.append(rows[:, 0], total_time)
    splines = {}
    for axis, start in (("x", 1), ("y", 5), ("alpha", 9)):
        # Excel stores coefficients in ascending order. PPoly expects descending order.
        coefficients = rows[:, start:start + 4][:, ::-1].T
        position = PPoly(coefficients, segment_times, extrapolate=False)
        splines[axis] = (position, position.derivative(), position.derivative(2))
    return splines, segment_times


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
        from plotter import show_plots

        splines, segment_times = prepare_plot_splines(values, total_time)
        show_plots(splines, segment_times, optimal_velocity)
    except (ValueError, OSError) as error:
        print(f"Error: {error}", file=sys.stderr)
        return 1
    
    return 0


if __name__ == "__main__":
    sys.exit(main())
