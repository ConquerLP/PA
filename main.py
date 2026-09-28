import argparse

from path_optimizer import (FILENAME, load_path, extract_weld_path,
                            calculate_optimized_path, export_optimized_path)
from path_diagrams import show_diagrams


def main():
    parser = argparse.ArgumentParser(description="Optimize a weld path from an Excel file.")
    parser.add_argument("inputfile", nargs="?", default=FILENAME,
                        help="Input Excel file (default: %(default)s)")
    args = parser.parse_args()
    try:
        segments, total_length = load_path(args.inputfile)
        segments, total_length = extract_weld_path(segments, total_length)
        result = calculate_optimized_path(segments, total_length)
        export_optimized_path(result)
    except (ValueError, OSError) as error:
        print("Error:", error)
        return
    show_diagrams(result, total_length, args.inputfile)


if __name__ == "__main__":
    main()
