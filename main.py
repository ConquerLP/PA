import argparse

from path_optimizer import (Optimizer, load_path, extract_weld_path,
                            calculate_optimized_path, export_optimized_path)
from path_diagrams import show_diagrams


def main():
    parser = argparse.ArgumentParser(description="Optimize a weld path from an Excel file.")
    parser.add_argument("inputfile", help="Input Excel file")
    args = parser.parse_args()
    optimizer = Optimizer()
    try:
        load_path(args.inputfile, optimizer.input_path)
        extract_weld_path(optimizer.input_path, optimizer.weld_path)
        calculate_optimized_path(optimizer.weld_path, optimizer.workspace, optimizer.result)
        export_optimized_path(optimizer.result)
    except (ValueError, OSError) as error:
        print("Error:", error)
        return
    show_diagrams(optimizer.result, optimizer.result.total_length, args.inputfile)


if __name__ == "__main__":
    main()
