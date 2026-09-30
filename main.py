import argparse
import openpyxl

from path_optimizer import (Optimizer, MAX_SEGMENTS, clear_polynomial,
                            trim_polynomial, extract_weld_path, calculate_optimized_path)
from path_diagrams import show_diagrams


OUTPUT_FILENAME = "optimized_path.xlsx"


# Python-only Excel adapter. Workbook allocation is outside the math kernel.
def load_path(filename, result):
    result.count = 0
    result.total_length = 0.0
    workbook = openpyxl.load_workbook(filename, data_only=True)
    try:
        sheet = workbook.active
        row = 2
        while True:
            sb = sheet.cell(row, 1).value
            if sb is None:
                break
            if sheet.cell(row, 2).value is None:
                result.total_length = sb
                break
            if result.count >= MAX_SEGMENTS:
                raise ValueError("Input exceeds MAX_SEGMENTS.")
            segment = result.segments[result.count]
            segment.sb = sb
            clear_polynomial(segment.x)
            clear_polynomial(segment.y)
            segment.x.degree = 3
            segment.y.degree = 3
            for i in range(4):
                segment.x.coefficients[i] = sheet.cell(row, 2 + i).value
                segment.y.coefficients[i] = sheet.cell(row, 6 + i).value
            trim_polynomial(segment.x)
            trim_polynomial(segment.y)
            result.count += 1
            row += 1
    finally:
        workbook.close()


def export_optimized_path(result, filename=OUTPUT_FILENAME):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Timed polynomials"
    sheet.append(["tb [s]", "coeff_a_x", "coeff_b_x", "coeff_c_x", "coeff_d_x",
                  "coeff_A_y", "coeff_b_y", "coeff_c_y", "coeff_d_y",
                  "alpha [rad]", "alpha [deg]", "v_max [m/s]"])
    for i in range(result.count):
        segment = result.segments[i]
        row = i + 2
        sheet.cell(row, 1, segment.tb)
        for j in range(4):
            sheet.cell(row, 2 + j, segment.x.coefficients[j])
            sheet.cell(row, 6 + j, segment.y.coefficients[j])
        sheet.cell(row, 10, segment.alpha_start_rad)
        sheet.cell(row, 11, segment.alpha_start_deg)
        if segment.velocity_interval.unbounded:
            sheet.cell(row, 12, "unbounded")
        else:
            sheet.cell(row, 12, segment.velocity_interval.upper)
    row = result.count + 2
    sheet.cell(row, 1, result.total_time)
    sheet.cell(row, 12, result.velocity)
    sheet.freeze_panes = "B2"
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 15
    try:
        workbook.save(filename)
    finally:
        workbook.close()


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
