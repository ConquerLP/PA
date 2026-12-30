from pathlib import Path

import numpy as np
import openpyxl

OUTPUT_COLUMNS = (
    "tb[s]",
    "coeff_a_x",
    "coeff_b_x",
    "coeff_c_x",
    "coeff_d_x",
    "coeff_a_y",
    "coeff_b_y",
    "coeff_c_y",
    "coeff_d_y",
    "coeff_a_alpha",
    "coeff_b_alpha",
    "coeff_c_alpha",
    "coeff_d_alpha",
)


def load_path(filename: Path) -> tuple[np.ndarray, float]:
    workbook = openpyxl.load_workbook(filename, data_only=True, read_only=True)
    try:
        sheet = workbook.active
        polynomial_pieces = []
        for row in sheet.iter_rows(min_row=2, max_col=9, values_only=True):
            if row[1] is None:
                total_length = float(row[0])
                break
            polynomial_pieces.append(row)

        return np.asarray(polynomial_pieces, dtype=np.float64), total_length
    finally:
        workbook.close()


def save_path(
    filename: Path,
    polynomial_pieces: list[np.ndarray],
    total_time: float,
    optimal_velocity: float,
) -> None:
    filename.parent.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    try:
        sheet = workbook.active
        sheet.title = "Path data"
        sheet.append((*OUTPUT_COLUMNS, "v_max"))
        velocity = float(optimal_velocity)
        for row in polynomial_pieces:
            values = row.tolist()
            values.append(velocity)
            sheet.append(values)
        sheet.append([float(total_time)])
        for row in sheet.iter_rows(min_row=2):
            for cell in row:
                if cell.value is not None:
                    cell.value = repr(cell.value)
                    cell.data_type = "n"
        sheet.freeze_panes = "B2"
        for column in sheet.columns:
            sheet.column_dimensions[column[0].column_letter].width = 15
        workbook.save(filename)
    finally:
        workbook.close()
