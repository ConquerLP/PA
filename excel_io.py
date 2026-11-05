from numbers import Real
from pathlib import Path
from zipfile import BadZipFile
from xml.etree.ElementTree import ParseError

import numpy as np
import openpyxl
from openpyxl.utils.exceptions import InvalidFileException


COLUMNS = ("sb", "a_x", "b_x", "c_x", "d_x", "a_y", "b_y", "c_y", "d_y")
OUTPUT_COLUMNS = (
    "tb[s]", "coeff_a_x", "coeff_b_x", "coeff_c_x", "coeff_d_x", 
    "coeff_a_y", "coeff_b_y", "coeff_c_y", "coeff_d_y",
    "coeff_a_alpha", "coeff_b_alpha", "coeff_c_alpha", "coeff_d_alpha",
)

def _number(value, location: str) -> float:
    if isinstance(value, bool) or not isinstance(value, Real):
        raise ValueError(f"{location}: expected a finite number.")
    try:
        result = float(value)
    except (OverflowError, ValueError) as error:
        raise ValueError(f"{location}: expected a finite number.") from error
    if not np.isfinite(result):
        raise ValueError(f"{location}: expected a finite number.")
    return result

def load_path(filename) -> tuple[np.ndarray, float]:
    workbook = None
    try:
        workbook = openpyxl.load_workbook(filename, data_only=True, read_only=True)
        sheet = workbook.active
        if sheet is None:
            raise ValueError("The workbook has no active worksheet.")
        polynomial_pieces = []
        total_length = None
        for row_number, row in enumerate(
            sheet.iter_rows(min_row=2, max_col=9, values_only=True), start=2
        ):
            if all(value is None for value in row):
                continue
            if total_length is not None:
                raise ValueError(f"Row {row_number}: unexpected data after the total length.")
            if row[0] is not None and all(value is None for value in row[1:]):
                total_length = _number(row[0], f"Row {row_number}, column A")
                continue
            polynomial_pieces.append([
                _number(value, f"Row {row_number}, column {chr(65 + index)}")
                for index, value in enumerate(row)
            ])
        if total_length is None:
            raise ValueError("Missing total length row in column A after the polynomial pieces rows.")
        return np.asarray(polynomial_pieces, dtype=np.float64).reshape(-1, 9), total_length
    except (BadZipFile, InvalidFileException, ParseError, KeyError) as error:
        raise ValueError("Cannot read the workbook. Expected a valid Excel .xlsx file.") from error
    finally:
        if workbook is not None:
            workbook.close()

def save_path(filename, polynomial_pieces, total_time, optimal_velocity) -> None:
    polynomial_pieces = np.asarray(polynomial_pieces)
    if polynomial_pieces.ndim != 2 or polynomial_pieces.shape[1] != len(OUTPUT_COLUMNS):
        raise ValueError("polynomial_pieces must be a two-dimensional array with 13 columns.")
    total_time = _number(total_time, "Total time")
    optimal_velocity = _number(optimal_velocity, "Optimal velocity")
    filename = Path(filename)
    filename.parent.mkdir(parents=True, exist_ok=True)
    workbook = openpyxl.Workbook()
    try:
        sheet = workbook.active
        sheet.title = "Path data"
        sheet.append((*OUTPUT_COLUMNS, "v_max"))
        for index, row in enumerate(polynomial_pieces):
            values = [
                _number(value, f"Polynomial Piece {index + 1}, column {OUTPUT_COLUMNS[column]}")
                for column, value in enumerate(row)
            ]
            sheet.append([*values, optimal_velocity])
        sheet.append([total_time])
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
