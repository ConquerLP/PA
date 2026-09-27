import openpyxl


FILENAME = "input/Seam_1_coefficients.xlsx"


class Polynomial3:
    def __init__(self, a, b, c, d):
        self.a = a
        self.b = b
        self.c = c
        self.d = d
        
class Polynomial2:
    def __init__(self, a, b, c):
        self.a = a
        self.b = b
        self.c = c
        
class Polynomial1:
    def __init__(self, a, b):
        self.a = a
        self.b = b

class PathSegment:
    def __init__(self, sb, se, x, y):
        self.sb = sb
        self.se = se
        self.x = x
        self.y = y



def load_path():
    workbook = openpyxl.load_workbook(FILENAME, data_only=True)
    sheet = workbook.active

    segments = []
    row = 2

    while True:
        sb = sheet.cell(row, 1).value
        se = sheet.cell(row + 1, 1).value

        if se is None:
            total_length = sb
            break

        x = Polynomial3(
            sheet.cell(row, 2).value,
            sheet.cell(row, 3).value,
            sheet.cell(row, 4).value,
            sheet.cell(row, 5).value
        )

        y = Polynomial3(
            sheet.cell(row, 6).value,
            sheet.cell(row, 7).value,
            sheet.cell(row, 8).value,
            sheet.cell(row, 9).value
        )

        segments.append(PathSegment(sb, se, x, y))

        row += 1

    workbook.close()

    return segments, total_length

def calculate_optimized_path(segments, total_length):
    
    poly_x_primes = []
    poly_y_primes = []
    poly_x_primes_2 = []
    poly_y_primes_2 = []
    
    for segment in segments:
        x = segment.x
        y = segment.y
        u = total_length - segment.sb
        poly_x_primes.append(Polynomial2(x.b, 2 * x.c * u, 3 * x.d * u ** 2))
        poly_y_primes.append(Polynomial2(y.b, 2 * y.c * u, 3 * y.d * u ** 2))
        poly_x_primes_2.append(Polynomial1(2 * x.c, 6 * x.d * u));
        poly_y_primes_2.append(Polynomial1(2 * y.c, 6 * y.d * u));
    
    

def main():
    segments, total_length = load_path()
    
    


if __name__ == "__main__":
    main()