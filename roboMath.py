import numpy as np
import math
import string

from numpy.polynomial import Polynomial

from dataclasses import dataclass
from numpy.polynomial import Polynomial

PATH_V_MAX = 12.0 / 60.0  # Maximum path speed: 12 m/min.

VX_MIN = -1.0
VX_MAX =  1.0

VY_MIN = -5.0 / 6.0
VY_MAX =  5.0 / 6.0

# A in m / s ^ 2
AX_MIN = -3.0
AX_MAX =  3.0

AY_MIN = -4.0
AY_MAX =  4.0

# Input in degrees/s; stored in radians/s.
ALPHA_V_MIN = math.radians(-45600.0 / 60.0)
ALPHA_V_MAX = math.radians(45600.0 / 60.0)

# Input in degrees/s^2; stored in radians/s^2.
ALPHA_A_MIN = math.radians(-8550.0)
ALPHA_A_MAX = math.radians(8550.0)

class PolynomialPiece:
    poly_x: Polynomial
    poly_dx: Polynomial
    poly_ddx: Polynomial
    poly_y: Polynomial
    poly_dy: Polynomial
    poly_ddy: Polynomial
    poly_n: Polynomial
    poly_q: Polynomial
    poly_r: Polynomial
    poly_h: Polynomial
    length: float

    def __init__(self, poly_x: Polynomial, poly_y: Polynomial, length: float):
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.length = length
        self.poly_dx = self.poly_x.deriv()
        self.poly_ddx = self.poly_dx.deriv()
        self.poly_dy = self.poly_y.deriv()
        self.poly_ddy = self.poly_dy.deriv()
        self.poly_n = (
            self.poly_dx * self.poly_ddy
            - self.poly_dy * self.poly_ddx
        )
        self.poly_q = self.poly_dx**2 + self.poly_dy**2
        self.poly_r = (
            self.poly_n.deriv() * self.poly_q
            - self.poly_n * self.poly_q.deriv()
        )
        self.poly_h = (
            self.poly_r.deriv() * self.poly_q 
            - 2 * self.poly_r * self.poly_q.deriv()
        )

    def first_extrema(self, selector: str) -> tuple[float, float]:
        if selector == "x":
            poly = self.poly_x
            poly_d = self.poly_dx
        else:
            poly = self.poly_y
            poly_d = self.poly_dy
        values = [poly_d(0.0), poly_d(self.length)]
        c = poly.coef[2]
        d = poly.coef[3]
        if d != 0.0:
            u_candidate = -c / (3.0 * d)
            if 0.0 < u_candidate < self.length:
                values.append(poly_d(u_candidate))
        return min(values), max(values)

    def second_extrema(self, selector: str) -> tuple[float, float]:
        if selector == "x":
            poly_dd = self.poly_dx
        else:
            poly_dd = self.poly_dy
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)


    def first_extrema(self) -> tuple[float, float]:
        1




import scipy as sp


def calculate_path(polynomial_pieces: np.ndarray, total_length: float):
    polynomials_x, polynomials_y = make_polynomials(polynomial_pieces)
    lengths = calculate_offset(polynomial_pieces, total_length)
    polynomial_pieces = []
    for i in range(len(polynomials_x)):
        polynomial_pieces.append(
            PolynomialPiece(
                poly_x = polynomials_x[i],
                poly_y = polynomials_y[i],
                length = lengths[i]
            )
        )
    polynomial_pieces[0].first_extrema("x")
    polynomial_pieces[0].second_extrema("x")
    
    
def make_polynomials(polynomial_pieces: np.ndarray):
    polynomials_x = []
    polynomials_y = []

    for piece in polynomial_pieces:
        polynomials_x.append(Polynomial(piece[1:5]))
        polynomials_y.append(Polynomial(piece[5:9]))

    return polynomials_x[2:-2], polynomials_y[2:-2]
    
def calculate_offset(polynomial_pieces: np.ndarray, total_length: float):
    boundaries = np.append(polynomial_pieces[:, 0], total_length)
    lengths = np.diff(boundaries)   
    return lengths[2:-2]

