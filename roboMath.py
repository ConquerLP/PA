import numpy as np
import math

from numpy.polynomial import Polynomial

from dataclasses import dataclass
from numpy.polynomial import Polynomial

import portion as P

from scipy.interpolate import CubicSpline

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

class TimedPolynomialPiece:
    poly_x: Polynomial
    poly_y: Polynomial
    poly_alpha: Polynomial
    duration: float

    def __init__(self, poly_x, poly_y, duration):
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.duration = duration

    def get_coef(self) -> np.ndarray:
        return np.concatenate([
            self.poly_x.coef,
            self.poly_y.coef,
            self.poly_alpha.coef,
        ])
            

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

    def first_extrema_x(self) -> tuple[float, float]:
        poly = self.poly_x
        poly_d = self.poly_dx
        values = [poly_d(0.0), poly_d(self.length)]
        c = poly.coef[2]
        d = poly.coef[3]
        if d != 0.0:
            u_candidate = -c / (3.0 * d)
            if 0.0 < u_candidate < self.length:
                values.append(poly_d(u_candidate))
        return min(values), max(values)

    def first_extrema_y(self) -> tuple[float, float]:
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

    def second_extrema_x(self) -> tuple[float, float]:
        poly_dd = self.poly_ddx
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)

    def second_extrema_y(self) -> tuple[float, float]:
        poly_dd = self.poly_ddy
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)

    def first_extrema_alpha(self) -> tuple[float, float]:
        values = [
            self.poly_n(0.0) / self.poly_q(0.0),
            self.poly_n(self.length) / self.poly_q(self.length),
        ]
        for root in self.poly_r.roots():
            if abs(root.imag) < 1e-9:
                u_candidate = float(root.real)
                if 0.0 < u_candidate < self.length:
                    values.append(self.poly_n(u_candidate) / self.poly_q(u_candidate))
        return min(values), max(values)

    def second_extrema_alpha(self) -> tuple[float, float]:
        values = [
            self.poly_r(0.0) / self.poly_q(0.0) ** 2,
            self.poly_r(self.length) / self.poly_q(self.length) ** 2,
        ]
        for root in self.poly_h.roots():
            if abs(root.imag) < 1e-9:
                u_candidate = float(root.real)
                if 0.0 < u_candidate < self.length:
                    values.append(self.poly_r(u_candidate) / self.poly_q(u_candidate) ** 2)
        return min(values), max(values)

    def calculate_interval(self, lower_limit, upper_limit, value) -> P.Interval:
        if value > 0:
            interval = P.closed(lower_limit / value, upper_limit / value)
        elif value < 0:
            interval = P.closed(upper_limit / value, lower_limit / value)
        else:
            if lower_limit <= 0 <= upper_limit:
                interval = P.open(-P.inf, P.inf)
            else:
                interval = P.empty()
        return interval

    def calculate_velocity_interval(self, lower_limit, upper_limit, 
                                    derivative_min, derivative_max) ->  P.Interval:
        interval_min = self.calculate_interval(lower_limit, upper_limit, derivative_min)
        interval_max = self.calculate_interval(lower_limit, upper_limit, derivative_max)
        return P.closedopen(0, P.inf) & interval_min & interval_max

    def calculate_acceleration_interval(self, lower_limit, upper_limit, 
                                    derivative_min, derivative_max) ->  P.Interval:
        interval_min = self.calculate_interval(lower_limit, upper_limit, derivative_min)
        interval_max = self.calculate_interval(lower_limit, upper_limit, derivative_max)
        resulting_interval = P.closedopen(0, P.inf) & interval_min & interval_max
        if resulting_interval.empty:
            return P.empty()
        else:
            upper = P.inf if resulting_interval.upper == P.inf else math.sqrt(resulting_interval.upper)
            return P.closed(math.sqrt(resulting_interval.lower), upper)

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
    piece_count = len(polynomial_pieces)
    final_interval = P.closed(0, PATH_V_MAX)
    for i in range(piece_count):
        velocity_x_min, velocity_x_max = polynomial_pieces[i].first_extrema_x()
        acceleration_x_min, acceleration_x_max = polynomial_pieces[i].second_extrema_x()
        velocity_y_min, velocity_y_max = polynomial_pieces[i].first_extrema_y()
        acceleration_y_min, acceleration_y_max = polynomial_pieces[i].second_extrema_y()
        velocity_alpha_min, velocity_alpha_max = polynomial_pieces[i].first_extrema_alpha()
        acceleration_alpha_min, acceleration_alpha_max = polynomial_pieces[i].second_extrema_alpha()
        velocity_x_interval = polynomial_pieces[i].calculate_velocity_interval(
            VX_MIN, VX_MAX, velocity_x_min, velocity_x_max)
        acceleration_x_interval = polynomial_pieces[i].calculate_acceleration_interval(
            AX_MIN, AX_MAX, acceleration_x_min, acceleration_x_max)
        velocity_y_interval = polynomial_pieces[i].calculate_velocity_interval(
            VY_MIN, VY_MAX, velocity_y_min, velocity_y_max)
        acceleration_y_interval = polynomial_pieces[i].calculate_acceleration_interval(
            AY_MIN, AY_MAX, acceleration_y_min, acceleration_y_max)
        velocity_alpha_interval = polynomial_pieces[i].calculate_velocity_interval(
            ALPHA_V_MIN, ALPHA_V_MAX, velocity_alpha_min, velocity_alpha_max)
        acceleration_alpha_interval = polynomial_pieces[i].calculate_acceleration_interval(
            ALPHA_A_MIN, ALPHA_A_MAX, acceleration_alpha_min, acceleration_alpha_max)        
        piece_interval = (
            velocity_x_interval
            & acceleration_x_interval
            & velocity_y_interval
            & acceleration_y_interval
            & velocity_alpha_interval
            & acceleration_alpha_interval
        )
        final_interval = final_interval & piece_interval
    if final_interval.empty or final_interval.upper <= 0:
        # ohhh shit not good
        optimal_velocity = 0
    else:
        optimal_velocity = final_interval.upper
    timed_polynomial_pieces = []
    for i in range(piece_count):
        a_x = polynomial_pieces[i].poly_x.coef[0]
        b_x = polynomial_pieces[i].poly_x.coef[1] * optimal_velocity
        c_x = polynomial_pieces[i].poly_x.coef[2] * optimal_velocity ** 2
        d_x = polynomial_pieces[i].poly_x.coef[3] * optimal_velocity ** 3
        a_y = polynomial_pieces[i].poly_y.coef[0]
        b_y = polynomial_pieces[i].poly_y.coef[1] * optimal_velocity
        c_y = polynomial_pieces[i].poly_y.coef[2] * optimal_velocity ** 2
        d_y = polynomial_pieces[i].poly_y.coef[3] * optimal_velocity ** 3        
        timed_polynomial_pieces.append(
            TimedPolynomialPiece(
                Polynomial([a_x, b_x, c_x, d_x]),
                Polynomial([a_y, b_y, c_y, d_y]),
                polynomial_pieces[i].length / optimal_velocity
            )
        )
    calculate_alpha_spline(timed_polynomial_pieces)
    coef = []
    last_time = 0.0
    for timed_piece in timed_polynomial_pieces:
        row = np.concatenate(([last_time], timed_piece.get_coef()))
        coef.append(row)
        time = timed_piece.duration + last_time
        last_time = time
    return coef, last_time, optimal_velocity
    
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

def calculate_alpha_spline(pieces: list[TimedPolynomialPiece]) -> None:
    piece_times = []
    angles = []
    for piece in pieces:
        piece_times.append(piece.duration)
        dx = piece.poly_x.deriv()
        dy = piece.poly_y.deriv()
        angles.append(math.atan2(dy(0.0), dx(0.0)))
    durations = np.concatenate([
        [0.0],
        np.cumsum(piece_times)
    ])
    last = pieces[-1]
    dx = last.poly_x.deriv()
    dy = last.poly_y.deriv()
    angles.append(math.atan2(dy(last.duration), dx(last.duration)))
    angles = np.unwrap(angles)
    omega_start = calculate_angular_velocity(pieces[0], 0.0)
    omega_end = calculate_angular_velocity(last, last.duration)
    spline = CubicSpline(
        durations,
        angles,
        bc_type=((1, omega_start), (1, omega_end)),
        extrapolate=False
    )
    for i, piece in enumerate(pieces):
        scipy_coefficients = spline.c[:, i]
        numpy_coefficients = scipy_coefficients[::-1]
        piece.poly_alpha = Polynomial(numpy_coefficients)

def calculate_angular_velocity(piece: TimedPolynomialPiece, time: float) -> float:
    dx = piece.poly_x.deriv()
    ddx = piece.poly_x.deriv(2)
    dy = piece.poly_y.deriv()
    ddy = piece.poly_y.deriv(2)
    return (
        (dx(time) * ddy(time) - dy(time) * ddx(time)) /
        (dx(time) ** 2 + dy(time) ** 2)
    )
