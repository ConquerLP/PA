import math
from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from enum import Enum

import numpy as np
import portion
from numpy.polynomial import Polynomial
from scipy.integrate import quad
from scipy.interpolate import CubicSpline


class Variant(Enum):
    VARIANT1 = "variant1"
    VARIANT2 = "variant2"
    VARIANT3 = "variant3"


@dataclass(frozen=True)
class CalculationOptions:
    variant: Variant
    check: bool = True


@dataclass(frozen=True)
class PathLimits:
    path_velocity_max: float
    x_axis_velocity_min: float
    x_axis_velocity_max: float
    y_axis_velocity_min: float
    y_axis_velocity_max: float
    alpha_velocity_min: float
    alpha_velocity_max: float
    x_axis_acceleration_min: float
    x_axis_acceleration_max: float
    y_axis_acceleration_min: float
    y_axis_acceleration_max: float
    alpha_axis_acceleration_min: float
    alpha_axis_acceleration_max: float


DEFAULT_PATH_LIMITS = PathLimits(
    path_velocity_max=12.0 / 60.0,
    x_axis_velocity_min=-1.0,
    x_axis_velocity_max=1.0,
    y_axis_velocity_min=-5.0 / 6.0,
    y_axis_velocity_max=5.0 / 6.0,
    alpha_velocity_min=math.radians(-45600.0 / 60.0),
    alpha_velocity_max=math.radians(45600.0 / 60.0),
    x_axis_acceleration_min=-3.0,
    x_axis_acceleration_max=3.0,
    y_axis_acceleration_min=-4.0,
    y_axis_acceleration_max=4.0,
    alpha_axis_acceleration_min=math.radians(-8550.0),
    alpha_axis_acceleration_max=math.radians(8550.0),
)


def filter_real_roots(roots, tolerance: float = 1e-9) -> list[float]:
    real_roots = []
    for root in roots:
        if abs(root.imag) < tolerance:
            real_roots.append(float(root.real))
    return real_roots


class AbstractPolynomialPiece(ABC):
    length: float

    def __init__(self, length: float):
        self.length = length

    @abstractmethod
    def first_extrema_x(self) -> tuple[float, float]:
        pass

    @abstractmethod
    def first_extrema_y(self) -> tuple[float, float]:
        pass

    @abstractmethod
    def first_extrema_alpha(self) -> tuple[float, float]:
        pass

    @abstractmethod
    def second_extrema_x(self) -> tuple[float, float]:
        pass

    @abstractmethod
    def second_extrema_y(self) -> tuple[float, float]:
        pass

    @abstractmethod
    def second_extrema_alpha(self) -> tuple[float, float]:
        pass

    @abstractmethod
    def calculate_velocity_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        pass

    @abstractmethod
    def calculate_acceleration_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        pass

    def _evaluate_interval(
        self, lower_limit, upper_limit, value
    ) -> portion.Interval:
        if value > 0:
            interval = portion.closed(lower_limit / value, upper_limit / value)
        elif value < 0:
            interval = portion.closed(upper_limit / value, lower_limit / value)
        else:
            if lower_limit <= 0 <= upper_limit:
                interval = portion.open(-portion.inf, portion.inf)
            else:
                interval = portion.empty()
        return interval


class Variant2PolynomialPiece(AbstractPolynomialPiece):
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

    def __init__(self, poly_x: Polynomial, poly_y: Polynomial, length: float):
        super().__init__(length)
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.poly_dx = self.poly_x.deriv()
        self.poly_ddx = self.poly_dx.deriv()
        self.poly_dy = self.poly_y.deriv()
        self.poly_ddy = self.poly_dy.deriv()
        self.poly_n = (
            self.poly_dx * self.poly_ddy - self.poly_dy * self.poly_ddx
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

    def first_extrema_alpha(self) -> tuple[float, float]:
        values = [
            self.poly_n(0.0) / self.poly_q(0.0),
            self.poly_n(self.length) / self.poly_q(self.length),
        ]
        roots = filter_real_roots(self.poly_r.roots())
        for root in roots:
            u_candidate = float(root.real)
            if 0.0 < u_candidate < self.length:
                values.append(
                    self.poly_n(u_candidate) / self.poly_q(u_candidate)
                )
        return min(values), max(values)

    def second_extrema_x(self) -> tuple[float, float]:
        poly_dd = self.poly_ddx
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)

    def second_extrema_y(self) -> tuple[float, float]:
        poly_dd = self.poly_ddy
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)

    def second_extrema_alpha(self) -> tuple[float, float]:
        values = [
            self.poly_r(0.0) / self.poly_q(0.0) ** 2,
            self.poly_r(self.length) / self.poly_q(self.length) ** 2,
        ]
        roots = filter_real_roots(self.poly_h.roots())
        for root in roots:
            u_candidate = float(root.real)
            if 0.0 < u_candidate < self.length:
                values.append(
                    self.poly_r(u_candidate) / self.poly_q(u_candidate) ** 2
                )
        return min(values), max(values)

    def calculate_velocity_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        return portion.closedopen(0, portion.inf) & interval_min & interval_max

    def calculate_acceleration_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        resulting_interval = (
            portion.closedopen(0, portion.inf) & interval_min & interval_max
        )
        if resulting_interval.empty:
            return portion.empty()
        else:
            upper = (
                portion.inf
                if resulting_interval.upper == portion.inf
                else math.sqrt(resulting_interval.upper)
            )
            return portion.closed(math.sqrt(resulting_interval.lower), upper)


class Variant1PolynomialPiece(AbstractPolynomialPiece):
    poly_x: Polynomial
    poly_dx: Polynomial
    poly_ddx: Polynomial
    poly_y: Polynomial
    poly_dy: Polynomial
    poly_ddy: Polynomial
    poly_alpha: Polynomial
    poly_dalpha: Polynomial
    poly_ddalpha: Polynomial

    def __init__(
        self,
        poly_x: Polynomial,
        poly_y: Polynomial,
        poly_alpha: Polynomial,
        length: float,
    ):
        super().__init__(length)
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.poly_dx = self.poly_x.deriv()
        self.poly_ddx = self.poly_dx.deriv()
        self.poly_dy = self.poly_y.deriv()
        self.poly_ddy = self.poly_dy.deriv()
        self.poly_alpha = poly_alpha
        self.poly_dalpha = self.poly_alpha.deriv()
        self.poly_ddalpha = self.poly_dalpha.deriv()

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

    def first_extrema_alpha(self) -> tuple[float, float]:
        poly = self.poly_alpha
        poly_d = self.poly_dalpha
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

    def second_extrema_alpha(self) -> tuple[float, float]:
        poly_dd = self.poly_ddalpha
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)

    def calculate_velocity_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        return portion.closedopen(0, portion.inf) & interval_min & interval_max

    def calculate_acceleration_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        resulting_interval = (
            portion.closedopen(0, portion.inf) & interval_min & interval_max
        )
        if resulting_interval.empty:
            return portion.empty()
        else:
            upper = (
                portion.inf
                if resulting_interval.upper == portion.inf
                else math.sqrt(resulting_interval.upper)
            )
            return portion.closed(math.sqrt(resulting_interval.lower), upper)


class Variant3PolynomialPiece(AbstractPolynomialPiece):
    poly_x: Polynomial
    poly_dx: Polynomial
    poly_ddx: Polynomial
    poly_dddx: Polynomial
    poly_y: Polynomial
    poly_dy: Polynomial
    poly_ddy: Polynomial
    poly_dddy: Polynomial

    def __init__(self, poly_x: Polynomial, poly_y: Polynomial, length: float):
        super().__init__(length)
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.poly_dx = self.poly_x.deriv()
        self.poly_ddx = self.poly_dx.deriv()
        self.poly_dddx = self.poly_ddx.deriv()
        self.poly_dy = self.poly_y.deriv()
        self.poly_ddy = self.poly_dy.deriv()
        self.poly_dddy = self.poly_ddy.deriv()

    def first_extrema_x(self) -> tuple[float, float]:
        dx = self.poly_dx
        dy = self.poly_dy
        ddx = self.poly_ddx
        ddy = self.poly_ddy
        numerator = ddx * dy**2 - dx * dy * ddy
        candidates = [0.0, self.length]
        roots = filter_real_roots(numerator.roots())
        for i in range(len(roots)):
            if 0.0 < roots[i] < self.length:
                candidates.append(roots[i])
        values = []
        for u in candidates:
            q = dx(u) ** 2 + dy(u) ** 2
            values.append(dx(u) / math.sqrt(q))
        return min(values), max(values)

    def first_extrema_y(self) -> tuple[float, float]:
        dx = self.poly_dx
        dy = self.poly_dy
        ddx = self.poly_ddx
        ddy = self.poly_ddy
        numerator = dx * (dx * ddy - dy * ddx)
        candidates = [0.0, self.length]
        roots = filter_real_roots(numerator.roots())
        for i in range(len(roots)):
            if 0.0 < roots[i] < self.length:
                candidates.append(roots[i])
        values = []
        for u in candidates:
            q = dx(u) ** 2 + dy(u) ** 2
            values.append(dy(u) / math.sqrt(q))
        return min(values), max(values)

    def first_extrema_alpha(self) -> tuple[float, float]:
        dx = self.poly_dx
        ddx = self.poly_ddx
        dy = self.poly_dy
        ddy = self.poly_ddy
        n = dx * ddy - dy * ddx
        q = dx * dx + dy * dy
        extrema_poly = 2 * n.deriv() * q - 3 * n * q.deriv()
        candidates = [0.0, self.length]
        roots = filter_real_roots(extrema_poly.roots())
        for i in range(len(roots)):
            if 0.0 < roots[i] < self.length:
                candidates.append(roots[i])
        values = []
        for u in candidates:
            values.append(n(u) / q(u) ** 1.5)
        return min(values), max(values)

    def second_extrema_x(self) -> tuple[float, float]:
        dx = self.poly_dx
        dy = self.poly_dy
        ddx = self.poly_ddx
        ddy = self.poly_ddy
        numerator = -dy * (dx * ddy - dy * ddx)
        q = dx * dx + dy * dy
        extrema_poly = numerator.deriv() * q - 2 * numerator * q.deriv()
        candidates = [0.0, self.length]
        roots = filter_real_roots(extrema_poly.roots())
        for i in range(len(roots)):
            if 0.0 < roots[i] < self.length:
                candidates.append(roots[i])
        values = []
        for u in candidates:
            values.append(numerator(u) / q(u) ** 2)
        return min(values), max(values)

    def second_extrema_y(self) -> tuple[float, float]:
        dx = self.poly_dx
        dy = self.poly_dy
        ddx = self.poly_ddx
        ddy = self.poly_ddy
        numerator = dx * (dx * ddy - dy * ddx)
        q = dx * dx + dy * dy
        extrema_poly = numerator.deriv() * q - 2 * numerator * q.deriv()
        candidates = [0.0, self.length]
        roots = filter_real_roots(extrema_poly.roots())
        for i in range(len(roots)):
            if 0.0 < roots[i] < self.length:
                candidates.append(roots[i])
        values = []
        for u in candidates:
            values.append(numerator(u) / q(u) ** 2)
        return min(values), max(values)

    def second_extrema_alpha(self) -> tuple[float, float]:
        dx = self.poly_dx
        ddx = self.poly_ddx
        dy = self.poly_dy
        ddy = self.poly_ddy
        n = dx * ddy - dy * ddx
        q = dx * dx + dy * dy
        numerator = n.deriv() * q - 1.5 * n * q.deriv()
        extrema_poly = numerator.deriv() * q - 3 * numerator * q.deriv()
        candidates = [0.0, self.length]
        roots = filter_real_roots(extrema_poly.roots())
        for i in range(len(roots)):
            if 0.0 < roots[i] < self.length:
                candidates.append(roots[i])
        values = []
        for u in candidates:
            values.append(numerator(u) / q(u) ** 3)
        return min(values), max(values)

    def calculate_velocity_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        return portion.closedopen(0, portion.inf) & interval_min & interval_max

    def calculate_acceleration_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        resulting_interval = (
            portion.closedopen(0, portion.inf) & interval_min & interval_max
        )
        if resulting_interval.empty:
            return portion.empty()
        else:
            upper = (
                portion.inf
                if resulting_interval.upper == portion.inf
                else math.sqrt(resulting_interval.upper)
            )
            return portion.closed(math.sqrt(resulting_interval.lower), upper)


class RecheckerPolynomialPiece(AbstractPolynomialPiece):
    poly_x: Polynomial
    poly_dx: Polynomial
    poly_ddx: Polynomial
    poly_y: Polynomial
    poly_dy: Polynomial
    poly_ddy: Polynomial
    poly_alpha: Polynomial
    poly_dalpha: Polynomial
    poly_ddalpha: Polynomial

    def __init__(
        self,
        poly_x: Polynomial,
        poly_y: Polynomial,
        poly_alpha: Polynomial,
        duration: float,
    ):
        super().__init__(duration)
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.poly_dx = self.poly_x.deriv()
        self.poly_ddx = self.poly_dx.deriv()
        self.poly_dy = self.poly_y.deriv()
        self.poly_ddy = self.poly_dy.deriv()
        self.poly_alpha = poly_alpha
        self.poly_dalpha = self.poly_alpha.deriv()
        self.poly_ddalpha = self.poly_dalpha.deriv()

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

    def first_extrema_alpha(self) -> tuple[float, float]:
        poly = self.poly_alpha
        poly_d = self.poly_dalpha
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

    def second_extrema_alpha(self) -> tuple[float, float]:
        poly_dd = self.poly_ddalpha
        values = [poly_dd(0.0), poly_dd(self.length)]
        return min(values), max(values)

    def calculate_velocity_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        return portion.closedopen(0, portion.inf) & interval_min & interval_max

    def calculate_acceleration_interval(
        self, lower_limit, upper_limit, derivative_min, derivative_max
    ) -> portion.Interval:
        interval_min = self._evaluate_interval(
            lower_limit, upper_limit, derivative_min
        )
        interval_max = self._evaluate_interval(
            lower_limit, upper_limit, derivative_max
        )
        resulting_interval = (
            portion.closedopen(0, portion.inf) & interval_min & interval_max
        )
        if resulting_interval.empty:
            return portion.empty()
        else:
            upper = (
                portion.inf
                if resulting_interval.upper == portion.inf
                else math.sqrt(resulting_interval.upper)
            )
            return portion.closed(math.sqrt(resulting_interval.lower), upper)

    def rescale_time(self, factor: float) -> "TimedPolynomialPiece":
        if factor <= 0.0:
            raise ValueError("Time factor must be positive.")
        powers = factor ** np.arange(4)
        return TimedPolynomialPiece(
            poly_x=Polynomial(self.poly_x.coef * powers),
            poly_y=Polynomial(self.poly_y.coef * powers),
            poly_alpha=Polynomial(self.poly_alpha.coef * powers),
            duration=self.length / factor,
        )


def calculate_path_limit_scale(
    rechecked_polynomial_pieces: list[RecheckerPolynomialPiece],
    path_velocity_max: float,
) -> float:
    max_speed_squared = 0.0
    for piece in rechecked_polynomial_pieces:
        speed_squared = piece.poly_dx**2 + piece.poly_dy**2
        candidates = [0.0, piece.length]
        roots = filter_real_roots(speed_squared.deriv().roots())
        for root in roots:
            if 0.0 < root < piece.length:
                candidates.append(root)

        for t in candidates:
            value = speed_squared(t)
            if value > max_speed_squared:
                max_speed_squared = value

    max_speed = math.sqrt(max_speed_squared)
    if max_speed == 0.0:
        return 1.0
    return path_velocity_max / max_speed


class TimedPolynomialPiece:
    poly_x: Polynomial
    poly_y: Polynomial
    poly_alpha: Polynomial
    duration: float

    def __init__(self, poly_x, poly_y, duration, poly_alpha=None):
        self.poly_x = poly_x
        self.poly_y = poly_y
        self.poly_alpha = poly_alpha
        self.duration = duration

    def get_coef(self) -> np.ndarray:
        return np.concatenate(
            [
                self.poly_x.coef,
                self.poly_y.coef,
                self.poly_alpha.coef,
            ]
        )

    def make_rechecker_polynomial_piece(self):
        return RecheckerPolynomialPiece(
            self.poly_x, self.poly_y, self.poly_alpha, self.duration
        )


def calculate_path(
    input_polynomial_pieces: np.ndarray,
    total_length: float,
    options: CalculationOptions,
    limits: PathLimits = DEFAULT_PATH_LIMITS,
):
    variant = options.variant
    polynomial_pieces = make_polynomials(
        input_polynomial_pieces, total_length, variant
    )
    if not polynomial_pieces:
        raise ValueError(
            "No polynomial pieces available for the selected variant."
        )
    optimal_velocity = calculate_intervals(polynomial_pieces, limits)
    if variant is Variant.VARIANT1:
        timed_pieces = make_variant1_pieces(
            polynomial_pieces, optimal_velocity
        )
    elif variant is Variant.VARIANT2:
        timed_pieces = make_variant2_pieces(
            polynomial_pieces, optimal_velocity
        )
    elif variant is Variant.VARIANT3:
        timed_pieces = make_variant3_pieces(
            polynomial_pieces, optimal_velocity
        )

    if options.check:
        recheck_pieces = []
        for piece in timed_pieces:
            recheck_pieces.append(piece.make_rechecker_polynomial_piece())
        max_factor = calculate_path_limit_scale(
            recheck_pieces, limits.path_velocity_max
        )
        recheck_limits = replace(limits, path_velocity_max=max_factor)
        factor = calculate_intervals(recheck_pieces, recheck_limits)
        timed_pieces = []
        for piece in recheck_pieces:
            timed_pieces.append(piece.rescale_time(factor))
        optimal_velocity *= factor

    rows = []
    start_time = 0.0
    for piece in timed_pieces:
        rows.append(np.concatenate(([start_time], piece.get_coef())))
        start_time += piece.duration
    return rows, start_time, optimal_velocity


def make_polynomials(
    input_polynomial_pieces: np.ndarray, total_length: float, variant: Variant
) -> list[AbstractPolynomialPiece]:
    polynomials_x = []
    polynomials_y = []
    segments, lengths = remove_offset(input_polynomial_pieces, total_length)
    for input_piece in segments:
        polynomials_x.append(Polynomial(input_piece[1:5]))
        polynomials_y.append(Polynomial(input_piece[5:9]))
    polynomial_pieces: list[AbstractPolynomialPiece] = []
    if variant is Variant.VARIANT2:
        for i in range(len(polynomials_x)):
            polynomial_piece = Variant2PolynomialPiece(
                poly_x=polynomials_x[i],
                poly_y=polynomials_y[i],
                length=lengths[i],
            )
            polynomial_pieces.append(polynomial_piece)
    elif variant is Variant.VARIANT1:
        alpha_splines = make_alpha_splines(
            polynomials_x, polynomials_y, lengths
        )
        for i in range(len(polynomials_x)):
            polynomial_piece = Variant1PolynomialPiece(
                poly_x=polynomials_x[i],
                poly_y=polynomials_y[i],
                poly_alpha=alpha_splines[i],
                length=lengths[i],
            )
            polynomial_pieces.append(polynomial_piece)
    elif variant is Variant.VARIANT3:
        for i in range(len(polynomials_x)):
            polynomial_piece = Variant3PolynomialPiece(
                poly_x=polynomials_x[i],
                poly_y=polynomials_y[i],
                length=lengths[i],
            )
            polynomial_pieces.append(polynomial_piece)
    else:
        raise ValueError(f"Unknown variant: {variant}")
    return polynomial_pieces


OFFSET_LENGTH = 0.15


def remove_offset(input_polynomial_pieces: np.ndarray, total_length: float):
    boundaries = np.append(input_polynomial_pieces[:, 0], total_length)
    starts = np.flatnonzero(
        np.isclose(boundaries, OFFSET_LENGTH, rtol=0, atol=1e-9)
    )
    ends = np.flatnonzero(
        np.isclose(boundaries, total_length - OFFSET_LENGTH, rtol=0, atol=1e-9)
    )
    if starts.size != 1 or ends.size != 1 or starts[0] >= ends[0]:
        raise ValueError(
            "Expected two distinct weld boundaries at the specified offsets."
        )
    start, end = starts[0], ends[0]
    return input_polynomial_pieces[start:end], np.diff(
        boundaries[start : end + 1]
    )


def make_variant2_pieces(
    polynomial_pieces: list[Variant2PolynomialPiece],
    optimal_velocity: float,
) -> list[TimedPolynomialPiece]:
    timed_polynomial_pieces = []
    timed_polynomial_x = []
    timed_polynomial_y = []
    times = []
    for polynomial_piece in polynomial_pieces:
        a_x = polynomial_piece.poly_x.coef[0]
        b_x = polynomial_piece.poly_x.coef[1] * optimal_velocity
        c_x = polynomial_piece.poly_x.coef[2] * optimal_velocity**2
        d_x = polynomial_piece.poly_x.coef[3] * optimal_velocity**3
        a_y = polynomial_piece.poly_y.coef[0]
        b_y = polynomial_piece.poly_y.coef[1] * optimal_velocity
        c_y = polynomial_piece.poly_y.coef[2] * optimal_velocity**2
        d_y = polynomial_piece.poly_y.coef[3] * optimal_velocity**3
        poly_x = Polynomial([a_x, b_x, c_x, d_x])
        poly_y = Polynomial([a_y, b_y, c_y, d_y])
        time = polynomial_piece.length / optimal_velocity
        times.append(time)
        timed_polynomial_x.append(poly_x)
        timed_polynomial_y.append(poly_y)
        timed_polynomial_pieces.append(
            TimedPolynomialPiece(poly_x, poly_y, time)
        )
    alpha_splines = make_alpha_splines(
        timed_polynomial_x, timed_polynomial_y, times
    )
    for piece, spline in zip(timed_polynomial_pieces, alpha_splines):
        piece.poly_alpha = spline
    return timed_polynomial_pieces


def make_variant1_pieces(
    polynomial_pieces: list[Variant1PolynomialPiece],
    optimal_velocity: float,
) -> list[TimedPolynomialPiece]:
    timed_polynomial_pieces = []
    for polynomial_piece in polynomial_pieces:
        a_x = polynomial_piece.poly_x.coef[0]
        b_x = polynomial_piece.poly_x.coef[1] * optimal_velocity
        c_x = polynomial_piece.poly_x.coef[2] * optimal_velocity**2
        d_x = polynomial_piece.poly_x.coef[3] * optimal_velocity**3
        a_y = polynomial_piece.poly_y.coef[0]
        b_y = polynomial_piece.poly_y.coef[1] * optimal_velocity
        c_y = polynomial_piece.poly_y.coef[2] * optimal_velocity**2
        d_y = polynomial_piece.poly_y.coef[3] * optimal_velocity**3
        a_alpha = polynomial_piece.poly_alpha.coef[0]
        b_alpha = polynomial_piece.poly_alpha.coef[1] * optimal_velocity
        c_alpha = polynomial_piece.poly_alpha.coef[2] * optimal_velocity**2
        d_alpha = polynomial_piece.poly_alpha.coef[3] * optimal_velocity**3
        poly_x = Polynomial([a_x, b_x, c_x, d_x])
        poly_y = Polynomial([a_y, b_y, c_y, d_y])
        poly_alpha = Polynomial([a_alpha, b_alpha, c_alpha, d_alpha])
        time = polynomial_piece.length / optimal_velocity
        timed_polynomial_pieces.append(
            TimedPolynomialPiece(poly_x, poly_y, time, poly_alpha)
        )
    return timed_polynomial_pieces


def make_variant3_pieces(
    polynomial_pieces: list[Variant3PolynomialPiece],
    optimal_velocity: float,
) -> list[TimedPolynomialPiece]:
    times = [0.0]
    positions_x = []
    positions_y = []
    for piece in polynomial_pieces:
        dx = piece.poly_dx
        dy = piece.poly_dy

        def g(u):
            return math.hypot(dx(u), dy(u))

        arc_length, _ = quad(g, 0.0, piece.length)
        duration = arc_length / optimal_velocity
        times.append(times[-1] + duration)
        positions_x.append(piece.poly_x(0.0))
        positions_y.append(piece.poly_y(0.0))
    last_piece = polynomial_pieces[-1]
    positions_x.append(last_piece.poly_x(last_piece.length))
    positions_y.append(last_piece.poly_y(last_piece.length))
    times = np.asarray(times)
    positions_x = np.asarray(positions_x)
    positions_y = np.asarray(positions_y)
    first_piece = polynomial_pieces[0]
    dx_start = first_piece.poly_dx(0.0)
    dy_start = first_piece.poly_dy(0.0)
    g_start = math.hypot(dx_start, dy_start)
    dx_end = last_piece.poly_dx(last_piece.length)
    dy_end = last_piece.poly_dy(last_piece.length)
    g_end = math.hypot(dx_end, dy_end)
    vx_start = optimal_velocity * dx_start / g_start
    vy_start = optimal_velocity * dy_start / g_start
    vx_end = optimal_velocity * dx_end / g_end
    vy_end = optimal_velocity * dy_end / g_end
    timed_polynomial_x = make_splines(times, positions_x, vx_start, vx_end)
    timed_polynomial_y = make_splines(times, positions_y, vy_start, vy_end)
    durations = np.diff(times)
    timed_polynomial_alpha = make_alpha_splines(
        timed_polynomial_x, timed_polynomial_y, durations
    )
    timed_pieces = []
    for poly_x, poly_y, duration, poly_alpha in zip(
        timed_polynomial_x,
        timed_polynomial_y,
        durations,
        timed_polynomial_alpha,
    ):
        timed_pieces.append(
            TimedPolynomialPiece(poly_x, poly_y, duration, poly_alpha)
        )
    return timed_pieces


def calculate_intervals(
    polynomial_pieces: list[AbstractPolynomialPiece], limits: PathLimits
) -> float:
    final_interval = portion.closed(0, limits.path_velocity_max)
    for polynomial_piece in polynomial_pieces:
        velocity_x_min, velocity_x_max = polynomial_piece.first_extrema_x()
        acceleration_x_min, acceleration_x_max = (
            polynomial_piece.second_extrema_x()
        )
        velocity_y_min, velocity_y_max = polynomial_piece.first_extrema_y()
        acceleration_y_min, acceleration_y_max = (
            polynomial_piece.second_extrema_y()
        )
        velocity_alpha_min, velocity_alpha_max = (
            polynomial_piece.first_extrema_alpha()
        )
        acceleration_alpha_min, acceleration_alpha_max = (
            polynomial_piece.second_extrema_alpha()
        )
        velocity_x_interval = polynomial_piece.calculate_velocity_interval(
            limits.x_axis_velocity_min,
            limits.x_axis_velocity_max,
            velocity_x_min,
            velocity_x_max,
        )
        acceleration_x_interval = (
            polynomial_piece.calculate_acceleration_interval(
                limits.x_axis_acceleration_min,
                limits.x_axis_acceleration_max,
                acceleration_x_min,
                acceleration_x_max,
            )
        )
        velocity_y_interval = polynomial_piece.calculate_velocity_interval(
            limits.y_axis_velocity_min,
            limits.y_axis_velocity_max,
            velocity_y_min,
            velocity_y_max,
        )
        acceleration_y_interval = (
            polynomial_piece.calculate_acceleration_interval(
                limits.y_axis_acceleration_min,
                limits.y_axis_acceleration_max,
                acceleration_y_min,
                acceleration_y_max,
            )
        )
        velocity_alpha_interval = polynomial_piece.calculate_velocity_interval(
            limits.alpha_velocity_min,
            limits.alpha_velocity_max,
            velocity_alpha_min,
            velocity_alpha_max,
        )
        acceleration_alpha_interval = (
            polynomial_piece.calculate_acceleration_interval(
                limits.alpha_axis_acceleration_min,
                limits.alpha_axis_acceleration_max,
                acceleration_alpha_min,
                acceleration_alpha_max,
            )
        )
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
        raise ValueError("No positive value satisfies the movement limits.")
    return final_interval.upper


def make_alpha_splines(
    poly_x: list[Polynomial],
    poly_y: list[Polynomial],
    interpolation_point: list[float],
) -> list[Polynomial]:
    piece_times = []
    angles = []
    for i in range(len(poly_x)):
        piece_times.append(interpolation_point[i])
        dx = poly_x[i].deriv()
        dy = poly_y[i].deriv()
        angles.append(math.atan2(dy(0.0), dx(0.0)))
    interpolation_points = np.concatenate([[0.0], np.cumsum(piece_times)])
    last_dx = poly_x[-1].deriv()
    last_dy = poly_y[-1].deriv()
    last_u = interpolation_point[-1]
    angles.append(math.atan2(last_dy(last_u), last_dx(last_u)))
    angles = np.unwrap(angles)
    spline = CubicSpline(
        interpolation_points, angles, bc_type="natural", extrapolate=False
    )
    spline_polynomials = []
    for i in range(len(poly_x)):
        scipy_coefficients = spline.c[:, i]
        numpy_coefficients = scipy_coefficients[::-1]
        spline_polynomials.append(Polynomial(numpy_coefficients))
    return spline_polynomials


def make_splines(
    times: np.ndarray,
    values: np.ndarray,
    derivative_start: float,
    derivative_end: float,
) -> list[Polynomial]:
    spline = CubicSpline(
        times,
        values,
        bc_type=((1, derivative_start), (1, derivative_end)),
        extrapolate=False,
    )
    spline_polynomials = []
    for i in range(len(times) - 1):
        coefficients = spline.c[:, i][::-1]
        spline_polynomials.append(Polynomial(coefficients))
    return spline_polynomials
