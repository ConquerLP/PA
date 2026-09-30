import math
from numbers import Real
import openpyxl


OUTPUT_FILENAME = "optimized_path.xlsx"
OFFSET_LENGTH = 0.15  # Offset at each end of the input path, in metres.


# ============================================================
# Constants / Limits
# ============================================================

# Set actual limits
# V in m / s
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


# ============================================================
# Data structures
# ============================================================

class Polynomial:
    """Coefficients in ascending order: c[0] + c[1]*u + ... .

    Operations return new polynomials and preserve supplied trailing zeros.
    """

    def __init__(self, coefficients):
        self.coefficients = tuple(coefficients) or (0.0,)

    def coefficient(self, power):
        if power < 0:
            raise ValueError("Coefficient power must be nonnegative.")
        return self.coefficients[power] if power < len(self.coefficients) else 0.0

    def value(self, u):
        value = 0.0
        for coefficient in reversed(self.coefficients):
            value = value * u + coefficient
        return value

    def derivative(self, order=1):
        if not isinstance(order, int) or order < 0:
            raise ValueError("Derivative order must be a nonnegative integer.")
        coefficients = self.coefficients
        for _ in range(order):
            coefficients = tuple(i * coefficients[i]
                                 for i in range(1, len(coefficients))) or (0.0,)
        return Polynomial(coefficients)

    def __add__(self, other):
        if not isinstance(other, Polynomial):
            return NotImplemented
        return Polynomial(self.coefficient(i) + other.coefficient(i)
                          for i in range(max(len(self.coefficients), len(other.coefficients))))

    def __sub__(self, other):
        if not isinstance(other, Polynomial):
            return NotImplemented
        return Polynomial(self.coefficient(i) - other.coefficient(i)
                          for i in range(max(len(self.coefficients), len(other.coefficients))))

    def __mul__(self, other):
        if isinstance(other, Real):
            return Polynomial(c * other for c in self.coefficients)
        if not isinstance(other, Polynomial):
            return NotImplemented
        result = [0.0] * (len(self.coefficients) + len(other.coefficients) - 1)
        for i, x in enumerate(self.coefficients):
            for j, y in enumerate(other.coefficients):
                result[i + j] += x * y
        return Polynomial(result)

    __rmul__ = __mul__

    def __truediv__(self, scalar):
        if not isinstance(scalar, Real):
            return NotImplemented
        return Polynomial(c / scalar for c in self.coefficients)

    def scale_argument(self, factor):
        """Return p(factor*u), distinct from multiplying p(u) by factor."""
        return Polynomial(c * factor**i for i, c in enumerate(self.coefficients))

    def min_max(self, lower, upper):
        candidates = [lower, upper] + self.derivative().roots(lower, upper)
        values = [self.value(u) for u in candidates]
        return min(values), max(values)

    def roots(self, lower=0.0, upper=1.0):
        """Real roots on a finite closed interval, using derivative isolation and bisection.
        Float approximation, not a symbolic root solver. Near-zero stationary
        points are retained too, so even-multiplicity roots are not discarded.
        No path sampling or external numerical library is used.
        """
        if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
            raise ValueError("Root bounds must be finite and ordered.")
        c = list(self.coefficients)
        while len(c) > 1 and c[-1] == 0.0:
            c.pop()
        scale = max(abs(value) for value in c)
        if scale == 0.0 or len(c) == 1:
            return []
        c = [value / scale for value in c]
        if len(c) == 2:
            root = -c[0] / c[1]
            return [min(upper, max(lower, root))] if lower - 1e-14 <= root <= upper + 1e-14 else []
        polynomial = Polynomial(c)
        points = [lower] + polynomial.derivative().roots(lower, upper) + [upper]
        tolerance = 64.0 * math.ulp(1.0) * sum(abs(value) for value in c)
        roots = [z for z in points if abs(polynomial.value(z)) <= tolerance]
        for left, right in zip(points, points[1:]):
            fl, fr = polynomial.value(left), polynomial.value(right)
            # Endpoints accepted above already represent a root. Round-off at
            # a touching root must not create extra sign-change roots nearby.
            if abs(fl) <= tolerance or abs(fr) <= tolerance:
                continue
            if not ((fl < 0 < fr) or (fr < 0 < fl)):
                continue
            for iteration in range(60):
                middle = (left + right) / 2.0
                if middle == left or middle == right:
                    break
                fm = polynomial.value(middle)
                if fm == 0.0:
                    left = right = middle
                    break
                if (fl < 0 < fm) or (fm < 0 < fl):
                    right = middle
                else:
                    left, fl = middle, fm
            roots.append((left + right) / 2.0)
        unique = []
        for root in sorted(roots):
            if not unique or root - unique[-1] > 1e-14:
                unique.append(root)
        return unique


class Segment:
    def __init__(self, sb, x, y):
        self.sb = sb
        self.x = x
        self.y = y
        self.velocity_interval = None


class TimedSegment:
    def __init__(self, tb, x, y, alpha, velocity_interval):
        self.tb = tb
        self.x = x
        self.y = y
        self.alpha = alpha
        self.alpha_start_rad = alpha.value(0.0)
        self.alpha_start_deg = math.degrees(self.alpha_start_rad)
        self.velocity_interval = velocity_interval


class TimedPath:
    def __init__(self, velocity, total_time, segments, velocity_interval):
        self.velocity = velocity
        self.total_time = total_time
        self.segments = segments
        self.velocity_interval = velocity_interval


# ============================================================
# File I/O
# ============================================================

def load_path(filename):
    workbook = openpyxl.load_workbook(filename, data_only=True)
    sheet = workbook.active
    segments = []
    row = 2
    total_length = 0.0
    while True:
        sb = sheet.cell(row, 1).value
        if sb is None:
            break
        a_x = sheet.cell(row, 2).value
        if a_x is None:
            total_length = sb
            break
        x = Polynomial([
            sheet.cell(row, 2).value,
            sheet.cell(row, 3).value,
            sheet.cell(row, 4).value,
            sheet.cell(row, 5).value
        ])
        y = Polynomial([
            sheet.cell(row, 6).value,
            sheet.cell(row, 7).value,
            sheet.cell(row, 8).value,
            sheet.cell(row, 9).value
        ])
        segments.append(Segment(sb, x, y))
        row += 1
    workbook.close()
    return segments, total_length


def extract_weld_path(segments, total_length, offset=OFFSET_LENGTH):
    # Both seam boundaries are existing segment boundaries in the input.
    # Match with tolerance because the Excel values are floating-point numbers.
    boundaries = [segment.sb for segment in segments] + [total_length]
    start = next((i for i, sb in enumerate(boundaries)
                  if math.isclose(sb, offset, rel_tol=0.0, abs_tol=1e-9)), None)
    end = next((i for i, sb in enumerate(boundaries)
                if math.isclose(sb, total_length - offset,
                                rel_tol=0.0, abs_tol=1e-9)), None)
    if start is None or end is None or start >= end:
        raise ValueError("The weld boundaries do not match the input segment boundaries.")
    # Only the cumulative starts shift; x/y use local coordinates already.
    origin = boundaries[start]
    weld_segments = [Segment(segment.sb - origin, segment.x, segment.y)
                     for segment in segments[start:end]]
    return weld_segments, boundaries[end] - origin


# ============================================================
# Geometry helpers
# ============================================================


def tangent_coefficients(segment, length):
    x = segment.x.derivative().scale_argument(length)
    y = segment.y.derivative().scale_argument(length)
    scale = max(abs(v) for v in x.coefficients + y.coefficients)
    if scale == 0.0:
        raise ValueError("The tangent is zero; its angle is undefined.")
    return x / scale, y / scale


def angle_derivatives(x, y, z):
    dx, dy = x.derivative(), y.derivative()
    xx, yy = x.value(z), y.value(z)
    xd, yd = dx.value(z), dy.value(z)
    q = xx*xx + yy*yy
    if q <= 1e-24:
        raise ValueError("The tangent is zero or numerically singular; its angle is undefined.")
    n = xx*yd - yy*xd
    nd = xx*dy.derivative().value(z) - yy*dx.derivative().value(z)
    qd = 2*(xx*xd + yy*yd)
    return n/q, (nd*q - n*qd)/(q*q)


def get_alpha_min_max(segment, length):
    x, y = tangent_coefficients(segment, length)
    n = x * y.derivative() - y * x.derivative()
    q = x * x + y * y
    qd = q.derivative()
    r = n.derivative() * q - n * qd
    h = r.derivative() * q - 2 * r * qd
    # Check the denominator at its extrema, not on a sampled grid.
    for z in [0.0, 1.0] + qd.roots():
        angle_derivatives(x, y, z)
    first = [angle_derivatives(x, y, z)[0] / length
             for z in [0.0, 1.0] + r.roots()]
    second = [angle_derivatives(x, y, z)[1] / length**2
              for z in [0.0, 1.0] + h.roots()]
    return (min(first), max(first)), (min(second), max(second))


def calculate_alpha_prime(segment, u):
    x, y = tangent_coefficients(segment, 1.0)
    return angle_derivatives(x, y, u)[0]


def calculate_alpha_second(segment, u):
    x, y = tangent_coefficients(segment, 1.0)
    return angle_derivatives(x, y, u)[1]


class TangentAngle:
    """Exact atan2 representation with continuous branches, not a cubic."""
    def __init__(self, x, y, duration, previous=None):
        self.x, self.y, self.duration = x, y, duration
        self.dx, self.dy = x.derivative(), y.derivative()
        tx = self.dx.scale_argument(duration)
        ty = self.dy.scale_argument(duration)
        boundaries = [0.0] + [z for z in ty.roots() if 0 < z < 1] + [1.0]
        self.branches = []
        raw = math.atan2(self.dy.value(0.0), self.dx.value(0.0))
        anchor = raw if previous is None else self.near(raw, previous)
        for left, right in zip(boundaries, boundaries[1:]):
            middle = (left + right)/2
            raw = math.atan2(ty.value(middle), tx.value(middle))
            anchor = self.near(raw, anchor)
            self.branches.append((right, anchor))
            raw_end = math.atan2(ty.value(right), tx.value(right))
            anchor = self.near(raw_end, anchor)

    @staticmethod
    def near(angle, reference):
        return angle + 2*math.pi*round((reference-angle)/(2*math.pi))

    def value(self, time):
        z = time/self.duration
        anchor = self.branches[-1][1]
        for end, reference in self.branches:
            if z <= end:
                anchor = reference
                break
        raw = math.atan2(self.dy.value(time),
                         self.dx.value(time))
        return self.near(raw, anchor)


# ============================================================
# Constraint helpers
# ============================================================

def intersect_intervals(first, second):
    if first is None or second is None:
        return None
    lower = max(first[0], second[0])
    upper = min(first[1], second[1])
    # Do not widen empty intervals: even a narrow gap can be infeasible.
    if lower > upper:
        return None
    return lower, upper


def velocity_limit_from_derivative(
    derivative_min, derivative_max, axis_min, axis_max
):
    interval = (0.0, math.inf)
    # For V >= 0, checking both derivative extrema covers the whole range.
    for derivative in (derivative_min, derivative_max):
        if derivative > 0.0:
            candidate = (axis_min / derivative, axis_max / derivative)
        elif derivative < 0.0:
            candidate = (axis_max / derivative, axis_min / derivative)
        else:
            # Exact zero is intentional: tiny nonzero derivatives can limit V.
            if not axis_min <= 0.0 <= axis_max:
                return None
            continue
        interval = intersect_intervals(interval, candidate)
    return interval


def acceleration_limit_from_second_derivative(
    derivative_min, derivative_max, axis_min, axis_max
):
    squared = velocity_limit_from_derivative(
        derivative_min, derivative_max, axis_min, axis_max
    )
    if squared is None:
        return None
    return math.sqrt(squared[0]), math.sqrt(squared[1])


# ============================================================
# Segment calculations / main algorithm
# ============================================================


def calculate_segment_limit(segment, segment_length):
    alpha_first, alpha_second = get_alpha_min_max(segment, segment_length)
    interval = (0.0, math.inf)
    interval = intersect_intervals(interval, velocity_limit_from_derivative(
        *segment.x.derivative().scale_argument(segment_length).min_max(0.0, 1.0), VX_MIN, VX_MAX))
    interval = intersect_intervals(interval, velocity_limit_from_derivative(
        *segment.y.derivative().scale_argument(segment_length).min_max(0.0, 1.0), VY_MIN, VY_MAX))
    interval = intersect_intervals(interval, acceleration_limit_from_second_derivative(
        *segment.x.derivative(2).scale_argument(segment_length).min_max(0.0, 1.0), AX_MIN, AX_MAX))
    interval = intersect_intervals(interval, acceleration_limit_from_second_derivative(
        *segment.y.derivative(2).scale_argument(segment_length).min_max(0.0, 1.0), AY_MIN, AY_MAX))
    interval = intersect_intervals(interval, velocity_limit_from_derivative(
        *alpha_first, ALPHA_V_MIN, ALPHA_V_MAX))
    interval = intersect_intervals(interval, acceleration_limit_from_second_derivative(
        *alpha_second, ALPHA_A_MIN, ALPHA_A_MAX))
    segment.velocity_interval = interval
    return interval


def calculate_optimized_path(segments, total_length):
    global_interval = (0.0, math.inf)
    for i, segment in enumerate(segments):
        end = segments[i + 1].sb if i + 1 < len(segments) else total_length
        interval = calculate_segment_limit(segment, end - segment.sb)
        global_interval = intersect_intervals(global_interval, interval)
    if global_interval is None or global_interval[1] <= 0.0:
        raise ValueError("No positive constant path velocity "
                         "satisfies all constraints.")
    velocity = global_interval[1]
    if not math.isfinite(velocity):
        raise ValueError("The constraints provide no finite upper velocity bound; "
                         "there is no finite maximum.")
    timed_segments = []
    alpha_start = None
    for i, segment in enumerate(segments):
        end = segments[i + 1].sb if i + 1 < len(segments) else total_length
        duration = (end - segment.sb) / velocity
        x = segment.x.scale_argument(velocity)
        y = segment.y.scale_argument(velocity)
        alpha = TangentAngle(x, y, duration, alpha_start)
        timed_segments.append(TimedSegment(segment.sb / velocity, x, y, alpha,
                                          segment.velocity_interval))
        alpha_start = alpha.value(duration)
    return TimedPath(velocity, total_length / velocity,
                     timed_segments, global_interval)


# ============================================================
# Excel output
# ============================================================


def export_optimized_path(result, filename=OUTPUT_FILENAME):
    workbook = openpyxl.Workbook()
    sheet = workbook.active
    sheet.title = "Timed polynomials"
    sheet.append(["tb [s]", "coeff_a_x", "coeff_b_x", "coeff_c_x", "coeff_d_x",
                  "coeff_A_y", "coeff_b_y", "coeff_c_y", "coeff_d_y",
                  "alpha [rad]", "alpha [deg]", "v_max [m/s]"])
    for segment in result.segments:
        row = [segment.tb]
        for poly in (segment.x, segment.y):
            row.extend(poly.coefficient(i) for i in range(4))
        row.extend([segment.alpha_start_rad, segment.alpha_start_deg,
                    segment.velocity_interval[1]])
        sheet.append(row)
    sheet.append([result.total_time] + [None] * 10 + [result.velocity])
    sheet.freeze_panes = "B2"
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 15
    try:
        workbook.save(filename)
    finally:
        workbook.close()
