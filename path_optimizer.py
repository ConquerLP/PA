import math
import openpyxl


FILENAME = "input/Seam_1_coefficients.xlsx"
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

# V in ° / s
ALPHA_V_MIN = -45600.0 / 60.0
ALPHA_V_MAX =  45600.0 / 60.0

# A in ° / s ^ 2
ALPHA_A_MIN = -8550.0
ALPHA_A_MAX =  8550.0


# ============================================================
# Data structures
# ============================================================

class Polynomial3:
    def __init__(self, a, b, c, d):
        self.a = a
        self.b = b
        self.c = c
        self.d = d


class Segment:
    def __init__(self, sb, x, y):
        self.sb = sb
        self.x = x
        self.y = y
        self.velocity_interval = None


class TimedSegment:
    def __init__(self, tb, x, y, alpha):
        self.tb = tb
        self.x = x
        self.y = y
        self.alpha = alpha


class TimedPath:
    def __init__(self, velocity, total_time, segments, velocity_interval):
        self.velocity = velocity
        self.total_time = total_time
        self.segments = segments
        self.velocity_interval = velocity_interval


# ============================================================
# File I/O
# ============================================================

def load_path(filename=FILENAME):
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

        # Last row only contains total path length
        if a_x is None:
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
# Basic math helpers
# ============================================================

def minimum(a, b):
    if a < b:
        return a
    else:
        return b


def maximum(a, b):
    if a > b:
        return a
    else:
        return b


def absolute(a):
    if a < 0.0:
        return -a
    else:
        return a


def is_inside(value, lower, upper):
    if value >= lower and value <= upper:
        return True

    return False


# ============================================================
# Polynomial helpers
# ============================================================

def polynomial_value(poly, u):
    return (
        poly.a
        + poly.b * u
        + poly.c * u * u
        + poly.d * u * u * u
    )


def polynomial_first_derivative(poly, u):
    return (
        poly.b
        + 2.0 * poly.c * u
        + 3.0 * poly.d * u * u
    )


def polynomial_second_derivative(poly, u):
    return (
        2.0 * poly.c
        + 6.0 * poly.d * u
    )


def polynomial_third_derivative(poly):
    return 6.0 * poly.d


# ============================================================
# Geometry helpers
# ============================================================

def calculate_alpha(segment, u):
    dx = polynomial_first_derivative(segment.x, u)
    dy = polynomial_first_derivative(segment.y, u)

    return math.atan2(dy, dx)


# Coefficient lists below are in ascending order: c[0] + c[1]*z + ...
# Root finding always uses z in [0, 1], independent of segment length.
def poly_value(coefficients, z):
    value = 0.0
    for coefficient in reversed(coefficients):
        value = value * z + coefficient
    return value


def poly_derivative(c):
    return [i * c[i] for i in range(1, len(c))] or [0.0]


def poly_product(a, b):
    result = [0.0] * (len(a) + len(b) - 1)
    for i, x in enumerate(a):
        for j, y in enumerate(b):
            result[i + j] += x * y
    return result


def poly_subtract(a, b):
    return [(a[i] if i < len(a) else 0.0) -
            (b[i] if i < len(b) else 0.0)
            for i in range(max(len(a), len(b)))]


def polynomial_roots(c):
    """Real roots on [0, 1], using derivative isolation and bisection.

    Float approximation, not a symbolic root solver. Near-zero stationary
    points are retained too, so even-multiplicity roots are not discarded.
    No path sampling or external numerical library is used.
    """
    c = list(c)
    while len(c) > 1 and c[-1] == 0.0:
        c.pop()
    scale = max(abs(value) for value in c)
    if scale == 0.0 or len(c) == 1:
        return []
    c = [value / scale for value in c]
    if len(c) == 2:
        root = -c[0] / c[1]
        return [min(1.0, max(0.0, root))] if -1e-14 <= root <= 1 + 1e-14 else []
    points = [0.0] + polynomial_roots(poly_derivative(c)) + [1.0]
    tolerance = 64.0 * math.ulp(1.0) * sum(abs(value) for value in c)
    roots = [z for z in points if abs(poly_value(c, z)) <= tolerance]
    for left, right in zip(points, points[1:]):
        fl, fr = poly_value(c, left), poly_value(c, right)
        if not ((fl < 0 < fr) or (fr < 0 < fl)):
            continue
        for iteration in range(60):
            middle = (left + right) / 2.0
            if middle == left or middle == right:
                break
            fm = poly_value(c, middle)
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


def tangent_coefficients(segment, length):
    x = [segment.x.b, 2 * segment.x.c * length, 3 * segment.x.d * length**2]
    y = [segment.y.b, 2 * segment.y.c * length, 3 * segment.y.d * length**2]
    scale = max(abs(v) for v in x + y)
    if scale == 0.0:
        raise ValueError("The tangent is zero; its angle is undefined.")
    return [v / scale for v in x], [v / scale for v in y]


def angle_derivatives(x, y, z):
    dx, dy = poly_derivative(x), poly_derivative(y)
    xx, yy = poly_value(x, z), poly_value(y, z)
    xd, yd = poly_value(dx, z), poly_value(dy, z)
    q = xx*xx + yy*yy
    if q <= 1e-24:
        raise ValueError("The tangent is zero or numerically singular; its angle is undefined.")
    n = xx*yd - yy*xd
    nd = xx*poly_value(poly_derivative(dy), z) - yy*poly_value(poly_derivative(dx), z)
    qd = 2*(xx*xd + yy*yd)
    return n/q, (nd*q - n*qd)/(q*q)


def get_alpha_min_max(segment, length):
    x, y = tangent_coefficients(segment, length)
    n = poly_subtract(poly_product(x, poly_derivative(y)),
                      poly_product(y, poly_derivative(x)))
    # Highest terms cancel identically: N has degree at most two.
    n = n[:3]
    q = poly_subtract(poly_product(x, x), [-v for v in poly_product(y, y)])
    qd = poly_derivative(q)
    r = poly_subtract(poly_product(poly_derivative(n), q), poly_product(n, qd))
    h = poly_subtract(poly_product(poly_derivative(r), q),
                      [2*v for v in poly_product(r, qd)])
    # Check the denominator at its extrema, not on a sampled grid.
    for z in [0.0, 1.0] + polynomial_roots(qd):
        angle_derivatives(x, y, z)
    first = [angle_derivatives(x, y, z)[0] / length
             for z in [0.0, 1.0] + polynomial_roots(r)]
    second = [angle_derivatives(x, y, z)[1] / length**2
              for z in [0.0, 1.0] + polynomial_roots(h)]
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
        tx = [x.b, 2*x.c*duration, 3*x.d*duration**2]
        ty = [y.b, 2*y.c*duration, 3*y.d*duration**2]
        boundaries = [0.0] + [z for z in polynomial_roots(ty) if 0 < z < 1] + [1.0]
        self.branches = []
        raw = math.atan2(y.b, x.b)
        anchor = raw if previous is None else self.near(raw, previous)
        for left, right in zip(boundaries, boundaries[1:]):
            middle = (left + right)/2
            raw = math.atan2(poly_value(ty, middle), poly_value(tx, middle))
            anchor = self.near(raw, anchor)
            self.branches.append((right, anchor))
            raw_end = math.atan2(poly_value(ty, right), poly_value(tx, right))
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
        raw = math.atan2(polynomial_first_derivative(self.y, time),
                         polynomial_first_derivative(self.x, time))
        return self.near(raw, anchor)


# ============================================================
# Candidate helpers
# ============================================================

def add_candidate(candidates, u, segment_length):
    if u >= 0.0 and u <= segment_length:
        candidates.append(u)


def get_first_derivative_candidates(poly, segment_length):
    candidates = []

    candidates.append(0.0)
    candidates.append(segment_length)

    # Extremum of:
    #
    # p'(u) = b + 2cu + 3du²
    #
    # p''(u) = 2c + 6du = 0
    #
    # u = -c / (3d)

    if poly.d != 0.0:
        u = -poly.c / (3.0 * poly.d)
        add_candidate(candidates, u, segment_length)

    return candidates


def get_second_derivative_candidates(segment_length):
    candidates = []

    # p''(u) is linear, therefore its extrema
    # are always at the segment boundaries.

    candidates.append(0.0)
    candidates.append(segment_length)

    return candidates


# ============================================================
# Extremum helpers
# ============================================================

def get_first_derivative_min_max(poly, segment_length):
    candidates = get_first_derivative_candidates(
        poly,
        segment_length
    )

    first_value = polynomial_first_derivative(
        poly,
        candidates[0]
    )

    value_min = first_value
    value_max = first_value

    for i in range(1, len(candidates)):
        value = polynomial_first_derivative(
            poly,
            candidates[i]
        )

        value_min = minimum(value_min, value)
        value_max = maximum(value_max, value)

    return value_min, value_max


def get_second_derivative_min_max(poly, segment_length):
    value_0 = polynomial_second_derivative(poly, 0.0)

    value_1 = polynomial_second_derivative(
        poly,
        segment_length
    )

    value_min = minimum(value_0, value_1)
    value_max = maximum(value_0, value_1)

    return value_min, value_max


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


def get_limits():
    limits = [(VX_MIN, VX_MAX), (VY_MIN, VY_MAX),
              (AX_MIN, AX_MAX), (AY_MIN, AY_MAX),
              (ALPHA_V_MIN, ALPHA_V_MAX), (ALPHA_A_MIN, ALPHA_A_MAX)]
    # Convert degree limits once per optimization. All angle calculations use rad.
    limits[4] = tuple(math.radians(value) for value in limits[4])
    limits[5] = tuple(math.radians(value) for value in limits[5])
    return limits


# ============================================================
# Segment calculations / main algorithm
# ============================================================


def calculate_segment_limit(segment, segment_length, limits=None):
    if limits is None:
        limits = get_limits()
    alpha_first, alpha_second = get_alpha_min_max(segment, segment_length)
    derivatives = [
        get_first_derivative_min_max(segment.x, segment_length),
        get_first_derivative_min_max(segment.y, segment_length),
        get_second_derivative_min_max(segment.x, segment_length),
        get_second_derivative_min_max(segment.y, segment_length),
        alpha_first,
        alpha_second
    ]
    interval = (0.0, math.inf)
    for i, (derivative_min, derivative_max) in enumerate(derivatives):
        lower, upper = limits[i]
        if i in (2, 3, 5):
            candidate = acceleration_limit_from_second_derivative(
                derivative_min, derivative_max, lower, upper)
        else:
            candidate = velocity_limit_from_derivative(
                derivative_min, derivative_max, lower, upper)
        interval = intersect_intervals(interval, candidate)
    segment.velocity_interval = interval
    return interval


def time_polynomial(poly, velocity):
    return Polynomial3(poly.a, poly.b * velocity,
                       poly.c * velocity**2, poly.d * velocity**3)


def calculate_optimized_path(segments, total_length):
    limits = get_limits()
    global_interval = (0.0, math.inf)
    for i, segment in enumerate(segments):
        end = segments[i + 1].sb if i + 1 < len(segments) else total_length
        interval = calculate_segment_limit(segment, end - segment.sb, limits)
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
        x = time_polynomial(segment.x, velocity)
        y = time_polynomial(segment.y, velocity)
        alpha = TangentAngle(x, y, duration, alpha_start)
        timed_segments.append(TimedSegment(segment.sb / velocity, x, y, alpha))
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
    sheet.append(["tb [s]", "A_x", "B_x", "C_x", "D_x",
                  "A_y", "B_y", "C_y", "D_y",
                  "Alpha start [rad]"])
    for segment in result.segments:
        row = [segment.tb]
        for poly in (segment.x, segment.y):
            row.extend([poly.a, poly.b, poly.c, poly.d])
        row.append(segment.alpha.value(0.0))
        sheet.append(row)
    # As in the input, the final boundary has no polynomial coefficients.
    sheet.append([result.total_time])
    sheet.freeze_panes = "B2"
    for column in sheet.columns:
        sheet.column_dimensions[column[0].column_letter].width = 23
    summary = workbook.create_sheet("Summary")
    summary.append(["Quantity", "Value", "Unit"])
    summary.append(["Constant path velocity", result.velocity, "m/s"])
    summary.append(["Total time", result.total_time, "s"])
    summary.append(["Polynomial form", "A + B*(t-tb) + C*(t-tb)^2 + D*(t-tb)^3"])
    summary.append(["Position unit", "m"])
    summary.append(["Alpha unit", "rad"])
    summary.append(["Alpha formula (math)", "atan2(B_y+2*C_y*tau+3*D_y*tau^2, B_x+2*C_x*tau+3*D_x*tau^2)"])
    summary.append(["Local time", "tau = t - tb"])
    summary.append(["Alpha continuity", "Unwrap atan2 continuously from Alpha start; alpha is not a cubic."])
    summary.append(["Excel ATAN2", "Excel uses ATAN2(x, y), unlike math.atan2(y, x)."])
    branches = workbook.create_sheet("Alpha branches")
    branches.append(["Segment (0-based)", "Local time start [s]", "Local time end [s]", "Reference [rad]"])
    for i, segment in enumerate(result.segments):
        start = 0.0
        for end, reference in segment.alpha.branches:
            end *= segment.alpha.duration
            branches.append([i, start, end, reference])
            start = end
    summary.append(["Branch evaluation", "alpha = raw + 2*pi*round((reference-raw)/(2*pi)); use Alpha branches."])
    summary.column_dimensions["A"].width = 28
    summary.column_dimensions["B"].width = 58
    try:
        workbook.save(filename)
    finally:
        workbook.close()
