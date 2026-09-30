import math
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


# Fixed capacities: input/output paths are cubic. Intermediate angle
# polynomials need degree at most 9 before exact leading cancellations.
MAX_SEGMENTS = 4096
MAX_POLYNOMIAL_DEGREE = 10
MAX_COEFFICIENTS = MAX_POLYNOMIAL_DEGREE + 1
MAX_ROOTS = 2 * MAX_POLYNOMIAL_DEGREE + 2
MAX_BRANCHES = MAX_ROOTS + 1


# Data records. All arrays and nested records are allocated during init.
class Polynomial:
    def __init__(self):
        self.coefficients = [0.0] * MAX_COEFFICIENTS
        self.degree = 0


class Interval:
    def __init__(self):
        self.lower = 0.0
        self.upper = 0.0
        self.unbounded = True
        self.valid = True


class Extrema:
    def __init__(self):
        self.minimum = 0.0
        self.maximum = 0.0


class TangentAngle:
    def __init__(self):
        self.dx = Polynomial()
        self.dy = Polynomial()
        self.duration = 0.0
        self.ends = [0.0] * MAX_BRANCHES
        self.anchors = [0.0] * MAX_BRANCHES
        self.count = 0


class Segment:
    def __init__(self):
        self.sb = 0.0
        self.tb = 0.0
        self.x = Polynomial()
        self.y = Polynomial()
        self.alpha = TangentAngle()
        self.alpha_start_rad = 0.0
        self.alpha_start_deg = 0.0
        self.velocity_interval = Interval()


class PathData:
    def __init__(self):
        self.segments = [None] * MAX_SEGMENTS
        for i in range(MAX_SEGMENTS):
            self.segments[i] = Segment()
        self.count = 0
        self.total_length = 0.0
        self.total_time = 0.0
        self.velocity = 0.0
        self.velocity_interval = Interval()


class RootFrame:
    def __init__(self):
        self.polynomial = Polynomial()
        self.derivative = Polynomial()
        self.roots = [0.0] * MAX_ROOTS
        self.count = 0
        self.points = [0.0] * (MAX_ROOTS + 2)


class Workspace:
    def __init__(self):
        self.frames = [None] * MAX_COEFFICIENTS
        for i in range(MAX_COEFFICIENTS):
            self.frames[i] = RootFrame()
        self.x = Polynomial()
        self.y = Polynomial()
        self.dx = Polynomial()
        self.dy = Polynomial()
        self.ddx = Polynomial()
        self.ddy = Polynomial()
        self.n = Polynomial()
        self.q = Polynomial()
        self.qd = Polynomial()
        self.r = Polynomial()
        self.h = Polynomial()
        self.a = Polynomial()
        self.b = Polynomial()
        self.c = Polynomial()
        self.d = Polynomial()
        self.extrema = Extrema()
        self.alpha_first = Extrema()
        self.alpha_second = Extrema()
        self.first_value = 0.0
        self.second_value = 0.0
        self.candidate = Interval()
        self.boundaries = [0.0] * (MAX_ROOTS + 2)


class Optimizer:
    def __init__(self):
        self.input_path = PathData()
        self.weld_path = PathData()
        self.result = PathData()
        self.workspace = Workspace()


def clear_polynomial(result):
    for i in range(MAX_COEFFICIENTS):
        result.coefficients[i] = 0.0
    result.degree = 0


def trim_polynomial(poly):
    while poly.degree > 0 and poly.coefficients[poly.degree] == 0.0:
        poly.degree -= 1


def copy_polynomial(source, result):
    for i in range(MAX_COEFFICIENTS):
        result.coefficients[i] = source.coefficients[i]
    result.degree = source.degree


def polynomial_value(poly, u):
    value = 0.0
    i = poly.degree
    while i >= 0:
        value = value * u + poly.coefficients[i]
        i -= 1
    return value


def derivative_polynomial(source, order, result):
    if source is result:
        raise ValueError("Derivative destination must differ from input.")
    if order < 0:
        raise ValueError("Derivative order must be nonnegative.")
    clear_polynomial(result)
    if order > source.degree:
        return
    result.degree = source.degree - order
    for i in range(order, source.degree + 1):
        coefficient = source.coefficients[i]
        for j in range(order):
            coefficient *= i - j
        result.coefficients[i - order] = coefficient
    trim_polynomial(result)


def combine_polynomials(first, second, second_factor, result):
    if result is first or result is second:
        raise ValueError("Sum destination must differ from inputs.")
    clear_polynomial(result)
    result.degree = max(first.degree, second.degree)
    for i in range(result.degree + 1):
        result.coefficients[i] = first.coefficients[i] + second_factor * second.coefficients[i]
    trim_polynomial(result)


def multiply_polynomials(first, second, result):
    if result is first or result is second:
        raise ValueError("Product destination must differ from inputs.")
    degree = first.degree + second.degree
    if degree > MAX_POLYNOMIAL_DEGREE:
        raise ValueError("Polynomial capacity exceeded.")
    clear_polynomial(result)
    result.degree = degree
    for i in range(first.degree + 1):
        for j in range(second.degree + 1):
            result.coefficients[i + j] += first.coefficients[i] * second.coefficients[j]
    trim_polynomial(result)


def scale_polynomial(source, factor, result):
    copy_polynomial(source, result)
    for i in range(result.degree + 1):
        result.coefficients[i] *= factor
    trim_polynomial(result)


def scale_argument(source, factor, result):
    copy_polynomial(source, result)
    for i in range(result.degree + 1):
        result.coefficients[i] *= factor ** i
    trim_polynomial(result)


def add_root(frame, root):
    # Insert in sorted order, merging numerically identical candidates.
    position = 0
    while position < frame.count:
        if abs(frame.roots[position] - root) <= 1e-14:
            return
        if frame.roots[position] > root:
            break
        position += 1
    if frame.count >= MAX_ROOTS:
        raise ValueError("Root capacity exceeded.")
    i = frame.count
    while i > position:
        frame.roots[i] = frame.roots[i - 1]
        i -= 1
    frame.roots[position] = root
    frame.count += 1


def polynomial_roots(source, lower, upper, work, depth=0):
    # Each recursive invocation owns one preallocated frame. Results remain
    # in work.frames[depth] until the next root search at that depth.
    if depth >= MAX_COEFFICIENTS:
        raise ValueError("Root recursion capacity exceeded.")
    if not math.isfinite(lower) or not math.isfinite(upper) or lower > upper:
        raise ValueError("Invalid root interval.")
    frame = work.frames[depth]
    frame.count = 0
    copy_polynomial(source, frame.polynomial)
    poly = frame.polynomial
    trim_polynomial(poly)
    if poly.degree == 0:
        return
    scale = 0.0
    for i in range(poly.degree + 1):
        scale = max(scale, abs(poly.coefficients[i]))
    for i in range(poly.degree + 1):
        poly.coefficients[i] /= scale
    if poly.degree == 1:
        root = -poly.coefficients[0] / poly.coefficients[1]
        if lower - 1e-14 <= root <= upper + 1e-14:
            root = min(upper, max(lower, root))
            add_root(frame, root)
        return
    derivative_polynomial(poly, 1, frame.derivative)
    polynomial_roots(frame.derivative, lower, upper, work, depth + 1)
    child = work.frames[depth + 1]
    frame.points[0] = lower
    for i in range(child.count):
        frame.points[i + 1] = child.roots[i]
    point_count = child.count + 2
    frame.points[point_count - 1] = upper
    magnitude = 0.0
    for i in range(poly.degree + 1):
        magnitude += abs(poly.coefficients[i])
    tolerance = 64.0 * math.ulp(1.0) * magnitude
    for i in range(point_count):
        value = polynomial_value(poly, frame.points[i])
        if abs(value) <= tolerance:
            add_root(frame, frame.points[i])
    for i in range(point_count - 1):
        left = frame.points[i]
        right = frame.points[i + 1]
        fl = polynomial_value(poly, left)
        fr = polynomial_value(poly, right)
        if abs(fl) <= tolerance or abs(fr) <= tolerance:
            continue
        if not ((fl < 0 and fr > 0) or (fr < 0 and fl > 0)):
            continue
        for iteration in range(60):
            middle = (left + right) / 2.0
            if middle == left or middle == right:
                break
            fm = polynomial_value(poly, middle)
            if fm == 0.0:
                left = middle
                right = middle
                break
            if (fl < 0 and fm > 0) or (fm < 0 and fl > 0):
                right = middle
            else:
                left = middle
                fl = fm
        add_root(frame, (left + right) / 2.0)


def polynomial_min_max(poly, work, result):
    # The caller has already normalized the argument to [0, 1].
    derivative_polynomial(poly, 1, work.d)
    polynomial_roots(work.d, 0.0, 1.0, work)
    value = polynomial_value(poly, 0.0)
    result.minimum = value
    result.maximum = value
    frame = work.frames[0]
    for i in range(frame.count + 1):
        z = 1.0
        if i < frame.count:
            z = frame.roots[i]
        value = polynomial_value(poly, z)
        result.minimum = min(result.minimum, value)
        result.maximum = max(result.maximum, value)


# Geometry and angle calculations reuse the workspace polynomial records.
def prepare_tangent(segment, length, work):
    derivative_polynomial(segment.x, 1, work.a)
    scale_argument(work.a, length, work.x)
    derivative_polynomial(segment.y, 1, work.a)
    scale_argument(work.a, length, work.y)
    scale = 0.0
    for i in range(MAX_COEFFICIENTS):
        scale = max(scale, abs(work.x.coefficients[i]))
        scale = max(scale, abs(work.y.coefficients[i]))
    if scale == 0.0:
        raise ValueError("The tangent is zero; its angle is undefined.")
    for i in range(MAX_COEFFICIENTS):
        work.x.coefficients[i] /= scale
        work.y.coefficients[i] /= scale
    derivative_polynomial(work.x, 1, work.dx)
    derivative_polynomial(work.y, 1, work.dy)
    derivative_polynomial(work.dx, 1, work.ddx)
    derivative_polynomial(work.dy, 1, work.ddy)


def angle_derivatives(z, work):
    x = polynomial_value(work.x, z)
    y = polynomial_value(work.y, z)
    dx = polynomial_value(work.dx, z)
    dy = polynomial_value(work.dy, z)
    ddx = polynomial_value(work.ddx, z)
    ddy = polynomial_value(work.ddy, z)
    q = x*x + y*y
    if q <= 1e-24:
        raise ValueError("The tangent is zero or numerically singular.")
    n = x*dy - y*dx
    nd = x*ddy - y*ddx
    qd = 2*(x*dx + y*dy)
    work.first_value = n/q
    work.second_value = (nd*q - n*qd)/(q*q)


def get_alpha_min_max(segment, length, work):
    prepare_tangent(segment, length, work)
    multiply_polynomials(work.x, work.dy, work.a)
    multiply_polynomials(work.y, work.dx, work.b)
    combine_polynomials(work.a, work.b, -1.0, work.n)
    multiply_polynomials(work.x, work.x, work.a)
    multiply_polynomials(work.y, work.y, work.b)
    combine_polynomials(work.a, work.b, 1.0, work.q)
    derivative_polynomial(work.q, 1, work.qd)
    derivative_polynomial(work.n, 1, work.a)
    multiply_polynomials(work.a, work.q, work.b)
    multiply_polynomials(work.n, work.qd, work.c)
    combine_polynomials(work.b, work.c, -1.0, work.r)
    derivative_polynomial(work.r, 1, work.a)
    multiply_polynomials(work.a, work.q, work.b)
    multiply_polynomials(work.r, work.qd, work.c)
    combine_polynomials(work.b, work.c, -2.0, work.h)
    polynomial_roots(work.qd, 0.0, 1.0, work)
    frame = work.frames[0]
    angle_derivatives(0.0, work)
    angle_derivatives(1.0, work)
    for i in range(frame.count):
        angle_derivatives(frame.roots[i], work)
    for order in range(2):
        root_poly = work.r
        extrema = work.alpha_first
        divisor = length
        if order == 1:
            root_poly = work.h
            extrema = work.alpha_second
            divisor = length * length
        polynomial_roots(root_poly, 0.0, 1.0, work)
        angle_derivatives(0.0, work)
        value = work.first_value
        if order == 1:
            value = work.second_value
        extrema.minimum = value / divisor
        extrema.maximum = value / divisor
        for i in range(frame.count + 1):
            z = 1.0
            if i < frame.count:
                z = frame.roots[i]
            angle_derivatives(z, work)
            value = work.first_value
            if order == 1:
                value = work.second_value
            value /= divisor
            extrema.minimum = min(extrema.minimum, value)
            extrema.maximum = max(extrema.maximum, value)


def near_angle(angle, reference):
    return angle + 2*math.pi*round((reference-angle)/(2*math.pi))


def prepare_angle(x, y, duration, previous, has_previous, work, result):
    derivative_polynomial(x, 1, result.dx)
    derivative_polynomial(y, 1, result.dy)
    result.duration = duration
    scale_argument(result.dx, duration, work.a)
    scale_argument(result.dy, duration, work.b)
    polynomial_roots(work.b, 0.0, 1.0, work)
    frame = work.frames[0]
    work.boundaries[0] = 0.0
    count = 1
    for i in range(frame.count):
        z = frame.roots[i]
        if z > 0.0 and z < 1.0:
            work.boundaries[count] = z
            count += 1
    work.boundaries[count] = 1.0
    result.count = count
    raw = math.atan2(result.dy.coefficients[0], result.dx.coefficients[0])
    anchor = raw
    if has_previous:
        anchor = near_angle(raw, previous)
    for i in range(count):
        left = work.boundaries[i]
        right = work.boundaries[i + 1]
        middle = (left + right)/2.0
        tx = polynomial_value(work.a, middle)
        ty = polynomial_value(work.b, middle)
        raw = math.atan2(ty, tx)
        anchor = near_angle(raw, anchor)
        result.ends[i] = right
        result.anchors[i] = anchor
        tx = polynomial_value(work.a, right)
        ty = polynomial_value(work.b, right)
        raw = math.atan2(ty, tx)
        anchor = near_angle(raw, anchor)


def angle_value(angle, time):
    z = time / angle.duration
    anchor = angle.anchors[angle.count - 1]
    for i in range(angle.count):
        if z <= angle.ends[i]:
            anchor = angle.anchors[i]
            break
    dx = polynomial_value(angle.dx, time)
    dy = polynomial_value(angle.dy, time)
    raw = math.atan2(dy, dx)
    return near_angle(raw, anchor)


# Intervals explicitly distinguish empty and unbounded intervals.
def reset_interval(interval):
    interval.lower = 0.0
    interval.upper = 0.0
    interval.unbounded = True
    interval.valid = True


def copy_interval(source, result):
    result.lower = source.lower
    result.upper = source.upper
    result.unbounded = source.unbounded
    result.valid = source.valid


def intersect_intervals(interval, candidate):
    if not interval.valid or not candidate.valid:
        interval.valid = False
        return
    interval.lower = max(interval.lower, candidate.lower)
    if not candidate.unbounded:
        if interval.unbounded or candidate.upper < interval.upper:
            interval.upper = candidate.upper
        interval.unbounded = False
    if not interval.unbounded and interval.lower > interval.upper:
        interval.valid = False


def velocity_limit_from_derivative(derivative_min, derivative_max,
                                   axis_min, axis_max, result):
    reset_interval(result)
    for i in range(2):
        derivative = derivative_min
        if i == 1:
            derivative = derivative_max
        if derivative > 0.0:
            lower = axis_min / derivative
            upper = axis_max / derivative
        elif derivative < 0.0:
            lower = axis_max / derivative
            upper = axis_min / derivative
        else:
            if axis_min > 0.0 or axis_max < 0.0:
                result.valid = False
                return
            continue
        result.lower = max(result.lower, lower)
        if result.unbounded or upper < result.upper:
            result.upper = upper
        result.unbounded = False
        if result.lower > result.upper:
            result.valid = False
            return


def acceleration_limit_from_second_derivative(derivative_min, derivative_max,
                                              axis_min, axis_max, result):
    velocity_limit_from_derivative(derivative_min, derivative_max,
                                   axis_min, axis_max, result)
    if not result.valid:
        return
    result.lower = math.sqrt(result.lower)
    if not result.unbounded:
        result.upper = math.sqrt(result.upper)


def apply_axis_limit(poly, order, length, lower, upper, work, interval):
    derivative_polynomial(poly, order, work.a)
    scale_argument(work.a, length, work.b)
    polynomial_min_max(work.b, work, work.extrema)
    if order == 1:
        velocity_limit_from_derivative(work.extrema.minimum, work.extrema.maximum,
                                       lower, upper, work.candidate)
    else:
        acceleration_limit_from_second_derivative(
            work.extrema.minimum, work.extrema.maximum, lower, upper, work.candidate)
    intersect_intervals(interval, work.candidate)


def calculate_segment_limit(segment, length, work):
    if length <= 0.0:
        raise ValueError("Segment length must be positive.")
    interval = segment.velocity_interval
    reset_interval(interval)
    apply_axis_limit(segment.x, 1, length, VX_MIN, VX_MAX, work, interval)
    apply_axis_limit(segment.y, 1, length, VY_MIN, VY_MAX, work, interval)
    apply_axis_limit(segment.x, 2, length, AX_MIN, AX_MAX, work, interval)
    apply_axis_limit(segment.y, 2, length, AY_MIN, AY_MAX, work, interval)
    get_alpha_min_max(segment, length, work)
    velocity_limit_from_derivative(work.alpha_first.minimum, work.alpha_first.maximum,
                                   ALPHA_V_MIN, ALPHA_V_MAX, work.candidate)
    intersect_intervals(interval, work.candidate)
    acceleration_limit_from_second_derivative(
        work.alpha_second.minimum, work.alpha_second.maximum,
        ALPHA_A_MIN, ALPHA_A_MAX, work.candidate)
    intersect_intervals(interval, work.candidate)


def extract_weld_path(source, result, offset=OFFSET_LENGTH):
    if source is result:
        raise ValueError("Weld destination must differ from input.")
    result.count = 0
    start = -1
    end = -1
    for i in range(source.count + 1):
        boundary = source.total_length
        if i < source.count:
            boundary = source.segments[i].sb
        if start < 0 and abs(boundary - offset) <= 1e-9:
            start = i
        if end < 0 and abs(boundary - (source.total_length - offset)) <= 1e-9:
            end = i
    if start < 0 or end < 0 or start >= end:
        raise ValueError("The weld boundaries do not match the input segment boundaries.")
    origin = source.segments[start].sb
    boundary = source.total_length
    if end < source.count:
        boundary = source.segments[end].sb
    result.total_length = boundary - origin
    for i in range(start, end):
        target = result.segments[result.count]
        target.sb = source.segments[i].sb - origin
        copy_polynomial(source.segments[i].x, target.x)
        copy_polynomial(source.segments[i].y, target.y)
        result.count += 1


def calculate_optimized_path(source, work, result):
    if source is result:
        raise ValueError("Result destination must differ from input.")
    result.count = 0
    reset_interval(result.velocity_interval)
    if source.count == 0:
        raise ValueError("No weld segments available.")
    for i in range(source.count):
        segment = source.segments[i]
        end = source.total_length
        if i + 1 < source.count:
            end = source.segments[i + 1].sb
        calculate_segment_limit(segment, end - segment.sb, work)
        intersect_intervals(result.velocity_interval, segment.velocity_interval)
    interval = result.velocity_interval
    if not interval.valid or (not interval.unbounded and interval.upper <= 0.0):
        raise ValueError("No positive constant path velocity satisfies all constraints.")
    if interval.unbounded or not math.isfinite(interval.upper):
        raise ValueError("The constraints provide no finite upper velocity bound.")
    result.velocity = interval.upper
    result.total_length = source.total_length
    result.total_time = source.total_length / result.velocity
    previous = 0.0
    for i in range(source.count):
        segment = source.segments[i]
        target = result.segments[i]
        end = source.total_length
        if i + 1 < source.count:
            end = source.segments[i + 1].sb
        duration = (end - segment.sb) / result.velocity
        target.sb = segment.sb
        target.tb = segment.sb / result.velocity
        scale_argument(segment.x, result.velocity, target.x)
        scale_argument(segment.y, result.velocity, target.y)
        prepare_angle(target.x, target.y, duration, previous, i > 0, work, target.alpha)
        target.alpha_start_rad = angle_value(target.alpha, 0.0)
        target.alpha_start_deg = math.degrees(target.alpha_start_rad)
        copy_interval(segment.velocity_interval, target.velocity_interval)
        previous = angle_value(target.alpha, duration)
    result.count = source.count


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
