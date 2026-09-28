import math
import openpyxl


FILENAME = "input/Seam_1_coefficients.xlsx"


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


EPS = 1e-10
# Dimensionless bounds for the squared tangent norm error.
ARC_LENGTH_TOL = 2e-2  # At most 2% squared-norm error (about 1% norm error).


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

def load_path():
    workbook = openpyxl.load_workbook(FILENAME, data_only=True)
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


def alpha_polynomial(segment, alpha_start):
    x, y = segment.x, segment.y
    return Polynomial3(
        alpha_start,
        2.0 * (x.b * y.c - y.b * x.c),
        3.0 * (x.b * y.d - y.b * x.d),
        2.0 * (x.c * y.d - y.c * x.d)
    )


def calculate_alpha_prime(segment, u):
    return polynomial_first_derivative(alpha_polynomial(segment, 0.0), u)


def calculate_alpha_second(segment, u):
    return polynomial_second_derivative(alpha_polynomial(segment, 0.0), u)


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
    if axis_min > axis_max or derivative_min > derivative_max:
        raise ValueError("Ungueltige Min-/Max-Grenzen.")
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
# Input validation
# ============================================================


def require_finite(value, name):
    if (not isinstance(value, (int, float)) or isinstance(value, bool)
            or not math.isfinite(value)):
        raise ValueError(name + " muss eine endliche Zahl sein.")


def validate_arc_length(segment, length, index):
    # Use z = u / length. These are the coefficients of |r'(L*z)|^2 - 1.
    x = (segment.x.b, 2.0 * segment.x.c * length,
         3.0 * segment.x.d * length * length)
    y = (segment.y.b, 2.0 * segment.y.c * length,
         3.0 * segment.y.d * length * length)
    coefficients = [
        x[0]**2 + y[0]**2 - 1.0,
        2.0 * (x[0]*x[1] + y[0]*y[1]),
        x[1]**2 + y[1]**2 + 2.0 * (x[0]*x[2] + y[0]*y[2]),
        2.0 * (x[1]*x[2] + y[1]*y[2]),
        x[2]**2 + y[2]**2
    ]
    # Convert the quartic to Bernstein coefficients on [0, 1].
    # Their convex hull bounds the polynomial everywhere, without sampling.
    # This avoids overly conservative bounds from cancelling power coefficients.
    bernstein = []
    for j in range(5):
        bernstein.append(sum(
            coefficients[k] * math.comb(j, k) / math.comb(4, k)
            for k in range(j + 1)
        ))
    error_bound = max(abs(value) for value in bernstein)
    if not math.isfinite(error_bound) or error_bound > ARC_LENGTH_TOL:
        raise ValueError(
            f"Segment {index}: Bogenlaengenidentitaet nicht ausreichend "
            f"erfuellt (Koeffizienten-Fehlerschranke {error_bound:.6g}, "
            f"Toleranz {ARC_LENGTH_TOL:g}). Vereinfachte Alpha-Formeln "
            "sind nicht gerechtfertigt."
        )
    if error_bound > EPS:
        print(f"Warnung: Segment {index}: Bogenlaengenidentitaet nur "
              f"naeherungsweise erfuellt (Fehlerschranke {error_bound:.6g}). "
              "Alpha und seine Grenzen sind entsprechend naeherungsweise.")


def validate_path(segments, total_length):
    if not segments:
        raise ValueError("Die Bahn enthaelt keine Segmente.")
    require_finite(total_length, "Gesamtbogenlaenge")
    for i, segment in enumerate(segments):
        require_finite(segment.sb, f"Segment {i}: sb")
        for poly in (segment.x, segment.y):
            for value in (poly.a, poly.b, poly.c, poly.d):
                require_finite(value, f"Segment {i}: Polynomkoeffizient")
    if segments[0].sb != 0.0:
        raise ValueError("Der erste Segmentstart muss fuer s(t) = V*t null sein.")
    for i, segment in enumerate(segments):
        end = segments[i + 1].sb if i + 1 < len(segments) else total_length
        if end <= segment.sb:
            raise ValueError("sb muss streng steigen; die Gesamtlaenge muss "
                             "groesser als der letzte Segmentstart sein.")
        validate_arc_length(segment, end - segment.sb, i)


def get_limits():
    limits = [(VX_MIN, VX_MAX), (VY_MIN, VY_MAX),
              (AX_MIN, AX_MAX), (AY_MIN, AY_MAX),
              (ALPHA_V_MIN, ALPHA_V_MAX), (ALPHA_A_MIN, ALPHA_A_MAX)]
    for lower, upper in limits:
        require_finite(lower, "Constraint-Minimum")
        require_finite(upper, "Constraint-Maximum")
        if lower > upper:
            raise ValueError("Constraint-Minimum ist groesser als Maximum.")
    # Convert degree limits once per optimization. All alpha polynomials use rad.
    limits[4] = tuple(math.radians(value) for value in limits[4])
    limits[5] = tuple(math.radians(value) for value in limits[5])
    return limits


# ============================================================
# Segment calculations / main algorithm
# ============================================================


def calculate_segment_limit(segment, segment_length, limits=None):
    if limits is None:
        limits = get_limits()
    alpha = alpha_polynomial(segment, 0.0)
    derivatives = [
        get_first_derivative_min_max(segment.x, segment_length),
        get_first_derivative_min_max(segment.y, segment_length),
        get_second_derivative_min_max(segment.x, segment_length),
        get_second_derivative_min_max(segment.y, segment_length),
        get_first_derivative_min_max(alpha, segment_length),
        get_second_derivative_min_max(alpha, segment_length)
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
    validate_path(segments, total_length)
    limits = get_limits()
    global_interval = (0.0, math.inf)
    for i, segment in enumerate(segments):
        end = segments[i + 1].sb if i + 1 < len(segments) else total_length
        interval = calculate_segment_limit(segment, end - segment.sb, limits)
        global_interval = intersect_intervals(global_interval, interval)
    if global_interval is None or global_interval[1] <= 0.0:
        raise ValueError("Keine positive konstante Bahngeschwindigkeit "
                         "erfuellt alle Constraints.")
    velocity = global_interval[1]
    if not math.isfinite(velocity):
        raise ValueError("Keine endliche obere Geschwindigkeitsgrenze durch "
                         "die Constraints gefunden; es gibt kein endliches Maximum.")
    timed_segments = []
    alpha_start = calculate_alpha(segments[0], 0.0)
    for i, segment in enumerate(segments):
        end = segments[i + 1].sb if i + 1 < len(segments) else total_length
        alpha = alpha_polynomial(segment, alpha_start)
        timed_segments.append(TimedSegment(
            segment.sb / velocity,
            time_polynomial(segment.x, velocity),
            time_polynomial(segment.y, velocity),
            time_polynomial(alpha, velocity)
        ))
        # Integrate continuously without wrapping at +/- pi.
        alpha_start = polynomial_value(alpha, end - segment.sb)
    return TimedPath(velocity, total_length / velocity,
                     timed_segments, global_interval)


# ============================================================
# Main
# ============================================================


def main():
    try:
        segments, total_length = load_path()
        result = calculate_optimized_path(segments, total_length)
    except (ValueError, OSError) as error:
        print("Fehler:", error)
        return
    print("Zulaessiges V-Intervall:", result.velocity_interval)
    print("Maximale konstante Bahngeschwindigkeit:", result.velocity)
    print("Gesamtzeit:", result.total_time)
    print("Polynome: A + B*(t-tb) + C*(t-tb)^2 + D*(t-tb)^3; Alpha in rad")
    for i, segment in enumerate(result.segments):
        print(f"Segment {i}: tb = {segment.tb:.12g}")
        for name, poly in (("x", segment.x), ("y", segment.y),
                           ("alpha", segment.alpha)):
            print(f"  {name}: A={poly.a:.12g}, B={poly.b:.12g}, "
                  f"C={poly.c:.12g}, D={poly.d:.12g}")
    print("Letzte Zeitgrenze:", result.total_time)


if __name__ == "__main__":
    main()
