"""Constant-speed time parametrization with explicitly owned working storage.

Input coordinates are cubic polynomials in local distance u=s-sb. Constraints
on linear/angular velocity and acceleration are converted to intervals for
one common nonnegative parameter speed V=ds/dt. The maximum finite admissible
V then defines time polynomials via u=V*tau and segment start times tb=sb/V.

Notation: z is a normalized segment coordinate in [0,1]; tau is local time.
Spatial angle derivatives and time derivatives must not be interchanged.
Lengths use metres, times seconds, and internal angles radians. Input geometry
is assumed suitable at segment junctions; this module does not repair corners.

All data records and scratch arrays are initialized before calculation for
straightforward mapping to fixed controller storage. Functions mutate explicit
output records rather than return dynamically sized containers. Python itself
still manages runtime objects. Excel and plotting belong to external adapters.
"""

import math


OFFSET_LENGTH = 0.15  # Offset at each end of the input path, in metres.


# ============================================================
# Constants / Limits
# ============================================================

# Set actual limits
# V in m / s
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


# Fixed capacities: input/output paths are cubic. Intermediate angle
# polynomials need degree at most 9 before exact leading cancellations.
MAX_SEGMENTS = 4096
MAX_POLYNOMIAL_DEGREE = 10
MAX_COEFFICIENTS = MAX_POLYNOMIAL_DEGREE + 1
MAX_ROOTS = 2 * MAX_POLYNOMIAL_DEGREE + 2
MAX_BRANCHES = MAX_ROOTS + 1


# Data records. All arrays and nested records are allocated during init.
class Polynomial:
    """Fixed-capacity representation of p(u) = sum(c[i] * u**i).

    Coefficients are stored in ascending power order. Only indices 0..degree
    are active; operations keep higher coefficients zero. A zero polynomial
    has degree 0 and coefficient 0. The array never shrinks when degree falls.
    This record is shared by cubic paths and higher-degree angle auxiliaries;
    all arithmetic is implemented by procedural functions below.
    """
    def __init__(self):
        """Reserve all coefficient slots once and initialize the zero polynomial."""
        self.coefficients = [0.0] * MAX_COEFFICIENTS
        self.degree = 0


class Interval:
    """Closed admissible range for a nonnegative speed or squared speed.

    lower is the included lower bound. upper is meaningful only when
    unbounded is False. valid=False denotes an empty range, regardless of
    the stored bounds. Explicit flags avoid None and an arbitrary numerical
    stand-in for infinity when translating the record to a controller.
    """
    def __init__(self):
        """Initialize a valid nonnegative range with no finite upper bound."""
        self.lower = 0.0
        self.upper = 0.0
        self.unbounded = True
        self.valid = True


class Extrema:
    """Reusable output record for the minimum and maximum of a function.

    The producing function overwrites both fields. This record replaces a
    returned pair and argument unpacking; it does not retain earlier results.
    Its units depend on the producer, such as spatial derivatives or angles.
    """
    def __init__(self):
        """Initialize both reusable output fields; a producer must fill them before use."""
        self.minimum = 0.0
        self.maximum = 0.0


class TangentAngle:
    """Stored evaluation data for the tangent direction of one timed segment.

    dx and dy are derivatives with respect to local time, not position
    polynomials. duration maps local time to z=time/duration. Each active
    ends entry is the upper normalized boundary of an angle branch; anchors
    stores its reference angle in radians. count identifies valid branches.
    The angle itself is atan2(dy, dx), generally not a polynomial. References
    select equivalent angles differing by 2*pi to avoid artificial wrapping.
    Call prepare_angle before evaluating this record with angle_value.
    """
    def __init__(self):
        """Reserve derivative and branch storage; count=0 marks an unprepared record."""
        self.dx = Polynomial()
        self.dy = Polynomial()
        self.duration = 0.0
        self.ends = [0.0] * MAX_BRANCHES
        self.anchors = [0.0] * MAX_BRANCHES
        self.count = 0


class Segment:
    """Common record for a geometric input segment and a timed result segment.

    sb is cumulative starting distance; tb is starting time. In input paths,
    x and y use local distance u. In results, they use local time tau.
    alpha and the two stored start angles are populated for timed results.
    velocity_interval is the admissible speed range for this segment alone,
    not the globally selected speed. Sharing a record simplifies interfaces
    but also reserves timed fields for input segments that do not need them.
    """
    def __init__(self):
        """Allocate geometry, angle and interval records once; numeric fields start at zero."""
        self.sb = 0.0
        self.tb = 0.0
        self.x = Polynomial()
        self.y = Polynomial()
        self.alpha = TangentAngle()
        self.alpha_start_rad = 0.0
        self.alpha_start_deg = 0.0
        self.velocity_interval = Interval()


class PathData:
    """Fixed-capacity path buffer with a separate active segment count.

    Only segments[0..count-1] belong to the current path. total_length is the
    final distance boundary, not another segment. For timed results,
    total_time and velocity describe the complete path; velocity_interval
    is the intersection of all segment constraints. Three separate buffers
    preserve input, extracted geometry and results without aliasing them.
    """
    def __init__(self):
        """Construct every segment slot up front; count=0 initially exposes none of them."""
        self.segments = [None] * MAX_SEGMENTS
        for i in range(MAX_SEGMENTS):
            self.segments[i] = Segment()
        self.count = 0
        self.total_length = 0.0
        self.total_time = 0.0
        self.velocity = 0.0
        self.velocity_interval = Interval()


class RootFrame:
    """Scratch storage owned by one depth of the recursive root solver.

    polynomial holds a normalized copy of that level's input; derivative is
    the input for the child level. points contains derivative roots plus
    interval endpoints. roots[0..count-1] contains sorted root candidates.
    Separate frames prevent a child call from destroying its parent's data.
    The next search at this depth invalidates the previous stored results.
    """
    def __init__(self):
        """Reserve per-depth polynomials, candidate roots and partition boundaries."""
        self.polynomial = Polynomial()
        self.derivative = Polynomial()
        self.roots = [0.0] * MAX_ROOTS
        self.count = 0
        self.points = [0.0] * (MAX_ROOTS + 2)


class Workspace:
    """Preallocated temporary records reused across segments and calculations.

    x/y hold normalized spatial tangents; dx/dy and ddx/ddy are their first
    and second z derivatives. n, q, qd, r and h are angle-related auxiliary
    polynomials. a..d are general scratch polynomials, overwritten as needed.
    Extrema and candidate records replace temporary return objects. frames
    provides one independent root frame per recursion level; boundaries is
    scratch storage for preparing angle branches. A workspace belongs to
    one active calculation and must not be shared by concurrent callers.
    """
    def __init__(self):
        """Allocate all recursion levels and shared scratch records before calculations."""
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
    """Own the complete initialized memory layout of one optimizer instance.

    input_path preserves imported geometry, weld_path holds the selected
    weld area, result receives the time parametrization, and workspace holds
    temporary values. Initialization allocates all arrays and nested records.
    Subsequent math functions reuse them rather than append or allocate new
    polynomial/segment records. Python still allocates runtime objects;
    this layout models fixed controller storage, not allocation-free Python.
    """
    def __init__(self):
        """Allocate three independent paths and one workspace during program initialization."""
        self.input_path = PathData()
        self.weld_path = PathData()
        self.result = PathData()
        self.workspace = Workspace()


def clear_polynomial(result):
    """Overwrite result with the zero polynomial without reallocating its array.

    Clear the entire capacity, not only the previous active degree, so later
    operations may safely read zero coefficients beyond the active range.
    This is destructive and should only be called on an available output.
    """
    for i in range(MAX_COEFFICIENTS):
        result.coefficients[i] = 0.0
    result.degree = 0


def trim_polynomial(poly):
    """Lower the active degree while the highest coefficient is exactly zero.

    The coefficient array and its capacity remain unchanged. No tolerance
    is used: a tiny nonzero coefficient may still influence extrema or roots
    and must not be silently discarded. The zero polynomial retains degree 0.
    """
    while poly.degree > 0 and poly.coefficients[poly.degree] == 0.0:
        poly.degree -= 1


def copy_polynomial(source, result):
    """Copy the full coefficient storage and active degree into an existing record.

    Copying all slots preserves the zero-tail invariant even if result
    previously contained a higher-degree polynomial. Source and destination
    may be identical; this operation does not resize or create storage.
    """
    for i in range(MAX_COEFFICIENTS):
        result.coefficients[i] = source.coefficients[i]
    result.degree = source.degree


def polynomial_value(poly, u):
    """Return p(u) using Horner evaluation from highest to lowest power.

    For a cubic, the recurrence evaluates ((d*u + c)*u + b)*u + a.
    It needs one multiplication and addition per processed coefficient and
    no explicit powers. u is whatever variable the caller's polynomial
    uses: local distance, normalized position, or local time. No conversion
    or interval check is performed here; the input polynomial is unchanged.
    """
    value = 0.0
    i = poly.degree
    while i >= 0:
        value = value * u + poly.coefficients[i]
        i -= 1
    return value


def derivative_polynomial(source, order, result):
    """Write the derivative of nonnegative integer order into result.

    For c[i]*u**i, the derivative coefficient is
    c[i] * i * (i-1) * ... * (i-order+1), stored at index i-order.
    Order 0 copies the polynomial mathematically; an order above its degree
    produces zero. Source and result must differ because result is cleared
    before the coefficients are read. No new coefficient buffer is created.
    """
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
    """Write first(u) + second_factor * second(u) into result.

    Use factor +1 for addition, -1 for subtraction, and other factors for
    expressions such as R'*Q - 2*R*Q'. Coefficients of equal powers combine
    independently. The zero-tail invariant supplies missing higher powers.
    The output must be distinct from both inputs because it is cleared first.
    """
    if result is first or result is second:
        raise ValueError("Sum destination must differ from inputs.")
    clear_polynomial(result)
    result.degree = max(first.degree, second.degree)
    for i in range(result.degree + 1):
        result.coefficients[i] = first.coefficients[i] + second_factor * second.coefficients[i]
    trim_polynomial(result)


def multiply_polynomials(first, second, result):
    """Write the polynomial product first(u) * second(u) into result.

    The nested loops implement coefficient convolution: u**i * u**j has
    power i+j, so each product contributes to result.coefficients[i+j].
    The nominal output degree is the sum of the two input degrees. Check
    capacity before clearing the destination; exact leading cancellations
    are trimmed afterward. Both inputs must be distinct from the output.
    """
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
    """Write factor * source(u), scaling function values but not the argument.

    Every active coefficient is multiplied by the same scalar. This differs
    from scale_argument, where each power gets a different factor. In-place
    operation is allowed because each coefficient is read before replacement.
    A zero factor produces the canonical degree-zero polynomial after trimming.
    """
    copy_polynomial(source, result)
    for i in range(result.degree + 1):
        result.coefficients[i] *= factor
    trim_polynomial(result)


def scale_argument(source, factor, result):
    """Write source(factor*u) by multiplying coefficient i by factor**i.

    For a cubic the new coefficients are a, b*factor, c*factor**2,
    and d*factor**3. factor=segment_length maps local distance to z in [0,1];
    factor=velocity converts a spatial polynomial to local time. This does
    not differentiate the polynomial. In-place operation is supported.
    """
    copy_polynomial(source, result)
    for i in range(result.degree + 1):
        result.coefficients[i] *= factor ** i
    trim_polynomial(result)


def add_root(frame, root):
    # Insert in sorted order, merging numerically identical candidates.
    """Insert a candidate into a frame's sorted, fixed-capacity root array.

    Candidates within 1e-14 of an existing root are treated as duplicates.
    Shift occupied entries backward to make room, without growing the array.
    Only roots[0..count-1] is valid. Report capacity exhaustion instead of
    silently dropping roots. The tolerance is numerical, so very close
    mathematically distinct roots can be merged.
    """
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
    """Find approximate real roots in [lower, upper] using derivative isolation.

    The result is written to work.frames[depth].roots and its count; there
    is no returned list. Bounds must be finite and ordered. Copying and
    normalizing coefficients preserves the caller's polynomial and its roots.
    Constants return no isolated roots, including the identically zero case.

    A linear polynomial is solved directly. For higher degree, recursively
    find the derivative roots. These divide the domain into monotone pieces.
    Evaluate each boundary to retain touching roots, then bisect pieces with
    a sign change. At most 60 halvings are used per piece, with early exits
    for an exact zero or exhausted floating-point resolution.

    Near-zero boundary values use a coefficient-scaled machine-epsilon
    tolerance; candidates are sorted and merged by add_root. This is a
    floating-point approximation, not a certified symbolic solver. The
    optimizer calls it on [0,1] after argument normalization; this function
    itself does not remap the independent variable. Each recursive depth
    uses its own preallocated frame, which is overwritten on its next use.
    """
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
    # Stationary points partition the parent polynomial into monotone pieces.
    # The child frame owns its own coefficients, so parent data survives.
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
    # On the normalized domain, sum(abs(c_i)) provides a value scale for
    # round-off. This is a practical acceptance threshold, not a proof.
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
        # A touching root already accepted at a boundary must not generate
        # additional nearby roots through a round-off-induced sign change.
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
    """Write extrema of an already normalized polynomial on [0,1].

    A continuous polynomial reaches extrema at endpoints or at interior
    zeros of its derivative. Search those derivative roots, evaluate every
    candidate and accumulate minimum/maximum in result. Constant polynomials
    are covered by the endpoint values. Root accuracy limits extrema accuracy.
    Uses work.d and root frames as scratch; poly must not alias those records.
    The caller must apply any distance-to-z conversion before this function.
    """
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
    """Prepare spatial tangents and their z derivatives in the workspace.

    With u=length*z, form X(z)=x_u(length*z) and Y(z)=y_u(length*z).
    Differentiate before scaling the argument: differentiating x(length*z)
    would introduce an unwanted length factor. Divide both tangents by the
    same positive maximum coefficient magnitude. This preserves direction
    and angle derivatives while keeping their relative scaling consistent.
    A zero common scale means the entire segment has no tangent direction.
    work.dx/dy and work.ddx/ddy then hold first and second z derivatives,
    not derivatives of the original positions with respect to time.
    """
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
    """Evaluate first and second angle derivatives with respect to z.

    Requires tangents prepared by prepare_tangent. Here x and y are tangent
    components, not positions. For Q=X*X+Y*Y and N=X*Y'-Y*X',
    alpha_z=N/Q and alpha_zz=(N'*Q-N*Q')/Q**2, where
    N'=X*Y''-Y*X'' and Q'=2*(X*X'+Y*Y'). These follow from atan2
    and the quotient rule without assuming a unit-length tangent.

    Write the values into work.first_value and work.second_value. Conversion
    to spatial derivatives still requires division by length and length**2.
    Reject Q<=1e-24 after common tangent scaling because the direction is
    undefined or numerically singular. No new result record is allocated.
    """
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
    """Write the extrema of spatial alpha_u and alpha_uu for one segment.

    After tangent preparation, construct polynomials (primes mean d/dz):
    N=X*Y'-Y*X', Q=X**2+Y**2, R=N'*Q-N*Q',
    H=R'*Q-2*R*Q'. Thus alpha_z=N/Q, alpha_zz=R/Q**2,
    and alpha_zzz=H/Q**3 wherever Q is nonzero.

    First check Q at endpoints and roots of Q' to reject zero/singular
    tangents. Extrema of alpha_z occur at endpoints or roots of R;
    extrema of alpha_zz occur at endpoints or roots of H. Evaluate those
    candidates and divide by length or length**2 to obtain derivatives
    with respect to local distance. Results are stored in work.alpha_first
    and work.alpha_second. length must be positive. Scratch polynomials and
    root frames are reused; no regular sampling grid determines the limits.
    """
    prepare_tangent(segment, length, work)
    # N is the numerator of alpha_z; Q is the squared tangent magnitude.
    multiply_polynomials(work.x, work.dy, work.a)
    multiply_polynomials(work.y, work.dx, work.b)
    combine_polynomials(work.a, work.b, -1.0, work.n)
    multiply_polynomials(work.x, work.x, work.a)
    multiply_polynomials(work.y, work.y, work.b)
    combine_polynomials(work.a, work.b, 1.0, work.q)
    derivative_polynomial(work.q, 1, work.qd)
    # Quotient rule: d(N/Q)/dz = (N'*Q - N*Q') / Q^2 = R/Q^2.
    derivative_polynomial(work.n, 1, work.a)
    multiply_polynomials(work.a, work.q, work.b)
    multiply_polynomials(work.n, work.qd, work.c)
    combine_polynomials(work.b, work.c, -1.0, work.r)
    # Differentiating R/Q^2 gives (R'*Q - 2*R*Q')/Q^3 = H/Q^3.
    derivative_polynomial(work.r, 1, work.a)
    multiply_polynomials(work.a, work.q, work.b)
    multiply_polynomials(work.r, work.qd, work.c)
    combine_polynomials(work.b, work.c, -2.0, work.h)
    # A continuous positive denominator must remain away from zero at its
    # minima; checking endpoints and Q' roots covers their candidate locations.
    polynomial_roots(work.qd, 0.0, 1.0, work)
    frame = work.frames[0]
    angle_derivatives(0.0, work)
    angle_derivatives(1.0, work)
    for i in range(frame.count):
        angle_derivatives(frame.roots[i], work)
    for order in range(2):
        # Roots of R locate stationary first angle derivatives; roots of H
        # locate stationary second derivatives. Endpoints are always included.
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
            # Since u=length*z, d/du=(1/length)*d/dz.
            value /= divisor
            extrema.minimum = min(extrema.minimum, value)
            extrema.maximum = max(extrema.maximum, value)


def near_angle(angle, reference):
    """Return the equivalent angle nearest to reference, in radians.

    Adding an integer multiple of 2*pi leaves the tangent direction unchanged.
    Rounding (reference-angle)/(2*pi) chooses that multiple. This removes
    representation jumps at +/-pi; it does not smooth real geometric corners.
    Exact half-turn ties follow Python's round convention.
    """
    return angle + 2*math.pi*round((reference-angle)/(2*math.pi))


def prepare_angle(x, y, duration, previous, has_previous, work, result):
    """Populate an existing TangentAngle from local-time x/y polynomials.

    Differentiate positions with respect to local time tau, then normalize
    the derivative arguments with tau=duration*z. Interior roots of the
    y-tangent partition the interval at possible atan2 branch crossings.
    Store one reference angle per piece, choosing equivalent angles near
    the previous reference. A previous segment's end angle supplies the
    initial reference when has_previous is True; otherwise use atan2 at 0.

    The final record stores actual time derivatives, duration and normalized
    branch ends/anchors. duration must be positive and the tangent must have
    passed the optimization checks. work.a/b, boundaries and root frames
    are temporary; all persistent evaluation data is copied into result.
    The angle is evaluated from the given approximate geometry, not from a
    separate fitted alpha polynomial or a more exact external path.
    """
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
    # A zero y-component is a possible crossing of atan2's branch cut.
    # Extra partitions on the positive x-axis are harmless.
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
    """Return the stored tangent angle at a local segment time, in radians.

    Requires a prepared record with positive duration and at least one branch.
    The caller supplies 0<=time<=duration, not the absolute path time tb+time.
    Find the reference branch using z=time/duration, evaluate the stored
    velocity polynomials, then select the equivalent atan2 angle nearest
    the reference. The result can exceed +/-pi. This function reads the
    record without changing its persistent data and does not clamp time.
    """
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
    """Initialize an existing interval to all nonnegative values, [0,+infinity).

    The upper field is reset to 0 only as a placeholder: unbounded=True
    means it must not be interpreted as an actual speed bound. This is the
    neutral starting range before intersecting velocity constraints.
    """
    interval.lower = 0.0
    interval.upper = 0.0
    interval.unbounded = True
    interval.valid = True


def copy_interval(source, result):
    """Copy bounds and state flags into an existing interval record.

    The flags are part of the mathematical value: upper alone cannot tell
    whether the range is bounded, and bounds alone cannot encode emptiness.
    Copying supports identical input/output records and allocates no interval.
    """
    result.lower = source.lower
    result.upper = source.upper
    result.unbounded = source.unbounded
    result.valid = source.valid


def intersect_intervals(interval, candidate):
    """Replace interval by its intersection with candidate, in place.

    For closed ranges the new lower bound is the larger lower bound, and
    the upper bound is the smaller available finite upper bound. An empty
    input makes the result empty. If lower exceeds a finite upper bound,
    mark valid=False; do not widen the range with a tolerance. Equal bounds
    represent a single admissible value. candidate is normally read-only.
    """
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
    """Solve axis_min <= d*V <= axis_max for every d in the supplied range.

    Because V>=0, checking derivative_min and derivative_max covers all
    intermediate derivative values. Start from [0,+infinity) and intersect
    the two constraints. For positive d divide bounds in their given order;
    for negative d reverse them. For exactly zero d, either zero satisfies
    the axis limits and imposes no restriction, or the range is empty.

    Write bounds and flags to result. Tiny nonzero derivatives are not
    rounded to zero because they can impose a finite limit. This routine
    also solves for w=V**2 when called by the acceleration limit function.
    The supplied derivative extrema and axis limits must be ordered.
    """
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
    """Convert acceleration bounds into a nonnegative speed interval.

    With constant parameter speed, acceleration equals d*V**2, where d is
    an extremal second spatial derivative. First solve the same linear
    inequalities for w=V**2>=0, using velocity_limit_from_derivative.
    Then take square roots of the admissible w bounds, since sqrt is
    monotone on nonnegative values. Preserve empty/unbounded state flags.
    The existing result record is overwritten; no temporary interval is made.
    """
    velocity_limit_from_derivative(derivative_min, derivative_max,
                                   axis_min, axis_max, result)
    if not result.valid:
        return
    result.lower = math.sqrt(result.lower)
    if not result.unbounded:
        result.upper = math.sqrt(result.upper)


def apply_axis_limit(poly, order, length, lower, upper, work, interval):
    """Intersect one x/y velocity or acceleration constraint into interval.

    order must be 1 for velocity or 2 for acceleration, with positive length.
    Differentiate the spatial coordinate first, then substitute u=length*z.
    Find extrema on [0,1], convert them into a speed interval using the given
    axis bounds, and intersect that candidate into the caller's interval.
    work.a/b/d, extrema, candidate and root frames are overwritten. The
    source position polynomial stays unchanged and must not alias scratch.
    """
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
    """Store the speed range allowed by all six constraints of one segment.

    Check x/y velocity, x/y acceleration, angular velocity and angular
    acceleration. Each produces an interval for the same nonnegative V;
    their intersection is stored in segment.velocity_interval. Angular
    extrema come from rational derivative formulas, while x/y extrema come
    from derivative polynomials. All limits are the module-level globals;
    angular globals are already in radians per second or second squared.
    A nonpositive segment length is rejected before argument normalization.
    A locally empty range is retained as invalid for the global intersection.
    """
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
    """Copy complete segments between the two offset boundaries into result.

    Search source segment starts plus the final distance boundary for offset
    and total_length-offset. An absolute tolerance of 1e-9 metres handles
    floating-point comparison noise. Boundaries must already exist; this
    function does not cut or re-expand a polynomial inside a segment.

    Subtract the selected origin from each copied sb and from the end
    boundary. Local x/y coefficients stay unchanged because their local
    coordinate origins did not move. source and result must be different
    preallocated PathData records, with a valid source count and ordered
    boundaries. Only geometry/count/length are populated; timed fields are
    not meaningful until calculate_optimized_path builds the timed result.
    """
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
    """Find one maximum constant parameter speed and build its timed path.

    Pass 1 computes each source segment's admissible interval, intersects
    all intervals into result.velocity_interval, and applies the global path
    speed limit. Reject an empty range or one without positive speeds. An
    unbounded range is also rejected: it may admit positive speeds but
    provides no finite maximum to select.

    Pass 2 uses the global upper bound V for every segment. From s=V*t,
    tb=sb/V, duration=length/V, and total_time=total_length/V. Substitute
    u=V*tau into each position polynomial, prepare continuous angle branches,
    and store start angles in radians/degrees for a calculation-free export.
    Copy each local interval so the result retains local versus global limits.

    source and result must differ; work and result are preallocated. This
    function updates source segment intervals but leaves their geometry
    unchanged. result.count is published only after all timed segments are
    built. No variable-speed profile, start/stop ramps, or inter-segment
    smoothness repair is performed. If s is only approximate arc length,
    V is exactly constant in s, not necessarily in true geometric distance.
    """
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
    if result.velocity_interval.unbounded or PATH_V_MAX < result.velocity_interval.upper:
        result.velocity_interval.upper = PATH_V_MAX
    result.velocity_interval.unbounded = False
    if result.velocity_interval.lower > result.velocity_interval.upper:
        result.velocity_interval.valid = False
    interval = result.velocity_interval
    if not interval.valid or (not interval.unbounded and interval.upper <= 0.0):
        raise ValueError("No positive constant path velocity satisfies all constraints.")
    if interval.unbounded or not math.isfinite(interval.upper):
        raise ValueError("The constraints provide no finite upper velocity bound.")
    # One speed must satisfy every segment, so local maxima are never used
    # individually for the time conversion below.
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
