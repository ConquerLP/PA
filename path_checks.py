"""Read-only validation of the actual result time polynomials."""
import math

import path_optimizer as kernel


def evaluate_limits(result):
    definitions = (
        ("X-Geschwindigkeit", "m/s", kernel.VX_MIN, kernel.VX_MAX),
        ("Y-Geschwindigkeit", "m/s", kernel.VY_MIN, kernel.VY_MAX),
        ("X-Beschleunigung", "m/s²", kernel.AX_MIN, kernel.AX_MAX),
        ("Y-Beschleunigung", "m/s²", kernel.AY_MIN, kernel.AY_MAX),
        ("Winkelgeschwindigkeit", "°/s", math.degrees(kernel.ALPHA_V_MIN),
         math.degrees(kernel.ALPHA_V_MAX)),
        ("Winkelbeschleunigung", "°/s²", math.degrees(kernel.ALPHA_A_MIN),
         math.degrees(kernel.ALPHA_A_MAX)),
    )
    ranges = [[math.inf, -math.inf] for _ in definitions]
    geometric = [math.inf, -math.inf]
    work = kernel.Workspace()
    derivative, normalized = kernel.Polynomial(), kernel.Polynomial()
    dx, dy, xx, yy, q = (kernel.Polynomial() for _ in range(5))

    def merge(target, minimum, maximum):
        target[0] = min(target[0], minimum)
        target[1] = max(target[1], maximum)

    for index in range(result.count):
        segment = result.segments[index]
        end = (result.segments[index + 1].tb
               if index + 1 < result.count else result.total_time)
        duration = end - segment.tb
        for row, (poly, order) in enumerate(((segment.x, 1), (segment.y, 1),
                                            (segment.x, 2), (segment.y, 2))):
            kernel.derivative_polynomial(poly, order, derivative)
            kernel.scale_argument(derivative, duration, normalized)
            kernel.polynomial_min_max(normalized, work, work.extrema)
            merge(ranges[row], work.extrema.minimum, work.extrema.maximum)
        # With time polynomials, this routine returns temporal angle derivatives.
        kernel.get_alpha_min_max(segment, duration, work)
        for row, extrema in ((4, work.alpha_first), (5, work.alpha_second)):
            merge(ranges[row], math.degrees(extrema.minimum), math.degrees(extrema.maximum))

        kernel.derivative_polynomial(segment.x, 1, dx)
        kernel.derivative_polynomial(segment.y, 1, dy)
        kernel.multiply_polynomials(dx, dx, xx)
        kernel.multiply_polynomials(dy, dy, yy)
        kernel.combine_polynomials(xx, yy, 1.0, q)
        kernel.scale_argument(q, duration, normalized)
        kernel.polynomial_min_max(normalized, work, work.extrema)
        merge(geometric, math.sqrt(max(0.0, work.extrema.minimum)),
              math.sqrt(max(0.0, work.extrema.maximum)))

    rows = []
    for definition, bounds in zip(definitions, ranges):
        name, unit, lower, upper = definition
        rows.append(_limit_row(name, unit, lower, upper, *bounds))
    rows.append(_limit_row("Parametergeschwindigkeit V", "m/s", 0.0,
                           kernel.PATH_V_MAX, result.velocity, result.velocity))
    rows.append(_limit_row("Geometrische Geschwindigkeit", "m/s", 0.0,
                           kernel.PATH_V_MAX, *geometric))
    return rows, geometric


def _limit_row(name, unit, lower, upper, minimum, maximum):
    finite = math.isfinite(minimum) and math.isfinite(maximum)
    tolerance = 1e-9 * max(1.0, abs(lower), abs(upper))
    passed = finite and minimum >= lower - tolerance and maximum <= upper + tolerance
    utilization = max(maximum / upper if upper > 0 else 0.0,
                      minimum / lower if lower < 0 else 0.0) * 100.0
    return dict(name=name, unit=unit, lower=lower, upper=upper,
                minimum=minimum, maximum=maximum, passed=passed,
                utilization=utilization)


def create_checks_widget(result, acceleration_values):
    from pyqtgraph.Qt import QtGui, QtWidgets

    rows, geometric = evaluate_limits(result)
    widget = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(widget)
    passed = all(row["passed"] for row in rows[:7])
    summary = QtWidgets.QLabel(
        "Optimierer-Grenzwerte: " + ("EINGEHALTEN" if passed else "ÜBERSCHRITTEN")
        + " · Geometrische Geschwindigkeitsgrenze: "
        + ("EINGEHALTEN" if rows[7]["passed"] else "ÜBERSCHRITTEN"))
    summary.setWordWrap(True)
    layout.addWidget(summary)
    explanation = QtWidgets.QLabel(
        "Minima und Maxima aus den Ergebnis-Zeitpolynomen, mit Randwerten und "
        "stationären Stellen innerhalb aller Segmente. Auslastung: 100 % entspricht "
        "dem jeweiligen Grenzwert. Numerische Prüftoleranz: 10⁻⁹ × max(1, |Grenzen|). "
        "Segmentübergänge werden nicht auf Sprünge geprüft."
        "<br>Der Optimierer begrenzt V als Parametergeschwindigkeit. Der zusätzliche "
        "geometrische Check vergleicht |dp/dt| mit derselben Obergrenze; "
        "eine Überschreitung wird durch die aktuelle Optimierung nicht verhindert.")
    explanation.setWordWrap(True)
    layout.addWidget(explanation)
    table = QtWidgets.QTableWidget(len(rows), 7)
    table.setHorizontalHeaderLabels(["Grösse", "Einheit", "Zulässiger Bereich",
                                     "Minimum", "Maximum", "Auslastung", "Check"])
    table.setEditTriggers(QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers)
    table.verticalHeader().setVisible(False)
    for index, row in enumerate(rows):
        cells = [row["name"], row["unit"], f'{row["lower"]:.6g} … {row["upper"]:.6g}',
                 f'{row["minimum"]:.6g}', f'{row["maximum"]:.6g}',
                 f'{row["utilization"]:.3f} %',
                 "Eingehalten" if row["passed"] else "Überschritten"]
        for column, text in enumerate(cells):
            item = QtWidgets.QTableWidgetItem(text)
            if column == 6:
                item.setForeground(QtGui.QColor("#238636" if row["passed"] else "#d73a49"))
            table.setItem(index, column, item)
    table.horizontalHeader().setSectionResizeMode(QtWidgets.QHeaderView.ResizeMode.ResizeToContents)
    table.horizontalHeader().setStretchLastSection(True)
    layout.addWidget(table, stretch=1)
    finite_accelerations = [a for a in acceleration_values if math.isfinite(a)]
    if result.velocity > 0.0:
        deviation = (f"{(geometric[0] / result.velocity - 1) * 100:+.3f} % bis "
                     f"{(geometric[1] / result.velocity - 1) * 100:+.3f} %")
    else:
        deviation = "nicht definiert (V = 0)"
    acceleration = (f"{min(finite_accelerations):+.6g} bis {max(finite_accelerations):+.6g} m/s²"
                    if finite_accelerations else "nicht definiert")
    deviations = QtWidgets.QLabel(
        f"<b>Geometrische Geschwindigkeit:</b> Abweichung zu V = {result.velocity:.6g} m/s: "
        f"{deviation}.<br><b>Tangentialbeschleunigung:</b> {acceleration} "
        "(Plot-Abtastwerte). Prozentuale Abweichung vom Parameter-Sollwert 0 m/s² "
        "ist nicht definiert. Für diese Grösse ist kein eigener Grenzwert hinterlegt; "
        "die X-/Y-Beschleunigungen werden oben separat geprüft.")
    deviations.setWordWrap(True)
    layout.addWidget(deviations)
    widget._table = table
    return widget
