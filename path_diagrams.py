import math
import sys

import numpy as np
import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from path_optimizer import (Polynomial, derivative_polynomial,
                            polynomial_value, angle_value, Workspace,
                            prepare_tangent, angle_derivatives,
                            VX_MIN, VX_MAX, VY_MIN, VY_MAX,
                            AX_MIN, AX_MAX, AY_MIN, AY_MAX,
                            ALPHA_V_MIN, ALPHA_V_MAX, ALPHA_A_MIN, ALPHA_A_MAX,
                            PATH_V_MAX)

# Display sampling only; analytic derivatives and optimizer limits are unchanged.
PLOT_SAMPLES = 401
WINDOW_MIN_WIDTH = 1280
WINDOW_MIN_HEIGHT = 720
PLOT_MIN_HEIGHT = 96
SCROLL_MARGIN_WIDTH = 48


class _PlotScrollArea(QtWidgets.QScrollArea):
    """Size each expanded panel to half the viewport, regardless of plot count."""

    def __init__(self):
        super().__init__()
        self.plot_panels = []
        self.viewport().installEventFilter(self)

    def eventFilter(self, watched, event):
        if (watched is self.viewport()
                and event.type() == QtCore.QEvent.Type.Resize):
            self.update_plot_heights()
        return super().eventFilter(watched, event)

    def update_plot_heights(self):
        content_layout = self.widget().layout()
        margins = content_layout.contentsMargins()
        column = content_layout.itemAt(0).layout()
        panel_height = (self.viewport().height() - margins.top()
                        - margins.bottom() - column.spacing()) // 2
        panel_width = max(1, (self.viewport().width() - margins.left()
                             - margins.right() - content_layout.spacing()) // 2)
        if not self.plot_panels:
            return
        # Reserve the same header and description space for every plot.
        header_height = max(panel._toggle_button.sizeHint().height()
                            for panel in self.plot_panels)
        # Measure text independently of the label's previous fixed height.
        # QLabel.heightForWidth can retain that height as a minimum on resize.
        description_height = max(
            panel._description.fontMetrics().boundingRect(
                QtCore.QRect(0, 0, panel_width, 10000),
                QtCore.Qt.TextFlag.TextWordWrap,
                panel._description.text(),
            ).height() + 2 for panel in self.plot_panels
        )
        for panel in self.plot_panels:
            panel._description.setFixedHeight(description_height)
            panel._graphics.setFixedHeight(max(
                PLOT_MIN_HEIGHT,
                panel_height - header_height - description_height
                - 2 * panel.layout().spacing(),
            ))


def _add_plot_panel(column, title, description):
    """Add a collapsible plot that shares the available space in its column."""
    panel = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(panel)
    layout.setContentsMargins(0, 0, 0, 0)
    layout.setSpacing(4)
    button = QtWidgets.QToolButton()
    button.setText(title)
    button.setCheckable(True)
    button.setChecked(True)
    button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setArrowType(QtCore.Qt.ArrowType.DownArrow)
    button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                         QtWidgets.QSizePolicy.Policy.Fixed)
    header_layout = QtWidgets.QHBoxLayout()
    header_layout.setContentsMargins(0, 0, 0, 0)
    header_layout.setSpacing(8)
    header_layout.addWidget(button, stretch=1)
    difference_label = QtWidgets.QLabel("Δ (Max − Min): —")
    difference_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignRight
                                  | QtCore.Qt.AlignmentFlag.AlignVCenter)
    difference_label.setToolTip("Differenz der sichtbaren Y-Extremwerte; aktualisiert beim Zoomen und Verschieben.")
    header_layout.addWidget(difference_label)
    layout.addLayout(header_layout)

    description_label = QtWidgets.QLabel(description)
    description_label.setTextFormat(QtCore.Qt.TextFormat.PlainText)
    description_label.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop
                                    | QtCore.Qt.AlignmentFlag.AlignLeft)
    description_label.setWordWrap(True)
    description_label.setSizePolicy(QtWidgets.QSizePolicy.Policy.Ignored,
                                     QtWidgets.QSizePolicy.Policy.Fixed)
    description_label.setToolTip(description)
    layout.addWidget(description_label)

    graphics = pg.GraphicsLayoutWidget()
    graphics.setMinimumSize(0, PLOT_MIN_HEIGHT)
    graphics.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                           QtWidgets.QSizePolicy.Policy.Expanding)
    plot = graphics.addPlot()
    plot._difference_label = difference_label
    layout.addWidget(graphics, stretch=1)

    def toggle(expanded):
        graphics.setVisible(expanded)
        description_label.setVisible(expanded)
        difference_label.setVisible(expanded)
        button.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded
                            else QtCore.Qt.ArrowType.RightArrow)

    button.toggled.connect(toggle)
    panel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                        QtWidgets.QSizePolicy.Policy.Fixed)
    column.addWidget(panel)
    panel._toggle_button = button
    panel._graphics = graphics
    panel._description = description_label
    panel._difference_label = difference_label
    return panel, plot


def _segment_values(segment, start, end):
    duration = end - start
    times = [0.0] * PLOT_SAMPLES
    x_values = [0.0] * PLOT_SAMPLES
    y_values = [0.0] * PLOT_SAMPLES
    alpha_values = [0.0] * PLOT_SAMPLES
    for index in range(PLOT_SAMPLES):
        time = duration * index / (PLOT_SAMPLES - 1)
        times[index] = start + time
        x_values[index] = polynomial_value(segment.x, time)
        y_values[index] = polynomial_value(segment.y, time)
        alpha_values[index] = math.degrees(angle_value(segment.alpha, time))
    return times, x_values, y_values, alpha_values


def _configure_plot(plot, title, left_label, bottom_label):
    plot.setTitle(title)
    plot.setLabel("left", left_label)
    plot.setLabel("bottom", bottom_label)
    plot.showGrid(x=True, y=True, alpha=0.3)
    plot.getViewBox().setMouseEnabled(x=True, y=True)


def _segment_derivative_values(segment, start, end, work):
    """Evaluate analytic axis and angle derivatives of the time polynomials."""
    duration = end - start
    polynomials = [Polynomial() for _ in range(4)]
    for destination, (source, order) in zip(
            polynomials, ((segment.x, 1), (segment.y, 1),
                          (segment.x, 2), (segment.y, 2))):
        derivative_polynomial(source, order, destination)
    prepare_tangent(segment, duration, work)
    times = []
    values = [[] for _ in range(6)]
    for index in range(PLOT_SAMPLES):
        z = index / (PLOT_SAMPLES - 1)
        time = duration * z
        times.append(start + time)
        for target, polynomial in zip(values[:4], polynomials):
            target.append(polynomial_value(polynomial, time))
        angle_derivatives(z, work)
        values[4].append(math.degrees(work.first_value / duration))
        values[5].append(math.degrees(work.second_value / duration**2))
    return times, values


def _add_limit_lines(plot, lower, upper, unit):
    for name, value in (("Untergrenze", lower), ("Obergrenze", upper)):
        line = pg.InfiniteLine(
            pos=value, angle=0, movable=False,
            pen=pg.mkPen("#c43c39", width=1.5, style=QtCore.Qt.PenStyle.DashLine),
            label=f"{name}: {value:.6g} {unit}",
            labelOpts={"position": 0.5, "color": "#c43c39",
                       "fill": "w", "movable": False},
        )
        plot.addItem(line)


def _segment_motion_values(segment, start, end, initial_distance):
    """Geometric arc length and its derivatives from local time polynomials.

    Integrate speed with Simpson's rule on each display interval. Derivatives
    are analytic inside each segment; no impulses at segment joins are modeled.
    """
    dx, dy, ddx, ddy = (Polynomial() for _ in range(4))
    derivative_polynomial(segment.x, 1, dx)
    derivative_polynomial(segment.y, 1, dy)
    derivative_polynomial(segment.x, 2, ddx)
    derivative_polynomial(segment.y, 2, ddy)

    def speed_at(time):
        return math.hypot(polynomial_value(dx, time),
                          polynomial_value(dy, time))

    duration = end - start
    times, distances, speeds, accelerations = [], [], [], []
    distance = initial_distance
    previous_time = 0.0
    for index in range(PLOT_SAMPLES):
        time = duration * index / (PLOT_SAMPLES - 1)
        vx, vy = polynomial_value(dx, time), polynomial_value(dy, time)
        speed = math.hypot(vx, vy)
        if index:
            midpoint_speed = speed_at((previous_time + time) / 2.0)
            distance += ((time - previous_time) / 6.0
                         * (speeds[-1] + 4.0 * midpoint_speed + speed))
        ax, ay = polynomial_value(ddx, time), polynomial_value(ddy, time)
        # At zero speed the derivative of the norm may be undefined.
        acceleration = (vx * ax + vy * ay) / speed if speed > 0.0 else math.nan
        times.append(start + time)
        distances.append(distance)
        speeds.append(speed)
        accelerations.append(acceleration)
        previous_time = time
    return times, distances, speeds, accelerations


def _add_crosshairs(window, plots, coordinate_label):
    vertical_lines = [None] * len(plots)
    horizontal_lines = [None] * len(plots)
    for index in range(len(plots)):
        plot = plots[index]
        vertical = pg.InfiniteLine(angle=90, movable=False,
                                   pen=pg.mkPen("#707070", width=1))
        horizontal = pg.InfiniteLine(angle=0, movable=False,
                                     pen=pg.mkPen("#707070", width=1))
        vertical.setVisible(False)
        horizontal.setVisible(False)
        plot.addItem(vertical, ignoreBounds=True)
        plot.addItem(horizontal, ignoreBounds=True)
        vertical_lines[index] = vertical
        horizontal_lines[index] = horizontal

    def update_crosshairs(event, source_plot):
        scene_position = event[0]
        active_plot = None
        active_position = None
        for index in range(len(plots)):
            plot = plots[index]
            vertical = vertical_lines[index]
            horizontal = horizontal_lines[index]
            visible = (plot is source_plot and
                       plot.getViewBox().sceneBoundingRect().contains(scene_position))
            vertical.setVisible(visible)
            horizontal.setVisible(visible)
            if visible:
                position = plot.getViewBox().mapSceneToView(scene_position)
                vertical.setPos(position.x())
                horizontal.setPos(position.y())
                active_plot = plot
                active_position = position

        if active_plot is None:
            coordinate_label.setText("")
            return

        coordinate_label.setText(
            f"{active_plot.titleLabel.text}    x: {active_position.x():.6g}    "
            f"y: {active_position.y():.6g}"
        )

    # Each panel has its own scene and therefore its own mouse coordinates.
    window._mouse_proxies = [
        pg.SignalProxy(plot.scene().sigMouseMoved, rateLimit=60,
                       slot=lambda event, source=plot: update_crosshairs(event, source))
        for plot in plots
    ]


def _visible_curve_points(curves, bounds):
    """Clip displayed polylines to the viewport, including edge intersections."""
    (xmin, xmax), (ymin, ymax) = bounds
    points = []
    for curve in curves:
        x, y = curve.getData()
        if x is None or y is None:
            continue
        x, y = np.asarray(x), np.asarray(y)
        inside = (np.isfinite(x) & np.isfinite(y) & (x >= xmin)
                  & (x <= xmax) & (y >= ymin) & (y <= ymax))
        points.extend(zip(x[inside], y[inside]))
        # Visible extrema may fall between sample points at the viewport edges.
        for axis, edges in ((x, (xmin, xmax)), (y, (ymin, ymax))):
            delta = np.diff(axis)
            finite = (np.isfinite(x[:-1]) & np.isfinite(x[1:])
                      & np.isfinite(y[:-1]) & np.isfinite(y[1:]) & (delta != 0))
            for edge in edges:
                fraction = np.full(delta.shape, np.nan)
                np.divide(edge - axis[:-1], delta, out=fraction, where=finite)
                crossing = finite & (fraction >= 0) & (fraction <= 1)
                indices = np.flatnonzero(crossing)
                px = x[indices] + fraction[indices] * np.diff(x)[indices]
                py = y[indices] + fraction[indices] * np.diff(y)[indices]
                visible = ((px >= xmin - 1e-12) & (px <= xmax + 1e-12)
                           & (py >= ymin - 1e-12) & (py <= ymax + 1e-12))
                points.extend(zip(px[visible], py[visible]))
    return points


def _add_visible_extrema(window, plots):
    """Mark min/max y of the visible rendered curves; never affect auto-ranging."""
    window._extrema_callbacks = []
    window._extrema_items = []
    for plot in plots:
        curves = tuple(plot.listDataItems())
        difference_label = plot._difference_label
        axis_text = plot.getAxis("left").labelText
        unit = axis_text.rsplit("[", 1)[-1].rstrip("]") if "[" in axis_text else ""
        marker = pg.ScatterPlotItem(size=10, pen=pg.mkPen("w", width=1))
        minimum_label = pg.TextItem(color="#1565c0", anchor=(0, 1), fill="#ffffffdd")
        maximum_label = pg.TextItem(color="#b33a00", anchor=(1, 0), fill="#ffffffdd")
        for item in (marker, minimum_label, maximum_label):
            plot.addItem(item, ignoreBounds=True)

        def update(*args, current_plot=plot, data=curves, dots=marker,
                   low_label=minimum_label, high_label=maximum_label,
                   difference=difference_label, difference_unit=unit):
            points = _visible_curve_points(data, current_plot.getViewBox().viewRange())
            if not points:
                dots.clear()
                low_label.hide()
                high_label.hide()
                difference.setText("Δ (Max − Min): —")
                return
            low = min(points, key=lambda point: point[1])
            high = max(points, key=lambda point: point[1])
            difference.setText(f"Δ (Max − Min): {high[1] - low[1]:.6g} {difference_unit}".rstrip())
            view_box = current_plot.getViewBox()

            def place_label(label, point, minimum):
                # Use screen pixels so the separation survives zoom and resize.
                bounds = view_box.viewRange()
                left_half = point[0] <= (bounds[0][0] + bounds[0][1]) / 2
                label.setAnchor((0 if left_half else 1, 1 if minimum else 0))
                scene_point = view_box.mapViewToScene(QtCore.QPointF(*point))
                scene_point += QtCore.QPointF(16 if left_half else -16,
                                             -24 if minimum else 24)
                label.setPos(view_box.mapSceneToView(scene_point))

            equal = low[1] == high[1]
            dots.setData([dict(pos=low, brush="#1565c0")]
                         if equal else [dict(pos=low, brush="#1565c0"),
                                        dict(pos=high, brush="#b33a00")])
            low_label.setText(f"{'Min = Max' if equal else 'Min'}: {low[1]:.6g}\nx: {low[0]:.6g}")
            place_label(low_label, low, minimum=True)
            low_label.show()
            high_label.setVisible(not equal)
            if not equal:
                high_label.setText(f"Max: {high[1]:.6g}\nx: {high[0]:.6g}")
                place_label(high_label, high, minimum=False)

        plot.getViewBox().sigRangeChanged.connect(update)
        plot.getViewBox().sigResized.connect(update)
        update()
        window._extrema_callbacks.append(update)
        window._extrema_items.append((marker, minimum_label, maximum_label))


def create_diagrams(result, total_length, inputfile=""):
    pg.setConfigOptions(antialias=True, background="w", foreground="k")

    window = QtWidgets.QMainWindow()
    filename = str(inputfile).replace("\\", "/").rsplit("/", 1)[-1]
    window.setWindowTitle(filename or "Optimized path")
    window.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)
    window.resize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

    central_widget = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(central_widget)
    plots_widget = QtWidgets.QWidget()
    plots_layout = QtWidgets.QVBoxLayout(plots_widget)
    plots_layout.setContentsMargins(0, 0, 0, 0)

    scroll_area = _PlotScrollArea()
    scroll_area.setWidgetResizable(True)
    content = QtWidgets.QWidget()
    columns_layout = QtWidgets.QHBoxLayout(content)
    columns_layout.setContentsMargins(SCROLL_MARGIN_WIDTH, 9,
                                      SCROLL_MARGIN_WIDTH, 9)
    columns_layout.setSpacing(SCROLL_MARGIN_WIDTH)
    columns = []
    for index in range(2):
        column = QtWidgets.QVBoxLayout()
        column.setSpacing(8)
        column.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        columns_layout.addLayout(column, stretch=1)
        columns.append(column)
    columns_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    scroll_area.setWidget(content)
    tabs = QtWidgets.QTabWidget()
    plots_layout.addWidget(scroll_area, stretch=1)
    tabs.addTab(plots_widget, "Plots")
    layout.addWidget(tabs, stretch=1)
    window._tabs = tabs
    window._scroll_area = scroll_area

    coordinate_label = QtWidgets.QLabel("")
    coordinate_label.setMinimumHeight(22)
    plots_layout.addWidget(coordinate_label)
    window.setCentralWidget(central_widget)

    # Extend this list to add panels later; the layout always uses two columns.
    plot_definitions = (
        ("x(t)", "x [m]", "time [s]",
         "X-Position aus den Ergebnis-Zeitpolynomen."),
        ("y(t)", "y [m]", "time [s]",
         "Y-Position aus den Ergebnis-Zeitpolynomen."),
        ("p(t) = (x(t), y(t))", "y [m]", "x [m]",
         "Geometrie der geglätteten Eingangsbahn."),
        ("alpha(t)", "alpha [deg]", "time [s]",
         "Richtung der Bahntangente mit kontinuierlich fortgesetztem Winkel."),
        ("s_geom(t): Geometrische Strecke", "s_geom [m]", "time [s]",
         "Zurückgelegte Kurvenlänge ab Schweissbeginn, numerisch integriert."),
        ("s_geom'(t): Bahngeschwindigkeit", "ds_geom/dt [m/s]", "time [s]",
         "Tatsächlicher Geschwindigkeitsbetrag; kann trotz konstantem Bahnparameter-V schwanken."),
        ("s_geom''(t): Tangentialbeschleunigung", "d²s_geom/dt² [m/s²]", "time [s]",
         "Änderung des Geschwindigkeitsbetrags, ohne Normalbeschleunigung durch Bahnkrümmung."),
        ("x'(t): X-Geschwindigkeit", "dx/dt [m/s]", "time [s]",
         "X-Geschwindigkeit aus den Zeitpolynomen; gestrichelt: zulässige Grenzen."),
        ("y'(t): Y-Geschwindigkeit", "dy/dt [m/s]", "time [s]",
         "Y-Geschwindigkeit aus den Zeitpolynomen; gestrichelt: zulässige Grenzen."),
        ("x''(t): X-Beschleunigung", "d²x/dt² [m/s²]", "time [s]",
         "X-Beschleunigung aus den Zeitpolynomen; gestrichelt: zulässige Grenzen."),
        ("y''(t): Y-Beschleunigung", "d²y/dt² [m/s²]", "time [s]",
         "Y-Beschleunigung aus den Zeitpolynomen; gestrichelt: zulässige Grenzen."),
        ("alpha'(t): Winkelgeschwindigkeit", "dα/dt [°/s]", "time [s]",
         "Änderung der Tangentenrichtung aus den Zeitpolynomen; gestrichelt: zulässige Grenzen."),
        ("alpha''(t): Winkelbeschleunigung", "d²α/dt² [°/s²]", "time [s]",
         "Änderung der Winkelgeschwindigkeit aus den Zeitpolynomen; gestrichelt: zulässige Grenzen."),
    )
    plots = []
    window._plot_panels = []
    # Indices in plot_definitions, ordered independently in each column.
    column_order = ((0, 7, 9, 3, 11, 12), (1, 8, 10, 2, 4, 5, 6))
    for index, (title, left_label, bottom_label, description) in enumerate(plot_definitions):
        column_index = 0 if index in column_order[0] else 1
        panel, plot = _add_plot_panel(columns[column_index], title, description)
        _configure_plot(plot, title, left_label, bottom_label)
        window._plot_panels.append(panel)
        plots.append(plot)

    for column, order in zip(columns, column_order):
        for index in order:
            column.removeWidget(window._plot_panels[index])
        for index in order:
            column.addWidget(window._plot_panels[index])

    scroll_area.plot_panels = window._plot_panels
    scroll_area.update_plot_heights()

    toggle_all_button = QtWidgets.QPushButton("Alle einklappen")

    def update_toggle_all_button():
        any_expanded = any(panel._toggle_button.isChecked()
                           for panel in window._plot_panels)
        toggle_all_button.setText("Alle einklappen" if any_expanded
                                  else "Alle ausklappen")

    def toggle_all():
        expand = not any(panel._toggle_button.isChecked()
                         for panel in window._plot_panels)
        for panel in window._plot_panels:
            panel._toggle_button.setChecked(expand)

    toggle_all_button.clicked.connect(toggle_all)
    for panel in window._plot_panels:
        panel._toggle_button.toggled.connect(update_toggle_all_button)
    plots_layout.insertWidget(0, toggle_all_button)
    window._toggle_all_button = toggle_all_button

    (x_plot, y_plot, position_plot, alpha_plot,
     distance_plot, velocity_plot, acceleration_plot) = plots[:7]
    derivative_plots = plots[7:]
    derivative_limits = (
        (VX_MIN, VX_MAX, "m/s"), (VY_MIN, VY_MAX, "m/s"),
        (AX_MIN, AX_MAX, "m/s²"), (AY_MIN, AY_MAX, "m/s²"),
        (math.degrees(ALPHA_V_MIN), math.degrees(ALPHA_V_MAX), "°/s"),
        (math.degrees(ALPHA_A_MIN), math.degrees(ALPHA_A_MAX), "°/s²"),
    )
    for plot, (lower, upper, unit) in zip(derivative_plots, derivative_limits):
        _add_limit_lines(plot, lower, upper, unit)
    position_plot.getViewBox().setAspectLocked(True)

    pens = {
        "x": pg.mkPen("#1f77b4", width=2),
        "y": pg.mkPen("#d97800", width=2),
        "position": pg.mkPen("#25823b", width=2),
        "alpha": pg.mkPen("#7b3fa1", width=2),
    }
    distance = 0.0
    derivative_work = Workspace()
    for index in range(result.count):
        segment = result.segments[index]
        end = (result.segments[index + 1].tb
               if index + 1 < result.count else result.total_time)
        values = _segment_values(
            segment, segment.tb, end
        )
        x_plot.plot(values[0], values[1], pen=pens["x"])
        y_plot.plot(values[0], values[2], pen=pens["y"])
        position_plot.plot(values[1], values[2], pen=pens["position"])
        alpha_plot.plot(values[0], values[3], pen=pens["alpha"])
        motion = _segment_motion_values(segment, segment.tb, end, distance)
        distance = motion[1][-1]
        distance_plot.plot(motion[0], motion[1], pen=pens["position"])
        velocity_plot.plot(motion[0], motion[2], pen=pens["x"])
        acceleration_plot.plot(motion[0], motion[3], pen=pens["y"])
        derivative_times, derivative_values = _segment_derivative_values(
            segment, segment.tb, end, derivative_work)
        colors = ("x", "y", "x", "y", "alpha", "alpha")
        for plot, samples, color in zip(derivative_plots, derivative_values, colors):
            plot.plot(derivative_times, samples, pen=pens[color])

    for plot in plots:
        if plot is not position_plot:
            plot.setXRange(0.0, result.total_time, padding=0.0)
    _add_crosshairs(window, plots, coordinate_label)
    _add_visible_extrema(window, plots)
    summary_widget = QtWidgets.QWidget()
    summary_layout = QtWidgets.QVBoxLayout(summary_widget)
    summary_layout.setContentsMargins(24, 24, 24, 24)
    summary_form = QtWidgets.QFormLayout()
    summary_form.setVerticalSpacing(16)
    summary_values = (
        ("Benötigte Zeit", f"{result.total_time:.3f} s"),
        ("Maximale Geschwindigkeit", f"{result.velocity:.3f} m/s"),
        ("Vorschub", f"{result.velocity * 1000.0 * 60.0:.3f} mm/min"),
        ("Gesamtlänge", f"{total_length:.3f} m"),
    )
    for name, value in summary_values:
        value_label = QtWidgets.QLabel(value)
        value_label.setTextInteractionFlags(QtCore.Qt.TextInteractionFlag.TextSelectableByMouse)
        summary_form.addRow(name + ":", value_label)
    summary_layout.addLayout(summary_form)
    limits_group = QtWidgets.QGroupBox("Eingestellte Grenzwerte")
    limits_form = QtWidgets.QFormLayout(limits_group)
    limits_form.setVerticalSpacing(12)
    limits_form.addRow("Maximale Parametergeschwindigkeit:",
                       QtWidgets.QLabel(f"{PATH_V_MAX:.6g} m/s"))
    limit_names = ("X-Geschwindigkeit", "Y-Geschwindigkeit",
                   "X-Beschleunigung", "Y-Beschleunigung",
                   "Winkelgeschwindigkeit", "Winkelbeschleunigung")
    for name, (lower, upper, unit) in zip(limit_names, derivative_limits):
        limits_form.addRow(name + ":",
                           QtWidgets.QLabel(f"{lower:.6g} bis {upper:.6g} {unit}"))
    summary_layout.addWidget(limits_group)
    summary_layout.addStretch()
    tabs.addTab(summary_widget, "Ergebnis")
    window._summary_widget = summary_widget
    return window


def show_diagrams(result, total_length, inputfile=""):
    app = pg.mkQApp("Path optimizer")
    window = create_diagrams(result, total_length, inputfile)
    window.show()
    exec_app = app.exec if hasattr(app, "exec") else app.exec_
    sys.exit(exec_app())
