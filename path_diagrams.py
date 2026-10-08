import math
import sys

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from path_optimizer import (Polynomial, derivative_polynomial,
                            polynomial_value, angle_value)
from path_checks import create_checks_widget

PLOT_SAMPLES = 81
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
        for panel in self.plot_panels:
            header_height = panel._toggle_button.sizeHint().height()
            description_height = panel._description.heightForWidth(panel_width)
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
    button = QtWidgets.QToolButton()
    button.setText(title)
    button.setCheckable(True)
    button.setChecked(True)
    button.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
    button.setArrowType(QtCore.Qt.ArrowType.DownArrow)
    button.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                         QtWidgets.QSizePolicy.Policy.Fixed)
    layout.addWidget(button)

    description_label = QtWidgets.QLabel(description)
    description_label.setTextFormat(QtCore.Qt.TextFormat.RichText)
    description_label.setWordWrap(True)
    description_label.setToolTip(description)
    layout.addWidget(description_label)

    graphics = pg.GraphicsLayoutWidget()
    graphics.setMinimumSize(0, PLOT_MIN_HEIGHT)
    graphics.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                           QtWidgets.QSizePolicy.Policy.Expanding)
    plot = graphics.addPlot()
    layout.addWidget(graphics, stretch=1)

    def toggle(expanded):
        graphics.setVisible(expanded)
        description_label.setVisible(expanded)
        button.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded
                            else QtCore.Qt.ArrowType.RightArrow)

    button.toggled.connect(toggle)
    panel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                        QtWidgets.QSizePolicy.Policy.Fixed)
    column.addWidget(panel)
    panel._toggle_button = button
    panel._graphics = graphics
    panel._description = description_label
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


def create_diagrams(result, total_length, inputfile=""):
    pg.setConfigOptions(antialias=True, background="w", foreground="k")

    window = QtWidgets.QMainWindow()
    filename = str(inputfile).replace("\\", "/").rsplit("/", 1)[-1]
    window.setWindowTitle(filename or "Optimized path")
    window.setMinimumSize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)
    window.resize(WINDOW_MIN_WIDTH, WINDOW_MIN_HEIGHT)

    central_widget = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(central_widget)
    information = QtWidgets.QLabel(
        f"Total time: {result.total_time:.3f} s    "
        f"Max velocity: {result.velocity:.3f} m/s    "
        f"Feed: {result.velocity * 1000.0 * 60.0:.3f} mm/min    "
        f"Total length: {total_length:.3f} m"
    )
    alignment = (QtCore.Qt.AlignmentFlag.AlignCenter
                 if hasattr(QtCore.Qt, "AlignmentFlag")
                 else QtCore.Qt.AlignCenter)
    information.setAlignment(alignment)
    layout.addWidget(information)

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
        column.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        columns_layout.addLayout(column, stretch=1)
        columns.append(column)
    columns_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    scroll_area.setWidget(content)
    tabs = QtWidgets.QTabWidget()
    tabs.addTab(scroll_area, "Plots")
    layout.addWidget(tabs, stretch=1)
    window._tabs = tabs
    window._scroll_area = scroll_area

    coordinate_label = QtWidgets.QLabel("")
    coordinate_label.setMinimumHeight(22)
    layout.addWidget(coordinate_label)
    window.setCentralWidget(central_widget)

    # Extend this list to add panels later; the layout always uses two columns.
    plot_definitions = (
        ("x(t)", "x [m]", "time [s]",
         "<span style='font-family: Cambria, serif; font-size: 13pt'>"
         "<i>x</i><sub>i</sub>(τ) = a<sub>x,i</sub> + b<sub>x,i</sub>τ + "
         "c<sub>x,i</sub>τ<sup>2</sup> + d<sub>x,i</sub>τ<sup>3</sup></span><br>"
         "X-Position; lokale Segmentzeit τ = t − t<sub>b,i</sub>."),
        ("y(t)", "y [m]", "time [s]",
         "<span style='font-family: Cambria, serif; font-size: 13pt'>"
         "<i>y</i><sub>i</sub>(τ) = a<sub>y,i</sub> + b<sub>y,i</sub>τ + "
         "c<sub>y,i</sub>τ<sup>2</sup> + d<sub>y,i</sub>τ<sup>3</sup></span><br>"
         "Y-Position; lokale Segmentzeit τ = t − t<sub>b,i</sub>."),
        ("p(t) = (x(t), y(t))", "y [m]", "x [m]",
         "<span style='font-family: Cambria, serif; font-size: 13pt'>"
         "<b>p</b>(t) = (x(t), y(t))</span><br>Geometrie der geglätteten Eingangsbahn."),
        ("alpha(t)", "alpha [deg]", "time [s]",
         "<span style='font-family: Cambria, serif; font-size: 13pt'>"
         "α(t) = atan2(ẏ(t), ẋ(t))</span><br>"
         "Tangentenwinkel; Winkelzweige werden kontinuierlich fortgesetzt."),
        ("s_geom(t): Geometrische Strecke", "s_geom [m]", "time [s]",
         "<span style='font-family: Cambria, serif; font-size: 13pt'>"
         "<i>s</i><sub>geom</sub>(t) = ∫<sub>0</sub><sup>t</sup> ‖<b>ṗ</b>(τ)‖ dτ"
         "</span><br>Kurvenlänge, numerisch integriert. "
         "Bahnparameter: <i>s</i><sub>param</sub>(t) = Vt."),
        ("s_geom'(t): Bahngeschwindigkeit", "ds_geom/dt [m/s]", "time [s]",
         "<span style='font-family: Cambria, serif; font-size: 13pt'>"
         "<i>ṡ</i><sub>geom</sub>(t) = ‖<b>ṗ</b>(t)‖ = "
         "√<span style='text-decoration: overline'>ẋ(t)<sup>2</sup> + ẏ(t)<sup>2</sup></span>"
         "</span><br>Kann bei näherungsweiser Bogenlängenparametrisierung trotz konstantem V schwanken."),
        ("s_geom''(t): Tangentialbeschleunigung", "d²s_geom/dt² [m/s²]", "time [s]",
         "<table cellspacing='0' cellpadding='0' style='font-family: Cambria, serif; font-size: 13pt'>"
         "<tr><td rowspan='2'><i>s̈</i><sub>geom</sub>(t) = &nbsp;</td>"
         "<td align='center'>ẋ(t)ẍ(t) + ẏ(t)ÿ(t)<hr></td></tr>"
         "<tr><td align='center'>‖<b>ṗ</b>(t)‖</td></tr></table>"
         "Änderung des Geschwindigkeitsbetrags; ohne Normalbeschleunigung."),
    )
    plots = []
    window._plot_panels = []
    for index, (title, left_label, bottom_label, description) in enumerate(plot_definitions):
        panel, plot = _add_plot_panel(columns[index % 2], title, description)
        _configure_plot(plot, title, left_label, bottom_label)
        window._plot_panels.append(panel)
        plots.append(plot)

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
    layout.insertWidget(1, toggle_all_button)
    window._toggle_all_button = toggle_all_button

    (x_plot, y_plot, position_plot, alpha_plot,
     distance_plot, velocity_plot, acceleration_plot) = plots
    position_plot.getViewBox().setAspectLocked(True)

    pens = {
        "x": pg.mkPen("#1f77b4", width=2),
        "y": pg.mkPen("#d97800", width=2),
        "position": pg.mkPen("#25823b", width=2),
        "alpha": pg.mkPen("#7b3fa1", width=2),
    }
    distance = 0.0
    acceleration_values = []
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
        acceleration_values.extend(motion[3])
        distance_plot.plot(motion[0], motion[1], pen=pens["position"])
        velocity_plot.plot(motion[0], motion[2], pen=pens["x"])
        acceleration_plot.plot(motion[0], motion[3], pen=pens["y"])

    for plot in (x_plot, y_plot, alpha_plot,
                 distance_plot, velocity_plot, acceleration_plot):
        plot.setXRange(0.0, result.total_time, padding=0.0)
    _add_crosshairs(window, plots, coordinate_label)
    checks_widget = create_checks_widget(result, acceleration_values)
    tabs.addTab(checks_widget, "Grenzwerte und Abweichungen")
    window._checks_widget = checks_widget
    return window


def show_diagrams(result, total_length, inputfile=""):
    app = pg.mkQApp("Path optimizer")
    window = create_diagrams(result, total_length, inputfile)
    window.show()
    exec_app = app.exec if hasattr(app, "exec") else app.exec_
    sys.exit(exec_app())
