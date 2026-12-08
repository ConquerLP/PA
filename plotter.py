from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.polynomial import Polynomial
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree

from roboMath2 import remove_offset

class PlotPanel(QtWidgets.QWidget):
    def __init__(self, title, horizontal, vertical, readout, y_unit=""):
        super().__init__()
        self.readout = readout
        self.y_unit = y_unit
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(4)

        self.toggle = QtWidgets.QToolButton()
        self.toggle.setText(title)
        self.toggle.setToolButtonStyle(QtCore.Qt.ToolButtonStyle.ToolButtonTextBesideIcon)
        self.toggle.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                                  QtWidgets.QSizePolicy.Policy.Fixed)
        self.toggle.setMinimumHeight(32)
        self.toggle.setCheckable(True)
        self.toggle.setChecked(True)
        self.toggle.setArrowType(QtCore.Qt.ArrowType.DownArrow)
        layout.addWidget(self.toggle)

        self.plot = pg.PlotWidget(background="w")

        self.plot.setRenderHint(
            QtGui.QPainter.RenderHint.TextAntialiasing, True
        )

        self.plot.setFixedHeight(400)
        plot_item = self.plot.getPlotItem()
        plot_item.layout.setContentsMargins(18, 10, 24, 14)
        plot_item.hideButtons()
        self.plot.getViewBox().setBorder(pg.mkPen("#454545"))
        self.plot.setTitle(title, color="#202020", size="15pt", bold=True)

        label_style = {"font-size": "12pt", "font-weight": "bold"}
        self.plot.setLabel("bottom", horizontal, **label_style)
        self.plot.setLabel("left", vertical, **label_style)

        self.plot.getAxis("left").label.setCacheMode(
            QtWidgets.QGraphicsItem.CacheMode.NoCache
        )

        tick_font = QtGui.QFont()
        tick_font.setPointSize(11)
        tick_font.setWeight(QtGui.QFont.Weight.Medium)
        for name in ("left", "bottom"):
            axis = self.plot.getAxis(name)
            axis.enableAutoSIPrefix(False)
            axis.setPen("#454545")
            axis.setTextPen("#202020")
            axis.setTickFont(tick_font)
            axis.setStyle(tickTextOffset=8)
        self.plot.getAxis("left").setWidth(108)
        self.plot.getAxis("bottom").setHeight(58)
        self.plot.showGrid(x=True, y=True, alpha=0.2)
        layout.addWidget(self.plot)
        self.controls = QtWidgets.QWidget()
        self.controls.hide()
        layout.addWidget(self.controls)

        pen = pg.mkPen("#777777")
        self.crosshair = (
            pg.InfiniteLine(angle=90, pen=pen),
            pg.InfiniteLine(angle=0, pen=pen),
        )

        for line in self.crosshair:
            self.plot.addItem(line, ignoreBounds=True)
            line.hide()
        self.toggle.toggled.connect(self.set_expanded)

    def set_expanded(self, expanded):
        self.toggle.setArrowType(
            QtCore.Qt.ArrowType.DownArrow if expanded else QtCore.Qt.ArrowType.RightArrow
        )
        self.plot.setVisible(expanded)
        self.controls.setVisible(expanded and self.controls.layout() is not None)
        if not expanded:
            self.clear_coordinates()

    def clear_coordinates(self):
        for line in self.crosshair:
            line.hide()
        self.readout.clear()

    def leaveEvent(self, event):
        self.clear_coordinates()
        super().leaveEvent(event)

    def mouse_coordinates(self, event):
        position = event[0]
        view = self.plot.getViewBox()
        if not view.sceneBoundingRect().contains(position):
            self.clear_coordinates()
            return
        point = view.mapSceneToView(position)
        for line, coordinate in zip(self.crosshair, (point.x(), point.y())):
            line.setPos(coordinate)
            line.show()
        self.readout.setText(
            f"{self.toggle.text()}   x = {point.x():.9g}   y = {point.y():.9g}{self.y_unit}"
        )


def prepare_plot_data(values, total_time, sample_count):
    rows = np.asarray(values, dtype=float)
    boundaries = np.append(rows[:, 0], total_time)
    times = np.union1d(np.linspace(boundaries[0], total_time, sample_count), boundaries)
    offsets = np.searchsorted(times, boundaries)
    offsets[-1] = times.size
    axes = np.empty((3, 3, times.size))

    for index, row in enumerate(rows):
        section = slice(offsets[index], offsets[index + 1])
        local_times = times[section] - boundaries[index]
        for axis, coefficients in enumerate(row[1:].reshape(3, 4)):
            position = Polynomial(coefficients)
            velocity = position.deriv()
            acceleration = velocity.deriv()
            axes[axis, :, section] = (
                position(local_times), velocity(local_times), acceleration(local_times)
            )

    x, y, alpha = axes
    speed = np.hypot(x[1], y[1])
    tangential_acceleration = (x[1] * x[2] + y[1] * y[2]) / speed
    distance = cumulative_trapezoid(speed, times, initial=0.0)
    return times, x, y, alpha, distance, speed, tangential_acceleration


def sample_xy_segments(coefficients, lengths):
    local_coordinates = np.asarray(lengths)[:, None] * np.linspace(0.0, 1.0, 65)
    powers = local_coordinates[:, :, None] ** np.arange(4)
    return np.einsum("nsk,nak->nsa", powers, coefficients)


def sample_reference_path(segments, total_length):
    coefficients = segments[2:-2, 1:9].reshape(-1, 2, 4)
    return sample_xy_segments(coefficients, remove_offset(segments, total_length))


def directed_path_deviation(source, target):
    points = source.reshape(-1, 2)
    starts = target[:, :-1].reshape(-1, 2)
    ends = target[:, 1:].reshape(-1, 2)
    directions = ends - starts
    squared_lengths = np.einsum("ij,ij->i", directions, directions)
    half_lengths = np.sqrt(squared_lengths) / 2
    midpoints = cKDTree((starts + ends) / 2)
    vertices = cKDTree(target.reshape(-1, 2))
    upper_bounds, _ = vertices.query(points)
    tolerance = 8 * np.finfo(float).eps * max(1.0, np.abs(target).max())
    radii = upper_bounds + half_lengths.max() + tolerance
    candidates_by_point = midpoints.query_ball_point(points, radii)

    maximum = -1.0
    for point, candidates in zip(points, candidates_by_point):
        indices = np.asarray(candidates, dtype=int)
        offsets = point - starts[indices]
        projections = np.einsum("ij,ij->i", offsets, directions[indices])
        lengths = squared_lengths[indices]
        fractions = np.divide(projections, lengths, out=np.zeros_like(projections), where=lengths > 0)
        nearest = starts[indices] + np.clip(fractions, 0, 1)[:, None] * directions[indices]
        squared_distances = np.sum((point - nearest) ** 2, axis=1)
        index = squared_distances.argmin()
        if squared_distances[index] > maximum:
            maximum = squared_distances[index]
            endpoints = np.stack((point, nearest[index]))
    return np.sqrt(maximum), endpoints


def plot_sampled_path(plot, path, name, pen):
    connect = np.ones(path.shape[:2], dtype=bool)
    connect[:, -1] = False
    return plot.plot(
        *path.reshape(-1, 2).T, connect=connect.ravel(), name=name,
        pen=pen, antialias=True,
    )


MIN_DISPLAYED_DEVIATION_M = 1e-9


def format_path_deviation(metres):
    if metres < MIN_DISPLAYED_DEVIATION_M:
        return "&lt; 0,001 µm"
    return "≈ " + f"{metres * 1e6:.3f}".replace(".", ",") + " µm"


def draw_path_comparison(panel, reference, calculated):
    deviation, endpoints = max(
        (directed_path_deviation(reference, calculated),
         directed_path_deviation(calculated, reference)),
        key=lambda result: result[0],
    )
    panel.plot.setTitle(
        f"Vergleich mit der Eingabebahn<br>Max. geometrische Abweichung {format_path_deviation(deviation)}",
        color="#202020", size="13pt", bold=True,
    )
    title = panel.plot.getPlotItem().titleLabel
    title.setMaximumHeight(55)
    title.setMinimumHeight(55)
    controls = QtWidgets.QHBoxLayout(panel.controls)
    controls.setContentsMargins(0, 0, 0, 0)
    checkboxes = []
    panel.plot.addLegend(labelTextColor="#202020")
    for name, path, color, style in (
        ("Eingabebahn", reference, "#1f77b4", QtCore.Qt.PenStyle.SolidLine),
        ("Berechnete Bahn", calculated, "#d97800", QtCore.Qt.PenStyle.DashLine),
    ):
        curve = plot_sampled_path(panel.plot, path, name, pg.mkPen(color, width=2, style=style))
        checkbox = QtWidgets.QCheckBox(name)
        checkbox.setChecked(True)
        checkbox.toggled.connect(curve.setVisible)
        checkboxes.append(checkbox)
        controls.addWidget(checkbox)
    controls.addStretch()
    panel.controls.setVisible(panel.toggle.isChecked())

    if deviation >= MIN_DISPLAYED_DEVIATION_M:
        marker = pg.PlotDataItem(
            *endpoints.T, pen=pg.mkPen("#7b3fa1", width=3),
            symbol="o", symbolSize=8, symbolBrush="#7b3fa1",
        )
        panel.plot.addItem(marker, ignoreBounds=True)

        def update_marker():
            marker.setVisible(all(checkbox.isChecked() for checkbox in checkboxes))

        for checkbox in checkboxes:
            checkbox.toggled.connect(update_marker)


def add_limit_line(plot, value, title, unit, font, label_above=False):
    anchor = (0.5, 1 if label_above else 0)
    line = pg.InfiniteLine(
        pos=value,
        angle=0,
        pen=pg.mkPen("#b65342", style=QtCore.Qt.PenStyle.DashLine),
        label=f"{title}: {value:.9g} {unit}",
        labelOpts={"position": 0.5, "color": "#914334", "anchors": (anchor, anchor)},
    )
    line.label.setFont(font)
    plot.addItem(line)


def result_tab(total_time, optimal_velocity, limits, axis_limits):
    tab = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(tab)
    layout.setContentsMargins(24, 24, 24, 24)

    summary = QtWidgets.QFormLayout()
    summary.addRow("Gesamtzeit", QtWidgets.QLabel(f"{total_time:.9g} s"))
    summary.addRow("Maximale Geschwindigkeit", QtWidgets.QLabel(f"{optimal_velocity:.9g} m/s"))
    layout.addLayout(summary)

    group = QtWidgets.QGroupBox("Eingestellte Grenzwerte")
    form = QtWidgets.QFormLayout(group)
    form.addRow("Maximale Gesamtgeschwindigkeit",
                QtWidgets.QLabel(f"{limits.path_velocity_max:.9g} m/s"))
    for title, lower, upper, unit in axis_limits.values():
        form.addRow(title, QtWidgets.QLabel(f"{lower:.9g} bis {upper:.9g} {unit}"))
    layout.addWidget(group)
    layout.addStretch()
    return tab


def make_plot_window(input_file):
    window = QtWidgets.QMainWindow()
    window.setWindowTitle(Path(input_file).name)
    window.resize(1280, 800)
    font = window.font()
    font.setPointSize(11)
    font.setWeight(QtGui.QFont.Weight.Medium)
    window.setFont(font)
    palette = window.palette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#242424"))
    palette.setColor(QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#f3f3f3"))
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#454545"))
    palette.setColor(QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#f3f3f3"))
    window.setPalette(palette)
    return window


def make_plot_grid(plot_tab):
    layout = QtWidgets.QVBoxLayout(plot_tab)
    toggle_all = QtWidgets.QPushButton("Alle einklappen")
    layout.addWidget(toggle_all)
    scroll = QtWidgets.QScrollArea()
    scroll.setWidgetResizable(True)
    layout.addWidget(scroll)
    content = QtWidgets.QWidget()
    scroll.setWidget(content)
    grid = QtWidgets.QGridLayout(content)
    grid.setContentsMargins(36, 12, 36, 12)
    grid.setHorizontalSpacing(36)
    grid.setVerticalSpacing(12)
    grid.setColumnStretch(0, 1)
    grid.setColumnStretch(1, 1)
    readout = QtWidgets.QLabel()
    layout.addWidget(readout)
    readout.setMinimumHeight(readout.fontMetrics().height())
    return layout, toggle_all, grid, readout


def plot_specs(limits, include_reference):
    axis_limits = {
        "vx": ("X-Geschwindigkeit", limits.x_axis_velocity_min, limits.x_axis_velocity_max, "m/s"),
        "vy": ("Y-Geschwindigkeit", limits.y_axis_velocity_min, limits.y_axis_velocity_max, "m/s"),
        "ax": ("X-Beschleunigung", limits.x_axis_acceleration_min, limits.x_axis_acceleration_max, "m/s²"),
        "ay": ("Y-Beschleunigung", limits.y_axis_acceleration_min, limits.y_axis_acceleration_max, "m/s²"),
        "omega": ("Winkelgeschwindigkeit", limits.alpha_velocity_min, limits.alpha_velocity_max, "rad/s"),
        "angular_acceleration": ("Winkelbeschleunigung", limits.alpha_axis_acceleration_min,
                                 limits.alpha_axis_acceleration_max, "rad/s²"),
    }
    definitions = (
        (
            ("x", "X-Position", "X [m]", "#1f77b4"),
            ("vx", "X-Geschwindigkeit", "Geschwindigkeit [m/s]", "#1f77b4"),
            ("ax", "X-Beschleunigung", "Beschleunigung [m/s²]", "#1f77b4"),
            ("alpha", "Winkel", "Winkel [°]", "#7b3fa1"),
            ("omega", "Winkelgeschwindigkeit", "Winkelgeschwindigkeit [rad/s]", "#7b3fa1"),
            ("angular_acceleration", "Winkelbeschleunigung", "Winkelbeschleunigung [rad/s²]", "#7b3fa1"),
        ),
        (
            ("y", "Y-Position", "Y [m]", "#d97800"),
            ("vy", "Y-Geschwindigkeit", "Geschwindigkeit [m/s]", "#d97800"),
            ("ay", "Y-Beschleunigung", "Beschleunigung [m/s²]", "#d97800"),
            ("xy", "X/Y-Bahn", "Y [m]", "#25823b"),
            ("distance", "Weglänge", "Weglänge [m]", "#25823b"),
            ("speed", "Bahngeschwindigkeit", "Geschwindigkeit [m/s]", "#1f77b4"),
            ("acceleration", "Tangentialbeschleunigung", "Beschleunigung [m/s²]", "#d97800"),
        ),
    )
    if include_reference:
        left, right = definitions
        comparison = ("xy_comparison", "Vergleich mit der Eingabebahn", "Y [m]", None)
        definitions = (left, right[:4] + (comparison,) + right[4:])
    return definitions, axis_limits


def make_plot_panels(definitions, grid, readout, toggle_all):
    panels = {}
    for column, definitions_column in enumerate(definitions):
        for row, (key, title, vertical, _) in enumerate(definitions_column):
            horizontal = "X [m]" if key in ("xy", "xy_comparison") else "Zeit [s]"
            panel = PlotPanel(title, horizontal, vertical, readout, y_unit="°" if key == "alpha" else "")
            panel.setObjectName(key)
            panels[key] = panel
            grid.addWidget(panel, row, column, QtCore.Qt.AlignmentFlag.AlignTop)
            panel.mouse_connection = pg.SignalProxy(
                panel.plot.scene().sigMouseMoved, rateLimit=30,
                slot=panel.mouse_coordinates,
            )
    for key in ("xy", "xy_comparison"):
        if key in panels:
            panels[key].plot.setAspectLocked(True)
    grid.setRowStretch(max(map(len, definitions)), 1)
    grid.activate()

    def update_toggle_all():
        expanded = any(panel.toggle.isChecked() for panel in panels.values())
        toggle_all.setText("Alle einklappen" if expanded else "Alle ausklappen")

    def toggle_panels():
        expanded = not any(panel.toggle.isChecked() for panel in panels.values())
        for panel in panels.values():
            panel.toggle.setChecked(expanded)

    toggle_all.clicked.connect(toggle_panels)
    for panel in panels.values():
        panel.toggle.toggled.connect(update_toggle_all)
    return panels


def plot_series(values, total_time, sample_count):
    times, x, y, alpha, distance, speed, acceleration = prepare_plot_data(
        values, total_time, sample_count
    )
    return times, {
        "x": x[0], "vx": x[1], "ax": x[2],
        "y": y[0], "vy": y[1], "ay": y[2], "xy": y[0],
        "alpha": np.rad2deg(alpha[0]),
        "omega": alpha[1], "angular_acceleration": alpha[2],
        "distance": distance, "speed": speed, "acceleration": acceleration,
    }


def sample_calculated_path(values, total_time):
    rows = np.asarray(values, dtype=float)
    durations = np.diff(np.append(rows[:, 0], total_time))
    return sample_xy_segments(rows[:, 1:9].reshape(-1, 2, 4), durations)


def make_plot_tabs(values, total_time, optimal_velocity, limits, font, reference_path=None):
    tabs = QtWidgets.QTabWidget()
    tabs.tabBar().setStyleSheet("QTabBar::tab { padding: 8px 16px; }")
    plot_tab = QtWidgets.QWidget()
    tabs.addTab(plot_tab, "Diagramme")
    _, toggle_all, grid, readout = make_plot_grid(plot_tab)
    definitions, axis_limits = plot_specs(limits, reference_path is not None)
    panels = make_plot_panels(definitions, grid, readout, toggle_all)
    for key, (_, lower, upper, unit) in axis_limits.items():
        plot = panels[key].plot
        add_limit_line(plot, lower, "Untergrenze", unit, font, label_above=True)
        add_limit_line(plot, upper, "Obergrenze", unit, font)
    add_limit_line(
        panels["speed"].plot, optimal_velocity, "Maximale Geschwindigkeit", "m/s", font
    )
    tabs.addTab(result_tab(total_time, optimal_velocity, limits, axis_limits), "Ergebnis")

    def draw():
        sample_count = max(2, 2 * panels["x"].plot.viewport().width())
        times, series = plot_series(values, total_time, sample_count)
        for definitions_column in definitions:
            for key, _, _, color in definitions_column:
                if key == "xy_comparison":
                    continue
                horizontal = series["x"] if key == "xy" else times
                panels[key].plot.plot(
                    horizontal, series[key], pen=pg.mkPen(color, width=2), antialias=True
                )
        if reference_path is not None:
            calculated = sample_calculated_path(values, total_time)
            draw_path_comparison(panels["xy_comparison"], reference_path, calculated)

    return tabs, draw


def make_variant_comparison(results, limits, font, reference_path):
    comparison = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(comparison)
    visibility = QtWidgets.QHBoxLayout()
    layout.addLayout(visibility)
    views = QtWidgets.QTabWidget()
    layout.addWidget(views)
    diagrams = QtWidgets.QWidget()
    views.addTab(diagrams, "Diagramme")
    _, toggle_all, grid, readout = make_plot_grid(diagrams)
    definitions, axis_limits = plot_specs(limits, reference_path is not None)
    panels = make_plot_panels(definitions, grid, readout, toggle_all)
    for panel in panels.values():
        panel.plot.addLegend(labelTextColor="#202020")
    for key, (_, lower, upper, unit) in axis_limits.items():
        add_limit_line(panels[key].plot, lower, "Untergrenze", unit, font, label_above=True)
        add_limit_line(panels[key].plot, upper, "Obergrenze", unit, font)
    add_limit_line(
        panels["speed"].plot, limits.path_velocity_max, "Obergrenze", "m/s", font
    )

    overview = pg.GraphicsLayoutWidget()
    overview.setObjectName("axis_limits_overview")
    overview.setBackground("w")
    overview.setMinimumHeight(680)
    overview_scroll = QtWidgets.QScrollArea()
    overview_scroll.setWidgetResizable(True)
    overview_scroll.setWidget(overview)
    views.addTab(overview_scroll, "Achsgrenzen")
    overview_plots = {}
    duration = max(result[1] for result in results.values())
    for index, key in enumerate(("vx", "vy", "ax", "ay", "omega", "angular_acceleration")):
        title, lower, upper, unit = axis_limits[key]
        plot = overview.addPlot(row=index // 2, col=index % 2)
        plot.setTitle(title, color="#202020")
        plot.setLabel("left", f"[{unit}]", color="#202020")
        plot.setLabel("bottom", "Zeit [s]", color="#202020")
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.hideButtons()
        for side in ("bottom", "left"):
            axis = plot.getAxis(side)
            axis.setTextPen("#202020")
            axis.enableAutoSIPrefix(False)
        if index == 0:
            plot.addLegend(labelTextColor="#202020")
        plot.setXRange(0, duration, padding=0.03)
        plot.setYRange(lower, upper, padding=0.1)
        overview_plots[key] = plot

    styles = (
        ("#175886", QtCore.Qt.PenStyle.SolidLine),
        ("#a64b00", QtCore.Qt.PenStyle.DashLine),
        ("#623b93", QtCore.Qt.PenStyle.DashDotLine),
    )

    def add_visibility_control(name, items):
        checkbox = QtWidgets.QCheckBox(name)
        checkbox.setChecked(True)

        def set_visibility(visible):
            for item in items:
                item.setVisible(visible)

        checkbox.toggled.connect(set_visibility)
        visibility.addWidget(checkbox)

    def draw():
        sample_count = max(2, 2 * panels["x"].plot.viewport().width())
        if reference_path is not None:
            reference = plot_sampled_path(
                panels["xy_comparison"].plot, reference_path, "Eingabebahn",
                pg.mkPen("#454545", width=2, style=QtCore.Qt.PenStyle.DotLine),
            )
            add_visibility_control("Eingabebahn", [reference])

        for number, ((values, total_time, _), (color, style)) in enumerate(
            zip(results.values(), styles), start=1,
        ):
            name = f"Variante {number}"
            pen = pg.mkPen(color, width=2, style=style)
            times, series = plot_series(values, total_time, sample_count)
            items = []
            for key, values_for_plot in series.items():
                horizontal = series["x"] if key == "xy" else times
                items.append(panels[key].plot.plot(
                    horizontal, values_for_plot, name=name, pen=pen, antialias=True,
                ))
            for key, plot in overview_plots.items():
                items.append(plot.plot(times, series[key], name=name, pen=pen, antialias=True))
            if reference_path is not None:
                calculated = sample_calculated_path(values, total_time)
                deviation = max(
                    directed_path_deviation(reference_path, calculated)[0],
                    directed_path_deviation(calculated, reference_path)[0],
                )
                value = format_path_deviation(deviation)
                items.append(plot_sampled_path(
                    panels["xy_comparison"].plot, calculated, f"{name} ({value})", pen,
                ))
            add_visibility_control(name, items)
        visibility.addStretch()

        limit_pen = pg.mkPen("#626262", width=1.5, style=QtCore.Qt.PenStyle.DotLine)
        for index, (key, plot) in enumerate(overview_plots.items()):
            _, lower, upper, _ = axis_limits[key]
            plot.plot([0, duration], [lower, lower], pen=limit_pen,
                      name="Grenzwerte" if index == 0 else None)
            plot.plot([0, duration], [upper, upper], pen=limit_pen)

    return comparison, draw



def save_plot_image(widget, path, width=1050):
    original_size = widget.size()
    try:
        widget.resize(max(width, original_size.width()), original_size.height())
        image = QtGui.QPixmap(widget.size() * 2)
        image.setDevicePixelRatio(2.0)
        image.fill(QtGui.QColor("white"))
        QtWidgets.QWidget.render(widget, image)
        if not image.save(str(path), "PNG"):
            raise OSError(f"Die Grafik konnte nicht gespeichert werden: {path.name}")
    finally:
        widget.resize(original_size)


def export_plot_view(view, directory):
    directory.mkdir()
    tabs = view if isinstance(view, QtWidgets.QTabWidget) else view.findChild(QtWidgets.QTabWidget)
    current_tab = tabs.currentIndex()
    tabs.setCurrentIndex(0)
    panels = view.findChildren(PlotPanel)
    collapsed = [panel for panel in panels if not panel.toggle.isChecked()]
    unchecked = [box for box in view.findChildren(QtWidgets.QCheckBox) if not box.isChecked()]
    try:
        for panel in collapsed:
            panel.toggle.setChecked(True)
        for box in unchecked:
            box.setChecked(True)
        QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
        for panel in panels:
            panel.clear_coordinates()
            save_plot_image(panel.plot, directory / f"{panel.objectName()}.png")

        overview = view.findChild(pg.GraphicsLayoutWidget, "axis_limits_overview")
        if overview is not None:
            tabs.setCurrentIndex(1)
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            save_plot_image(overview, directory / "achsgrenzen_uebersicht.png")
        return len(panels) + (overview is not None)
    finally:
        for box in unchecked:
            box.setChecked(False)
        for panel in collapsed:
            panel.toggle.setChecked(False)
        tabs.setCurrentIndex(current_tab)


def add_plot_export_button(window, input_file, tabs, *, all_variants=False):
    toolbar = window.addToolBar("Grafikexport")
    toolbar.setMovable(False)
    button = QtWidgets.QPushButton("Grafiken exportieren")
    toolbar.addWidget(button)

    def export():
        destination = QtWidgets.QFileDialog.getExistingDirectory(
            window, "Zielordner f?r die Grafiken w?hlen", str(Path(input_file).resolve().parent)
        )
        if not destination:
            return

        destination = Path(destination)
        name = f"{Path(input_file).stem}_grafiken"
        original_tab = tabs.currentIndex()
        button.setEnabled(False)
        try:
            with TemporaryDirectory(prefix=".grafiken-", dir=destination) as temporary:
                staging = Path(temporary) / "export"
                staging.mkdir()
                count = 0
                if all_variants:
                    for index in range(tabs.count()):
                        # Selecting the tab also draws any plots that have not been opened yet.
                        tabs.setCurrentIndex(index)
                        folder = tabs.tabText(index).lower().replace(" ", "_")
                        count += export_plot_view(tabs.widget(index), staging / folder)
                else:
                    count = export_plot_view(tabs, staging / "diagramme")

                output = destination / name
                suffix = 2
                while output.exists():
                    output = destination / f"{name}_{suffix}"
                    suffix += 1
                staging.rename(output)
        except OSError as error:
            QtWidgets.QMessageBox.warning(window, "Grafikexport fehlgeschlagen", str(error))
        else:
            QtWidgets.QMessageBox.information(
                window, "Grafiken exportiert", f"{count} PNG-Dateien gespeichert in:\n{output}"
            )
        finally:
            tabs.setCurrentIndex(original_tab)
            button.setEnabled(True)

    button.clicked.connect(export)


def show_plots(values, total_time, optimal_velocity, limits, input_file, reference_path=None):
    app = pg.mkQApp("Bahnplots")
    window = make_plot_window(input_file)
    tabs, draw = make_plot_tabs(
        values, total_time, optimal_velocity, limits, window.font(), reference_path
    )
    window.setCentralWidget(tabs)
    add_plot_export_button(window, input_file, tabs)
    window.show()
    draw()
    return app.exec()


def show_variant_plots(results, limits, input_file, reference_path=None):
    app = pg.mkQApp("Bahnplots")
    window = make_plot_window(input_file)
    variant_tabs = QtWidgets.QTabWidget()
    window.setCentralWidget(variant_tabs)

    pending_plots = {}
    for number, result in enumerate(results.values(), start=1):
        tabs, draw = make_plot_tabs(*result, limits, window.font(), reference_path)
        index = variant_tabs.addTab(tabs, f"Variante {number}")
        pending_plots[index] = draw

    comparison, draw = make_variant_comparison(results, limits, window.font(), reference_path)
    index = variant_tabs.addTab(comparison, "Variantenvergleich")
    pending_plots[index] = draw

    def draw_variant(index):
        draw = pending_plots.pop(index, None)
        if draw is not None:
            draw()

    variant_tabs.currentChanged.connect(draw_variant)
    add_plot_export_button(window, input_file, variant_tabs, all_variants=True)
    window.show()
    draw_variant(variant_tabs.currentIndex())
    return app.exec()
