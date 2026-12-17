from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from numpy.polynomial import Polynomial
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from pyqtgraph.exporters import ImageExporter
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree

from trajectory_planning import remove_offset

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

        label_style = {"font-size": "16pt", "font-weight": "bold"}
        self.plot.setLabel("bottom", horizontal, **label_style)
        self.plot.setLabel("left", vertical, **label_style)

        self.plot.getAxis("left").label.setCacheMode(
            QtWidgets.QGraphicsItem.CacheMode.NoCache
        )

        tick_font = QtGui.QFont()
        tick_font.setPointSize(14)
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
    segments, lengths = remove_offset(segments, total_length)
    coefficients = segments[:, 1:9].reshape(-1, 2, 4)
    return sample_xy_segments(coefficients, lengths)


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


def visible_extrema(x, y, times, ranges, connect):
    finite = np.isfinite(x) & np.isfinite(y)
    visible = finite.copy()
    for data, (low, high) in zip((x, y), ranges):
        visible &= (data >= low) & (data <= high)

    # Clip segments that touch the viewport edge, including segments with
    # both endpoints outside it.
    crossing = finite[:-1] & finite[1:] & ~(visible[:-1] & visible[1:])
    if connect is not None:
        crossing &= connect[:-1]
    for data, (low, high) in zip((x, y), ranges):
        crossing &= ((np.maximum(data[:-1], data[1:]) >= low)
                     & (np.minimum(data[:-1], data[1:]) <= high))
    indices = np.flatnonzero(crossing)
    entry = np.zeros(indices.size)
    leave = np.ones(indices.size)
    for data, (low, high) in zip((x, y), ranges):
        start = data[indices]
        delta = data[indices + 1] - start
        moving = delta != 0
        a = (low - start[moving]) / delta[moving]
        b = (high - start[moving]) / delta[moving]
        entry[moving] = np.maximum(entry[moving], np.minimum(a, b))
        leave[moving] = np.minimum(leave[moving], np.maximum(a, b))
    valid = entry <= leave
    indices = np.tile(indices[valid], 2)
    fractions = np.concatenate((entry[valid], leave[valid]))
    columns = (x, y) if times is None else (x, y, times)
    points = [
        np.concatenate((data[visible], data[indices] + fractions * (data[indices + 1] - data[indices])))
        for data in columns
    ]
    values = points[1]
    if not values.size:
        return []
    low, high = values.argmin(), values.argmax()
    extrema = [("Minimum", low), ("Maximum", high)]
    if values[low] == values[high]:
        extrema = [("Minimum / Maximum", low)]
    return [(name, [column[index] for column in points]) for name, index in extrema]


class PlotExtrema:
    def __init__(self, plot, unit):
        self.plot = plot
        self.unit = unit
        self.curves = []
        self.markers = pg.ScatterPlotItem(
            size=12, pen=None, brush=None, hoverable=True,
            hoverPen=None, hoverBrush=None, tip=lambda x, y, data: data,
        )
        self.markers.setZValue(20)
        plot.addItem(self.markers, ignoreBounds=True)
        self.timer = QtCore.QTimer(self.markers)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.update)
        plot.getViewBox().sigRangeChanged.connect(self.schedule)

    def plot_curve(self, x, y, times, pen, name="", connect=None, symbol=None, phase=0.5):
        legend_symbols = {"o": "○", "s": "□", "d": "◇", "+": "+"}
        legend_name = f"{legend_symbols[symbol]}  {name}" if name and symbol else name or None
        curve = self.plot.plot(
            x, y, pen=pen, name=legend_name,
            connect="auto" if connect is None else connect, antialias=True,
        )
        symbols = None
        if symbol is not None:
            symbols = pg.ScatterPlotItem(
                symbol=symbol, size=9, pen=pg.mkPen(pen.color(), width=2), brush="w",
            )
            symbols.setZValue(10)
            self.plot.addItem(symbols, ignoreBounds=True)
        self.curves.append((curve, x, y, times, name, connect, symbols, phase))
        curve.visibleChanged.connect(self.schedule)
        self.schedule()
        return curve

    def schedule(self, *_):
        self.timer.start(0)

    def update(self):
        spots = []
        ranges = self.plot.getViewBox().viewRange()
        (left, right), (bottom, top) = ranges
        marker_count = max(1, int(self.plot.getViewBox().width() / 80))
        for curve, x, y, times, name, connect, symbols, phase in self.curves:
            shown = curve.isVisible()
            if symbols is not None:
                symbols.setVisible(shown)
            if not shown:
                continue
            if symbols is not None:
                indices = np.flatnonzero(
                    (x >= left) & (x <= right) & (y >= bottom) & (y <= top)
                )
                count = min(marker_count, indices.size)
                if count:
                    positions = (np.arange(count) + phase) * indices.size / count
                    indices = indices[positions.astype(int)]
                symbols.setData(x=x[indices], y=y[indices])
            for label, (px, py, *time) in visible_extrema(x, y, times, ranges, connect):
                text = f"{label}: {py:.9g} {self.unit}"
                if time:
                    text += f" bei t = {time[0]:.9g} s"
                if name:
                    text = f"{name}: {text}"
                spots.append({"pos": (px, py), "data": text})
        self.markers.setData(spots=spots)


def plot_sampled_path(extrema, path, name, pen, times=None, symbol=None, phase=0.5):
    connect = np.ones(path.shape[:2], dtype=bool)
    connect[:, -1] = False
    x, y = path.reshape(-1, 2).T
    connect = connect.ravel()
    return extrema.plot_curve(x, y, times, pen, name, connect, symbol, phase)


MIN_DISPLAYED_DEVIATION_M = 1e-9


def format_path_deviation(metres):
    if metres < MIN_DISPLAYED_DEVIATION_M:
        return "< 0,001 µm"
    return "≈ " + f"{metres * 1e6:.3f}".replace(".", ",") + " µm"


def maximum_path_deviation(reference, calculated):
    return max(
        (directed_path_deviation(reference, calculated),
         directed_path_deviation(calculated, reference)),
        key=lambda result: result[0],
    )


def add_deviation_marker(plot, deviation, endpoints, color="#7b3fa1"):
    marker = pg.PlotDataItem(
        *endpoints.T, pen=pg.mkPen(color, width=3),
        symbol="o", symbolSize=8, symbolBrush=color,
    )
    label = pg.TextItem(
        text=format_path_deviation(deviation), color=color,
        fill=pg.mkBrush(255, 255, 255, 240),
    )
    marker.setZValue(12)
    label.setZValue(15)
    plot.addItem(marker, ignoreBounds=True)
    plot.addItem(label, ignoreBounds=True)

    view = plot.getViewBox()
    x, y = endpoints.mean(axis=0)

    def place_label(*_):
        (left, right), (bottom, top) = view.viewRange()
        pixel_x, pixel_y = view.viewPixelSize()
        box = label.textItem.boundingRect()
        gap = 22
        on_right = (right - x) >= (box.width() + gap) * pixel_x or x < left
        below = (y - bottom) >= (box.height() + gap) * pixel_y or y > top
        label.setAnchor((0 if on_right else 1, 0 if below else 1))
        label.setPos(
            x + (gap if on_right else -gap) * pixel_x,
            y + (-gap if below else gap) * pixel_y,
        )

    view.sigRangeChanged.connect(place_label)
    view.sigResized.connect(place_label)
    place_label()
    return marker, label


def draw_path_comparison(panel, reference, calculated, times):
    deviation, endpoints = maximum_path_deviation(reference, calculated)
    controls = QtWidgets.QHBoxLayout(panel.controls)
    controls.setContentsMargins(0, 0, 0, 0)
    checkboxes = []
    add_plot_legend(panel.plot.getPlotItem(), columns=2)
    for name, path, path_times, pen in (
        ("Eingabebahn", reference, None, pg.mkPen("#1f77b4", width=2)),
        ("Berechnete Bahn", calculated, times, pg.mkPen("#b84c00", width=2)),
    ):
        curve = plot_sampled_path(panel.extrema, path, name, pen, path_times)
        checkbox = QtWidgets.QCheckBox(name)
        checkbox.setChecked(True)
        checkbox.toggled.connect(curve.setVisible)
        checkboxes.append(checkbox)
        controls.addWidget(checkbox)
    controls.addStretch()
    panel.controls.setVisible(panel.toggle.isChecked())

    marker_items = add_deviation_marker(panel.plot, deviation, endpoints)

    def update_marker():
        visible = all(checkbox.isChecked() for checkbox in checkboxes)
        for item in marker_items:
            item.setVisible(visible)

    for checkbox in checkboxes:
        checkbox.toggled.connect(update_marker)


def add_plot_legend(plot, columns=3):
    legend = plot.addLegend(offset=None, labelTextColor="#202020", colCount=columns, frame=False)
    legend.setParentItem(plot)
    layout = plot.layout
    layout.addItem(legend, layout.rowCount(), 0, 1, layout.columnCount())
    layout.setAlignment(legend, QtCore.Qt.AlignmentFlag.AlignLeft)


def add_limits(plot, upper, unit, font, lower=None, upper_title="Obergrenze"):
    limits = [(upper_title, upper, True)]
    if lower is not None:
        limits.append(("Untergrenze", lower, False))

    view = plot.getViewBox()
    pen = pg.mkPen("#b65342", width=2, dash=[4, 2.5], cosmetic=True)
    labels = []
    for title, value, is_upper in limits:
        line = pg.InfiniteLine(pos=value, angle=0, pen=pen, hoverPen=pen)
        line.setZValue(8)
        plot.addItem(line)

        label = pg.TextItem(
            text=f"{title}: {value:.9g} {unit}", color="#914334",
            anchor=(1, 0 if is_upper else 1), fill=pg.mkBrush("white"),
        )
        label.setFont(font)
        label.setZValue(25)
        plot.addItem(label, ignoreBounds=True)
        labels.append((label, value, is_upper))

    def place_labels(*_):
        (_, right), (bottom, top) = view.viewRange()
        pixel_x, pixel_y = view.viewPixelSize()
        x = right - 10 * pixel_x
        inset = 8 * pixel_y
        for label, value, is_upper in labels:
            height = label.textItem.boundingRect().height() * pixel_y
            if is_upper:
                y = top - inset
                if y - height - inset < value <= top:
                    y = value - inset
            else:
                y = bottom + inset
                if bottom <= value < y + height + inset:
                    y = value + inset
            label.setPos(x, y)

    view.sigRangeChanged.connect(place_labels)
    view.sigResized.connect(place_labels)
    place_labels()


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
            ("speed", "Bahngeschwindigkeit", "Bahngeschwindigkeit [m/s]", "#1f77b4"),
            ("acceleration", "Bahnbeschleunigung", "Bahnbeschleunigung [m/s²]", "#d97800"),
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
            panel.extrema = PlotExtrema(panel.plot, vertical.rsplit("[", 1)[1].rstrip("]"))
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
    path = sample_xy_segments(rows[:, 1:9].reshape(-1, 2, 4), durations)
    times = rows[:, :1] + durations[:, None] * np.linspace(0.0, 1.0, path.shape[1])
    return path, times.ravel()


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
        add_limits(plot, upper, unit, font, lower=lower)
    add_limits(
        panels["speed"].plot, optimal_velocity, "m/s", font, upper_title="Maximale Geschwindigkeit"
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
                panel = panels[key]
                panel.extrema.plot_curve(horizontal, series[key], times, pg.mkPen(color, width=2))
        if reference_path is not None:
            calculated, path_times = sample_calculated_path(values, total_time)
            draw_path_comparison(panels["xy_comparison"], reference_path, calculated, path_times)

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
    for key, panel in panels.items():
        add_plot_legend(panel.plot.getPlotItem(), columns=2 if key == "xy_comparison" else 3)
    for key, (_, lower, upper, unit) in axis_limits.items():
        add_limits(panels[key].plot, upper, unit, font, lower=lower)
    add_limits(panels["speed"].plot, limits.path_velocity_max, "m/s", font)

    overview = pg.GraphicsLayoutWidget()
    overview.setObjectName("axis_limits_overview")
    overview.setBackground("w")
    overview.setMinimumHeight(680)
    overview_scroll = QtWidgets.QScrollArea()
    overview_scroll.setWidgetResizable(True)
    overview_scroll.setWidget(overview)
    views.addTab(overview_scroll, "Achsgrenzen")
    overview_plots = {}
    overview.extrema = overview_plots
    grid = overview.ci.layout
    for column in range(2):
        grid.setColumnStretchFactor(column, 1)
    for row in range(3):
        grid.setRowStretchFactor(row, 1)

    # One compact legend below the grid keeps all six plotting areas aligned.
    legend = pg.LegendItem(colCount=3, labelTextColor="#202020", labelTextSize="20pt",
                           horSpacing=16, frame=False)
    legend.layout.setContentsMargins(0, 0, 0, 0)
    legend.setMaximumWidth(220)
    grid.addItem(legend, 3, 0, 1, 2)
    grid.setAlignment(legend, QtCore.Qt.AlignmentFlag.AlignCenter)
    grid.setRowFixedHeight(3, 24)
    duration = max(result[1] for result in results.values())
    for index, key in enumerate(("vx", "vy", "ax", "ay", "omega", "angular_acceleration")):
        title, lower, upper, unit = axis_limits[key]
        plot = overview.addPlot(row=index // 2, col=index % 2)
        plot.setLabel("left", f"{title} [{unit}]", color="#202020")
        plot.setLabel("bottom", "Zeit [s]", color="#202020")
        plot.showGrid(x=True, y=True, alpha=0.2)
        plot.hideButtons()
        for side in ("bottom", "left"):
            axis = plot.getAxis(side)
            axis.setTextPen("#202020")
            axis.enableAutoSIPrefix(False)
        # Reserve identical space for tick labels in every panel.
        plot.getAxis("left").setWidth(78)
        plot.getAxis("bottom").setHeight(46)
        plot.setXRange(0, duration, padding=0.03)
        plot.setYRange(lower, upper, padding=0.1)
        add_limits(plot, upper, unit, font, lower=lower)
        overview_plots[key] = PlotExtrema(plot, unit)

    styles = (
        (pg.mkPen("#0047a8", width=2), "o", 0.20),
        (pg.mkPen("#b84c00", width=2), "s", 0.45),
        (pg.mkPen("#a00058", width=2), "d", 0.70),
    )

    def add_visibility_control(name, items):
        checkbox = QtWidgets.QCheckBox(name)
        checkbox.setChecked(True)

        def set_visibility(visible):
            for item in items:
                item.setVisible(visible)

        checkbox.toggled.connect(set_visibility)
        visibility.addWidget(checkbox)
        return checkbox

    def draw():
        sample_count = max(2, 2 * panels["x"].plot.viewport().width())
        if reference_path is not None:
            path_panel = panels["xy_comparison"]
            reference = plot_sampled_path(
                path_panel.extrema, reference_path, "Eingabebahn",
                pg.mkPen("#454545", width=2), symbol="+", phase=0.95,
            )
            reference_checkbox = add_visibility_control("Eingabebahn", [reference])

        for number, (result, style) in enumerate(zip(results.values(), styles), start=1):
            values, total_time, _ = result
            pen, symbol, phase = style
            name = f"Variante {number}"
            times, series = plot_series(values, total_time, sample_count)
            items = []
            for key, values_for_plot in series.items():
                horizontal = series["x"] if key == "xy" else times
                panel = panels[key]
                items.append(panel.extrema.plot_curve(
                    horizontal, values_for_plot, times, pen, name, symbol=symbol, phase=phase,
                ))
            for key, extrema in overview_plots.items():
                items.append(extrema.plot_curve(
                    times, series[key], times, pen, name, symbol=symbol, phase=phase,
                ))
                if key == "vx":
                    legend.addItem(items[-1], items[-1].name())
            if reference_path is not None:
                calculated, path_times = sample_calculated_path(values, total_time)
                items.append(plot_sampled_path(
                    path_panel.extrema, calculated, name, pen, path_times, symbol, phase,
                ))
                deviation, endpoints = maximum_path_deviation(reference_path, calculated)
                markers = add_deviation_marker(path_panel.plot, deviation, endpoints, pen.color())
            variant_checkbox = add_visibility_control(name, items)
            if reference_path is not None:
                def update_marker(checked, checkbox=variant_checkbox, marker_items=markers):
                    visible = reference_checkbox.isChecked() and checkbox.isChecked()
                    for marker in marker_items:
                        marker.setVisible(visible)

                reference_checkbox.toggled.connect(update_marker)
                variant_checkbox.toggled.connect(update_marker)
        visibility.addStretch()

    return comparison, draw



def save_plot_image(widget, path, width=1050, *, extrema=()):
    original_size = widget.size()
    try:
        widget.resize(max(width, original_size.width()), original_size.height())
        # Resolve auto-ranging before selecting markers, even on newly opened tabs.
        scene = widget.scene()
        widget.grab()  # Finish layout and text positioning at the export size.
        scene.prepareForPaint()
        for tracker in extrema:
            tracker.timer.stop()
            tracker.update()

        exporter = ImageExporter(scene)
        size = widget.size() * 2
        params = exporter.parameters()
        params.param("width").setValue(size.width(), blockSignal=exporter.widthChanged)
        params.param("height").setValue(size.height(), blockSignal=exporter.heightChanged)
        image = exporter.export(toBytes=True)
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
            save_plot_image(panel.plot, directory / f"{panel.objectName()}.png", extrema=(panel.extrema,))

        overview = view.findChild(pg.GraphicsLayoutWidget, "axis_limits_overview")
        if overview is not None:
            tabs.setCurrentIndex(1)
            QtWidgets.QApplication.processEvents(QtCore.QEventLoop.ProcessEventsFlag.ExcludeUserInputEvents)
            save_plot_image(overview, directory / "achsgrenzen_uebersicht.png", extrema=overview.extrema.values())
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
            window, "Zielordner für die Grafiken wählen", str(Path(input_file).resolve().parent)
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
