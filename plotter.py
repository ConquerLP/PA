from pathlib import Path

import numpy as np
from numpy.polynomial import Polynomial
from PySide6 import QtCore, QtGui, QtWidgets
import pyqtgraph as pg
from scipy.integrate import cumulative_trapezoid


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


def make_plot_tabs(values, total_time, optimal_velocity, limits, font):
    tabs = QtWidgets.QTabWidget()
    tabs.tabBar().setStyleSheet("QTabBar::tab { padding: 8px 16px; }")
    plot_tab = QtWidgets.QWidget()
    tabs.addTab(plot_tab, "Diagramme")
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

    panels = {}
    for column, definitions_column in enumerate(definitions):
        for row, (key, title, vertical, _) in enumerate(definitions_column):
            horizontal = "X [m]" if key == "xy" else "Zeit [s]"
            panel = PlotPanel(title, horizontal, vertical, readout, y_unit="°" if key == "alpha" else "")
            panels[key] = panel
            grid.addWidget(panel, row, column, QtCore.Qt.AlignmentFlag.AlignTop)
            panel.mouse_connection = pg.SignalProxy(
                panel.plot.scene().sigMouseMoved, rateLimit=30,
                slot=panel.mouse_coordinates,
            )
    for key, (_, lower, upper, unit) in axis_limits.items():
        plot = panels[key].plot
        add_limit_line(plot, lower, "Untergrenze", unit, font, label_above=True)
        add_limit_line(plot, upper, "Obergrenze", unit, font)
    panels["xy"].plot.setAspectLocked(True)
    add_limit_line(
        panels["speed"].plot, optimal_velocity, "Maximale Geschwindigkeit", "m/s", font
    )
    tabs.addTab(result_tab(total_time, optimal_velocity, limits, axis_limits), "Ergebnis")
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

    def draw():
        sample_count = max(2, 2 * panels["x"].plot.viewport().width())
        times, x, y, alpha, distance, speed, acceleration = prepare_plot_data(
            values, total_time, sample_count
        )
        series = {
            "x": x[0], "vx": x[1], "ax": x[2],
            "y": y[0], "vy": y[1], "ay": y[2], "xy": y[0],
            "alpha": np.rad2deg(alpha[0]),
            "omega": alpha[1], "angular_acceleration": alpha[2],
            "distance": distance, "speed": speed, "acceleration": acceleration,
        }
        for definitions_column in definitions:
            for key, _, _, color in definitions_column:
                horizontal = x[0] if key == "xy" else times
                panels[key].plot.plot(
                    horizontal, series[key], pen=pg.mkPen(color, width=2), antialias=True
                )

    return tabs, draw


def show_plots(values, total_time, optimal_velocity, limits, input_file):
    app = pg.mkQApp("Bahnplots")
    window = make_plot_window(input_file)
    tabs, draw = make_plot_tabs(values, total_time, optimal_velocity, limits, window.font())
    window.setCentralWidget(tabs)
    window.show()
    draw()
    return app.exec()


def show_variant_plots(results, limits, input_file):
    app = pg.mkQApp("Bahnplots")
    window = make_plot_window(input_file)
    variant_tabs = QtWidgets.QTabWidget()
    window.setCentralWidget(variant_tabs)

    pending_plots = {}
    for number, result in enumerate(results.values(), start=1):
        tabs, draw = make_plot_tabs(*result, limits, window.font())
        index = variant_tabs.addTab(tabs, f"Variante {number}")
        pending_plots[index] = draw

    def draw_variant(index):
        draw = pending_plots.pop(index, None)
        if draw is not None:
            draw()

    variant_tabs.currentChanged.connect(draw_variant)
    window.show()
    draw_variant(variant_tabs.currentIndex())
    return app.exec()
