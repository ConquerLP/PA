import math
import sys

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from path_optimizer import polynomial_value, angle_value

PLOT_SAMPLES = 81
WINDOW_MIN_WIDTH = 1280
WINDOW_MIN_HEIGHT = 720
PLOT_MIN_HEIGHT = 240


def _add_plot_panel(column, title):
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

    graphics = pg.GraphicsLayoutWidget()
    graphics.setMinimumSize(0, PLOT_MIN_HEIGHT)
    graphics.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                           QtWidgets.QSizePolicy.Policy.Expanding)
    plot = graphics.addPlot()
    layout.addWidget(graphics, stretch=1)

    def toggle(expanded):
        graphics.setVisible(expanded)
        column.setStretch(column.indexOf(panel), 1 if expanded else 0)
        panel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                            QtWidgets.QSizePolicy.Policy.Expanding if expanded
                            else QtWidgets.QSizePolicy.Policy.Fixed)
        button.setArrowType(QtCore.Qt.ArrowType.DownArrow if expanded
                            else QtCore.Qt.ArrowType.RightArrow)

    button.toggled.connect(toggle)
    panel.setSizePolicy(QtWidgets.QSizePolicy.Policy.Expanding,
                        QtWidgets.QSizePolicy.Policy.Expanding)
    column.addWidget(panel, stretch=1)
    panel._toggle_button = button
    panel._graphics = graphics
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

    scroll_area = QtWidgets.QScrollArea()
    scroll_area.setWidgetResizable(True)
    content = QtWidgets.QWidget()
    columns_layout = QtWidgets.QHBoxLayout(content)
    columns = []
    for index in range(2):
        column = QtWidgets.QVBoxLayout()
        column.setAlignment(QtCore.Qt.AlignmentFlag.AlignTop)
        columns_layout.addLayout(column, stretch=1)
        columns.append(column)
    columns_layout.setSizeConstraint(QtWidgets.QLayout.SizeConstraint.SetMinimumSize)
    scroll_area.setWidget(content)
    layout.addWidget(scroll_area, stretch=1)
    window._scroll_area = scroll_area

    coordinate_label = QtWidgets.QLabel("")
    coordinate_label.setMinimumHeight(22)
    layout.addWidget(coordinate_label)
    window.setCentralWidget(central_widget)

    # Extend this list to add panels later; the layout always uses two columns.
    plot_definitions = (
        ("x(t)", "x [m]", "time [s]"),
        ("y(t)", "y [m]", "time [s]"),
        ("p(t) = (x(t), y(t))", "y [m]", "x [m]"),
        ("alpha(t)", "alpha [deg]", "time [s]"),
    )
    plots = []
    window._plot_panels = []
    for index, (title, left_label, bottom_label) in enumerate(plot_definitions):
        panel, plot = _add_plot_panel(columns[index % 2], title)
        _configure_plot(plot, title, left_label, bottom_label)
        window._plot_panels.append(panel)
        plots.append(plot)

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

    x_plot, y_plot, position_plot, alpha_plot = plots
    position_plot.getViewBox().setAspectLocked(True)

    pens = {
        "x": pg.mkPen("#1f77b4", width=2),
        "y": pg.mkPen("#d97800", width=2),
        "position": pg.mkPen("#25823b", width=2),
        "alpha": pg.mkPen("#7b3fa1", width=2),
    }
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

    for plot in (x_plot, y_plot, alpha_plot):
        plot.setXRange(0.0, result.total_time, padding=0.0)
    _add_crosshairs(window, plots, coordinate_label)
    return window


def show_diagrams(result, total_length, inputfile=""):
    app = pg.mkQApp("Path optimizer")
    window = create_diagrams(result, total_length, inputfile)
    window.show()
    exec_app = app.exec if hasattr(app, "exec") else app.exec_
    sys.exit(exec_app())
