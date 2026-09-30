import math
import sys

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets
from path_optimizer import polynomial_value, angle_value

PLOT_SAMPLES = 81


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

    def update_crosshairs(event):
        scene_position = event[0]
        active_plot = None
        active_position = None
        for index in range(len(plots)):
            plot = plots[index]
            vertical = vertical_lines[index]
            horizontal = horizontal_lines[index]
            visible = plot.getViewBox().sceneBoundingRect().contains(scene_position)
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

    window._mouse_proxy = pg.SignalProxy(
        window._graphics.scene().sigMouseMoved,
        rateLimit=60,
        slot=update_crosshairs,
    )


def create_diagrams(result, total_length, inputfile=""):
    pg.setConfigOptions(antialias=True, background="w", foreground="k")

    window = QtWidgets.QMainWindow()
    filename = str(inputfile).replace("\\", "/").rsplit("/", 1)[-1]
    window.setWindowTitle(filename or "Optimized path")
    window.resize(1200, 800)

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

    graphics = pg.GraphicsLayoutWidget()
    window._graphics = graphics
    layout.addWidget(graphics, stretch=1)

    coordinate_label = QtWidgets.QLabel("")
    coordinate_label.setMinimumHeight(22)
    layout.addWidget(coordinate_label)
    window.setCentralWidget(central_widget)

    x_plot = graphics.addPlot(row=0, col=0)
    y_plot = graphics.addPlot(row=0, col=1)
    position_plot = graphics.addPlot(row=1, col=0)
    alpha_plot = graphics.addPlot(row=1, col=1)
    plots = (x_plot, y_plot, position_plot, alpha_plot)

    _configure_plot(x_plot, "x(t)", "x [m]", "time [s]")
    _configure_plot(y_plot, "y(t)", "y [m]", "time [s]")
    _configure_plot(position_plot, "p(t) = (x(t), y(t))", "y [m]", "x [m]")
    _configure_plot(alpha_plot, "alpha(t)", "alpha [deg]", "time [s]")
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
