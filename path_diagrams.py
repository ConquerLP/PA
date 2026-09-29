import math
import sys

import pyqtgraph as pg
from pyqtgraph.Qt import QtCore, QtWidgets

from path_optimizer import polynomial_value


PLOT_SAMPLES = 81


def _segment_values(segment, start, end):
    duration = end - start
    local_times = [duration * index / (PLOT_SAMPLES - 1)
                   for index in range(PLOT_SAMPLES)]
    times = [start + time for time in local_times]
    x_values = [polynomial_value(segment.x, time) for time in local_times]
    y_values = [polynomial_value(segment.y, time) for time in local_times]
    alpha_values = [math.degrees(segment.alpha.value(time))
                    for time in local_times]
    return times, x_values, y_values, alpha_values


def _configure_plot(plot, title, left_label, bottom_label):
    plot.setTitle(title)
    plot.setLabel("left", left_label)
    plot.setLabel("bottom", bottom_label)
    plot.showGrid(x=True, y=True, alpha=0.3)
    plot.getViewBox().setMouseEnabled(x=True, y=True)


def _add_crosshairs(window, plots, coordinate_label):
    crosshairs = []
    for plot in plots:
        vertical = pg.InfiniteLine(angle=90, movable=False,
                                   pen=pg.mkPen("#707070", width=1))
        horizontal = pg.InfiniteLine(angle=0, movable=False,
                                     pen=pg.mkPen("#707070", width=1))
        vertical.setVisible(False)
        horizontal.setVisible(False)
        plot.addItem(vertical, ignoreBounds=True)
        plot.addItem(horizontal, ignoreBounds=True)
        crosshairs.append((vertical, horizontal))

    def update_crosshairs(event):
        scene_position = event[0]
        active_plot = None
        for plot, (vertical, horizontal) in zip(plots, crosshairs):
            visible = plot.getViewBox().sceneBoundingRect().contains(scene_position)
            vertical.setVisible(visible)
            horizontal.setVisible(visible)
            if visible:
                position = plot.getViewBox().mapSceneToView(scene_position)
                vertical.setPos(position.x())
                horizontal.setPos(position.y())
                active_plot = (plot, position)

        if active_plot is None:
            coordinate_label.setText("")
            return

        plot, position = active_plot
        coordinate_label.setText(
            f"{plot.titleLabel.text}    x: {position.x():.6g}    "
            f"y: {position.y():.6g}"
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
    for index, segment in enumerate(result.segments):
        end = (result.segments[index + 1].tb
               if index + 1 < len(result.segments) else result.total_time)
        times, x_values, y_values, alpha_values = _segment_values(
            segment, segment.tb, end
        )
        x_plot.plot(times, x_values, pen=pens["x"])
        y_plot.plot(times, y_values, pen=pens["y"])
        position_plot.plot(x_values, y_values, pen=pens["position"])
        alpha_plot.plot(times, alpha_values, pen=pens["alpha"])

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
