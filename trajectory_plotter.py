from abc import ABC, abstractmethod
from dataclasses import dataclass, replace
from html import escape
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from PySide6 import QtCore, QtGui, QtWidgets

import pyqtgraph as pg
from numpy.polynomial import Polynomial
from pyqtgraph.exporters import ImageExporter
from scipy.integrate import cumulative_trapezoid
from scipy.spatial import cKDTree

from trajectory_planning import PathLimits, filter_real_roots, remove_offset

EXPORT_WIDTH = 1920
EXPORT_HEIGHT = 1080
SAMPLE_COUNT = 2 * EXPORT_WIDTH 
MIN_DISPLAYED_DEVIATION_M = 1e-9


@dataclass(frozen=True)
class CurveStyle:
    color: str
    symbol: str | None = None
    symbol_phase: float = 0.5


@dataclass(frozen=True)
class PlotDefinition:
    key: str
    title: str
    x_label: str
    y_label: str
    unit: str
    lock_aspect_ratio: bool = False
    curve_style: CurveStyle = CurveStyle("#1f77b4")


@dataclass(frozen=True)
class PlotData:
    x: np.ndarray
    y: np.ndarray
    name: str
    time: np.ndarray | None = None
    connect: np.ndarray | None = None


@dataclass(frozen=True)
class PlotStyle:
    title_font_size: int = 18
    axis_font_size: int = 16
    tick_font_size: int = 14
    legend_font_size: int = 12
    line_width: int = 2
    marker_size: int = 9
    extrema_size: int = 10
    background_color: str = "#ffffff"
    axis_color: str = "#202020"
    limit_color: str = "#b65342"
    reference_color: str = "#008270"
    deviation_color: str = "#8437a3"
    show_grid: bool = True
    show_legend: bool = True
    enable_extrema: bool = True
    show_limits: bool = True


@dataclass(frozen=True)
class PlotLimits:
    lower: float | None = None
    upper: float | None = None
    reference_speed: float | None = None


DEFAULT_STYLE = PlotStyle()
VARIANT_STYLES = (
    CurveStyle("#0047a8", "o", 0.20),
    CurveStyle("#b84c00", "s", 0.45),
    CurveStyle("#a00058", "d", 0.70),
)


def format_number(value: float) -> str:
    text = f"{value:.4f}"
    if text == "-0.0000":
        return "0"
    return text.removesuffix(".0000").replace(".", ",")


def format_path_deviation(metres: float) -> str:
    if metres < MIN_DISPLAYED_DEVIATION_M:
        return "< 0,0010 µm"
    return f"≈ {format_number(metres * 1e6)} µm"


def prepare_plot_data(
    values: list[np.ndarray], total_time: float, sample_count: int
) -> tuple[np.ndarray, ...]:
    rows = np.asarray(values, dtype=float)
    boundaries = np.append(rows[:, 0], total_time)
    times = np.union1d(
        np.linspace(boundaries[0], total_time, sample_count), boundaries
    )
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
                position(local_times),
                velocity(local_times),
                acceleration(local_times),
            )

    x, y, alpha = axes
    speed = np.hypot(x[1], y[1])
    tangential_acceleration = (x[1] * x[2] + y[1] * y[2]) / speed
    distance = cumulative_trapezoid(speed, times, initial=0.0)
    return times, x, y, alpha, distance, speed, tangential_acceleration


def plot_series(
    values: list[np.ndarray], total_time: float, sample_count: int
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    times, x, y, alpha, distance, speed, acceleration = prepare_plot_data(
        values, total_time, sample_count
    )
    return times, {
        "x": x[0],
        "vx": x[1],
        "ax": x[2],
        "y": y[0],
        "vy": y[1],
        "ay": y[2],
        "xy": y[0],
        "alpha": np.rad2deg(alpha[0]),
        "omega": alpha[1],
        "angular_acceleration": alpha[2],
        "distance": distance,
        "speed": speed,
        "acceleration": acceleration,
    }


def sample_xy_segments(
    coefficients: np.ndarray, lengths: np.ndarray
) -> np.ndarray:
    local_coordinates = np.asarray(lengths)[:, None] * np.linspace(
        0.0, 1.0, 65
    )
    powers = local_coordinates[:, :, None] ** np.arange(4)
    return np.einsum("nsk,nak->nsa", powers, coefficients)


def sample_reference_path(
    segments: np.ndarray, total_length: float
) -> np.ndarray:
    segments, lengths = remove_offset(segments, total_length)
    coefficients = segments[:, 1:9].reshape(-1, 2, 4)
    return sample_xy_segments(coefficients, lengths)


def sample_calculated_path(
    values: list[np.ndarray], total_time: float
) -> tuple[np.ndarray, np.ndarray]:
    rows = np.asarray(values, dtype=float)
    durations = np.diff(np.append(rows[:, 0], total_time))
    path = sample_xy_segments(rows[:, 1:9].reshape(-1, 2, 4), durations)
    times = rows[:, :1] + durations[:, None] * np.linspace(
        0.0, 1.0, path.shape[1]
    )
    return path, times.ravel()


def directed_path_deviation(
    source: np.ndarray, target: np.ndarray
) -> tuple[float, np.ndarray]:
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
        fractions = np.divide(
            projections,
            lengths,
            out=np.zeros_like(projections),
            where=lengths > 0,
        )
        nearest = (
            starts[indices]
            + np.clip(fractions, 0, 1)[:, None] * directions[indices]
        )
        squared_distances = np.sum((point - nearest) ** 2, axis=1)
        index = squared_distances.argmin()
        if squared_distances[index] > maximum:
            maximum = squared_distances[index]
            endpoints = np.stack((point, nearest[index]))
    return np.sqrt(maximum), endpoints


def maximum_path_deviation(
    reference: np.ndarray, calculated: np.ndarray
) -> tuple[float, np.ndarray]:
    forward, endpoints = directed_path_deviation(reference, calculated)
    backward, reverse = directed_path_deviation(calculated, reference)
    if backward > forward:
        return backward, reverse[::-1]
    return forward, endpoints


def polynomial_range(poly: Polynomial, duration: float) -> tuple[float, float]:
    start = poly(0.0)
    end = poly(duration)
    low = min(start, end)
    high = max(start, end)
    for root in filter_real_roots(poly.deriv().roots()):
        if 0 < root < duration:
            value = poly(root)
            low = min(low, value)
            high = max(high, value)
    return low, high


def peak_loads(
    values: list[np.ndarray],
    total_time: float,
    bounds: dict[str, tuple[str, float, float, str]],
) -> dict[str, tuple[float, float, float]]:
    peaks = {}
    for index, row in enumerate(values):
        end = values[index + 1][0] if index + 1 < len(values) else total_time
        duration = end - row[0]
        vx = Polynomial(row[1:5]).deriv()
        vy = Polynomial(row[5:9]).deriv()
        omega = Polynomial(row[9:13]).deriv()
        polynomials = {
            "vx": vx,
            "vy": vy,
            "omega": omega,
            "ax": vx.deriv(),
            "ay": vy.deriv(),
            "angular_acceleration": omega.deriv(),
            "speed": vx * vx + vy * vy,
        }
        for key, poly in polynomials.items():
            low, high = polynomial_range(poly, duration)
            _, lower, upper, _ = bounds[key]
            if key == "speed":
                high = np.sqrt(max(0.0, high))
            peak, limit = high, upper
            if key != "speed" and low / lower > high / upper:
                peak, limit = low, lower
            percent = 100 * peak / limit
            if key not in peaks or percent > peaks[key][2]:
                peaks[key] = peak, limit, percent
    return peaks


def visible_extrema(
    x: np.ndarray,
    y: np.ndarray,
    times: np.ndarray | None,
    ranges: list[list[float]],
    connect: np.ndarray | None,
) -> list[tuple[str, list[float]]]:
    finite = np.isfinite(x) & np.isfinite(y)
    visible = finite.copy()
    for data, (low, high) in zip((x, y), ranges):
        visible &= (data >= low) & (data <= high)

    crossing = finite[:-1] & finite[1:] & ~(visible[:-1] & visible[1:])
    if connect is not None:
        crossing &= connect[:-1]
    for data, (low, high) in zip((x, y), ranges):
        crossing &= (np.maximum(data[:-1], data[1:]) >= low) & (
            np.minimum(data[:-1], data[1:]) <= high
        )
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
    points = []
    for data in columns:
        interpolated = data[indices] + fractions * (
            data[indices + 1] - data[indices]
        )
        points.append(np.concatenate((data[visible], interpolated)))
    values = points[1]
    if not values.size:
        return []
    low, high = values.argmin(), values.argmax()
    extrema = [("Minimum", low), ("Maximum", high)]
    if values[low] == values[high]:
        extrema = [("Minimum / Maximum", low)]
    results = []
    for name, index in extrema:
        coordinates = []
        for column in points:
            coordinates.append(column[index])
        results.append((name, coordinates))
    return results


class NumberAxis(pg.AxisItem):
    def tickStrings(
        self, values: list[float], scale: float, spacing: float
    ) -> list[str]:
        labels = []
        for value in values:
            labels.append(format_number(value * scale))
        return labels


def make_axes() -> dict[str, NumberAxis]:
    return {"left": NumberAxis("left"), "bottom": NumberAxis("bottom")}


class PlotPanel(QtWidgets.QWidget):
    def __init__(
        self,
        definition: PlotDefinition,
        style: PlotStyle,
        readout: QtWidgets.QLabel,
    ) -> None:
        super().__init__()
        self.readout = readout
        self.definition = definition
        self.title = definition.title
        self.y_unit = "°" if definition.key == "alpha" else ""
        self.setObjectName(definition.key)
        layout = QtWidgets.QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        heading = QtWidgets.QLabel(self.title)
        font = heading.font()
        font.setPointSize(style.title_font_size)
        font.setBold(True)
        heading.setFont(font)
        layout.addWidget(heading)
        self.plot = pg.PlotWidget(
            background=style.background_color, axisItems=make_axes()
        )
        self.plot.setFixedHeight(
            480 if definition.key == "xy_comparison" else 420
        )
        self.plot.setMinimumWidth(530)
        self.plot.getPlotItem().layout.setContentsMargins(12, 10, 20, 10)
        layout.addWidget(self.plot)
        self.mouse_connection = pg.SignalProxy(
            self.plot.scene().sigMouseMoved,
            rateLimit=30,
            slot=self.mouse_coordinates,
        )
        self.diagram: AbstractPlot
        pen = pg.mkPen("#777777")
        self.crosshair = (
            pg.InfiniteLine(angle=90, pen=pen),
            pg.InfiniteLine(angle=0, pen=pen),
        )

        for line in self.crosshair:
            self.plot.addItem(line, ignoreBounds=True)
            line.hide()

    def clear_coordinates(self) -> None:
        for line in self.crosshair:
            line.hide()
        self.readout.clear()

    def leaveEvent(self, event: QtCore.QEvent) -> None:
        self.clear_coordinates()
        super().leaveEvent(event)

    def mouse_coordinates(self, event: tuple[QtCore.QPointF]) -> None:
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
            f"{self.title}   x = {format_number(point.x())}"
            f"   y = {format_number(point.y())}{self.y_unit}"
        )


class AbstractPlot(ABC):
    def __init__(
        self,
        plot: pg.PlotItem,
        definition: PlotDefinition,
        style: PlotStyle,
        limits: PlotLimits | None = None,
    ) -> None:
        self.plot = plot
        self.definition = definition
        self.style = style
        self.limits = limits
        self.curves: list[
            tuple[PlotData, CurveStyle, pg.ScatterPlotItem | None]
        ] = []
        self.legend: list[str] = []
        self.details: list[str] = []
        self.footer = pg.LabelItem(
            color=style.axis_color, size=f"{style.legend_font_size}pt"
        )
        self.action = None
        self.markers = None
        self.timer = QtCore.QTimer(plot)
        self.timer.setSingleShot(True)
        self.timer.timeout.connect(self.update)
        self.drawn = False

    def draw(self) -> None:
        if self.drawn:
            return
        self.setup_axes()
        layout = self.plot.layout
        layout.addItem(
            self.footer, layout.rowCount(), 0, 1, layout.columnCount()
        )
        self.draw_curves()
        self.draw_limits()
        view = self.plot.getViewBox()
        if self.style.enable_extrema:
            self.markers = pg.ScatterPlotItem(
                size=self.style.extrema_size, pen="w"
            )
            self.markers.setZValue(30)
            self.plot.addItem(self.markers, ignoreBounds=True)
            self.action = view.getMenu(None).addAction("Extrema anzeigen")
            self.action.setCheckable(True)
            self.action.toggled.connect(self.update)
        view.sigRangeChanged.connect(self.schedule)
        view.sigResized.connect(self.schedule)
        self.drawn = True
        self.update()

    @abstractmethod
    def draw_curves(self) -> None:
        pass

    def setup_axes(self) -> None:
        plot = self.plot
        style = self.style
        plot.hideButtons()
        plot.setAspectLocked(self.definition.lock_aspect_ratio)
        plot.getViewBox().setBorder(pg.mkPen(style.axis_color))
        plot.showGrid(x=style.show_grid, y=style.show_grid, alpha=0.2)
        font = QtGui.QFont()
        font.setPointSize(style.tick_font_size)
        for side, text in (
            ("bottom", self.definition.x_label),
            ("left", self.definition.y_label),
        ):
            plot.setLabel(
                side,
                text,
                color=style.axis_color,
                **{
                    "font-size": f"{style.axis_font_size}pt",
                    "font-weight": "bold",
                },
            )
            axis = plot.getAxis(side)
            axis.enableAutoSIPrefix(False)
            axis.setTickFont(font)
            axis.setPen(style.axis_color)
            axis.setTextPen(style.axis_color)
            axis.setStyle(tickTextOffset=8)
        tick_width = QtGui.QFontMetrics(font).horizontalAdvance("-0,0000")
        plot.getAxis("left").setWidth(
            tick_width + 2 * style.axis_font_size + 16
        )
        plot.getAxis("bottom").setHeight(3 * style.axis_font_size + 12)

    def draw_limits(self) -> None:
        if self.limits is None or not self.style.show_limits:
            return
        labels = []
        pen = pg.mkPen(
            self.style.limit_color, width=self.style.line_width, dash=[4, 2.5]
        )
        for title, value in (
            ("Untergrenze", self.limits.lower),
            ("Obergrenze", self.limits.upper),
        ):
            if value is None:
                continue
            line = pg.InfiniteLine(pos=value, angle=0, pen=pen)
            self.plot.addItem(line)
            labels.append(
                f"{title}: {format_number(value)} {self.definition.unit}"
            )
        if labels:
            text = " &nbsp; ".join(labels)
            self.details.append(
                f'<span style="color:{self.style.limit_color}">{text}</span>'
            )

        speed = self.limits.reference_speed
        if speed is not None:
            color = self.style.reference_color
            if speed != self.limits.upper:
                pen = pg.mkPen(color, width=self.style.line_width, dash=[1, 3])
                self.plot.addItem(pg.InfiniteLine(pos=speed, angle=0, pen=pen))
            else:
                color = self.style.limit_color
            text = f"Konstante Geschwindigkeit: {format_number(speed)} m/s"
            self.details.append(f'<span style="color:{color}">{text}</span>')

    def add_curve(self, data: PlotData, style: CurveStyle) -> None:
        pen = pg.mkPen(style.color, width=self.style.line_width)
        self.plot.plot(
            data.x,
            data.y,
            pen=pen,
            connect="auto" if data.connect is None else data.connect,
            antialias=True,
        )
        symbols = None
        if style.symbol:
            symbols = pg.ScatterPlotItem(
                symbol=style.symbol,
                size=self.style.marker_size,
                pen=pen,
                brush=self.style.background_color,
            )
            symbols.setZValue(10)
            self.plot.addItem(symbols, ignoreBounds=True)
        self.curves.append((data, style, symbols))
        if self.style.show_legend and data.name:
            symbol = {"o": "○", "s": "□", "d": "◇", "+": "+"}.get(
                style.symbol, "━"
            )
            label = f"{symbol} {escape(data.name)}"
            self.legend.append(
                f'<span style="color:{style.color}">{label}</span>'
            )

    def schedule(self, *_: object) -> None:
        if not self.timer.isActive():
            self.timer.start(0)

    def update(self) -> None:
        view = self.plot.getViewBox()
        ranges = view.viewRange()
        (left, right), (bottom, top) = ranges
        for data, style, symbols in self.curves:
            if symbols is None:
                continue
            x, y = data.x, data.y
            indices = np.flatnonzero(
                (x >= left) & (x <= right) & (y >= bottom) & (y <= top)
            )
            count = min(max(1, int(view.width() / 80)), indices.size)
            if count:
                positions = (
                    (np.arange(count) + style.symbol_phase)
                    * indices.size
                    / count
                )
                indices = indices[positions.astype(int)]
            symbols.setData(x=x[indices], y=y[indices])
        lines = []
        if self.legend:
            lines.append(" &nbsp; ".join(self.legend))
        lines.extend(self.details)
        if self.markers is not None:
            lines.extend(self.update_extrema(ranges))
        text = "<br>".join(lines)
        if text != self.footer.text:
            self.footer.setText(text)
        self.footer.setVisible(bool(text))

    def update_extrema(self, ranges: list[list[float]]) -> list[str]:
        spots = []
        labels = []
        if self.action.isChecked():
            for data, style, _ in self.curves:
                for label, (px, py, *time) in visible_extrema(
                    data.x, data.y, data.time, ranges, data.connect
                ):
                    spots.append({"pos": (px, py), "brush": style.color})
                    text = (
                        f"{label}: {format_number(py)} {self.definition.unit}"
                    )
                    if time:
                        text += f" bei t = {format_number(time[0])} s"
                    if data.name:
                        text = f"{escape(data.name)}: {text}"
                    labels.append(
                        f'<span style="color:{style.color}">● {text}</span>'
                    )
        self.markers.setData(spots=spots)
        return labels


class SinglePlot(AbstractPlot):
    def __init__(
        self,
        plot: pg.PlotItem,
        definition: PlotDefinition,
        data: PlotData,
        curve_style: CurveStyle,
        style: PlotStyle = DEFAULT_STYLE,
        limits: PlotLimits | None = None,
    ) -> None:
        super().__init__(plot, definition, style, limits)
        self.data = data
        self.curve_style = curve_style

    def draw_curves(self) -> None:
        self.add_curve(self.data, self.curve_style)


class OverlayPlot(AbstractPlot):
    def __init__(
        self,
        plot: pg.PlotItem,
        definition: PlotDefinition,
        curves: list[tuple[PlotData, CurveStyle]],
        style: PlotStyle = DEFAULT_STYLE,
        limits: PlotLimits | None = None,
    ) -> None:
        super().__init__(plot, definition, style, limits)
        self.series = curves

    def draw_curves(self) -> None:
        for data, style in self.series:
            self.add_curve(data, style)


def path_data(
    path: np.ndarray, name: str, times: np.ndarray | None = None
) -> PlotData:
    connect = np.ones(path.shape[:2], dtype=bool)
    connect[:, -1] = False
    x, y = path.reshape(-1, 2).T
    return PlotData(x, y, name, times, connect.ravel())


class PathComparisonPlot(OverlayPlot):
    def __init__(
        self,
        plot: pg.PlotItem,
        definition: PlotDefinition,
        reference: np.ndarray,
        paths: list[tuple[np.ndarray, np.ndarray, str, CurveStyle]],
        style: PlotStyle = DEFAULT_STYLE,
        limits: PlotLimits | None = None,
    ) -> None:
        self.reference = reference
        self.paths = paths
        reference_style = (
            CurveStyle("#454545", "+", 0.95)
            if len(paths) > 1
            else CurveStyle("#1f77b4")
        )
        curves = [(path_data(reference, "Eingabebahn"), reference_style)]
        for path, times, name, curve_style in paths:
            curves.append((path_data(path, name, times), curve_style))
        super().__init__(plot, definition, curves, style, limits)

    def draw_curves(self) -> None:
        super().draw_curves()
        for path, _, name, style in self.paths:
            deviation, endpoints = maximum_path_deviation(self.reference, path)
            color = (
                self.style.deviation_color
                if len(self.paths) == 1
                else style.color
            )
            marker = pg.PlotDataItem(
                endpoints[:, 0],
                endpoints[:, 1],
                pen=pg.mkPen(color, width=self.style.line_width + 1),
                symbol="o",
                symbolSize=self.style.extrema_size,
                symbolPen="w",
                symbolBrush=color,
                antialias=True,
            )
            marker.setZValue(20)
            self.plot.addItem(marker, ignoreBounds=True)
            title = "Max. Abweichung"
            if len(self.paths) > 1:
                title = f"{escape(name)} · {title}"
            distance = escape(format_path_deviation(deviation))
            text = f"● {title}: {distance}"
            self.details.append(f'<span style="color:{color}">{text}</span>')


def make_plot_window(input_file: Path) -> QtWidgets.QMainWindow:
    window = QtWidgets.QMainWindow()
    window.setWindowTitle(Path(input_file).name)
    window.resize(1280, 800)
    font = window.font()
    font.setPointSize(11)
    font.setWeight(QtGui.QFont.Weight.Medium)
    window.setFont(font)
    palette = window.palette()
    palette.setColor(QtGui.QPalette.ColorRole.Window, QtGui.QColor("#242424"))
    palette.setColor(
        QtGui.QPalette.ColorRole.WindowText, QtGui.QColor("#f3f3f3")
    )
    palette.setColor(QtGui.QPalette.ColorRole.Button, QtGui.QColor("#454545"))
    palette.setColor(
        QtGui.QPalette.ColorRole.ButtonText, QtGui.QColor("#f3f3f3")
    )
    window.setPalette(palette)
    return window


def make_plot_grid(
    plot_tab: QtWidgets.QWidget,
) -> tuple[QtWidgets.QGridLayout, QtWidgets.QLabel]:
    layout = QtWidgets.QVBoxLayout(plot_tab)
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
    return grid, readout


def plot_specs(
    limits: PathLimits, include_reference: bool
) -> tuple[
    tuple[list[PlotDefinition], list[PlotDefinition]],
    dict[str, tuple[str, float, float, str]],
]:
    axis_limits = {
        "vx": (
            "X-Geschwindigkeit",
            limits.x_axis_velocity_min,
            limits.x_axis_velocity_max,
            "m/s",
        ),
        "vy": (
            "Y-Geschwindigkeit",
            limits.y_axis_velocity_min,
            limits.y_axis_velocity_max,
            "m/s",
        ),
        "ax": (
            "X-Beschleunigung",
            limits.x_axis_acceleration_min,
            limits.x_axis_acceleration_max,
            "m/s²",
        ),
        "ay": (
            "Y-Beschleunigung",
            limits.y_axis_acceleration_min,
            limits.y_axis_acceleration_max,
            "m/s²",
        ),
        "omega": (
            "Winkelgeschwindigkeit",
            limits.alpha_velocity_min,
            limits.alpha_velocity_max,
            "rad/s",
        ),
        "angular_acceleration": (
            "Winkelbeschleunigung",
            limits.alpha_axis_acceleration_min,
            limits.alpha_axis_acceleration_max,
            "rad/s²",
        ),
    }
    definitions = (
        [
            PlotDefinition("x", "X-Position", "Zeit [s]", "X [m]", "m"),
            PlotDefinition(
                "vx",
                "X-Geschwindigkeit",
                "Zeit [s]",
                "Geschwindigkeit [m/s]",
                "m/s",
            ),
            PlotDefinition(
                "ax",
                "X-Beschleunigung",
                "Zeit [s]",
                "Beschleunigung [m/s²]",
                "m/s²",
            ),
            PlotDefinition(
                "alpha",
                "Winkel",
                "Zeit [s]",
                "Winkel [°]",
                "°",
                curve_style=CurveStyle("#7b3fa1"),
            ),
            PlotDefinition(
                "omega",
                "Winkelgeschwindigkeit",
                "Zeit [s]",
                "Winkelgeschwindigkeit [rad/s]",
                "rad/s",
                curve_style=CurveStyle("#7b3fa1"),
            ),
            PlotDefinition(
                "angular_acceleration",
                "Winkelbeschleunigung",
                "Zeit [s]",
                "Winkelbeschleunigung [rad/s²]",
                "rad/s²",
                curve_style=CurveStyle("#7b3fa1"),
            ),
        ],
        [
            PlotDefinition(
                "y",
                "Y-Position",
                "Zeit [s]",
                "Y [m]",
                "m",
                curve_style=CurveStyle("#d97800"),
            ),
            PlotDefinition(
                "vy",
                "Y-Geschwindigkeit",
                "Zeit [s]",
                "Geschwindigkeit [m/s]",
                "m/s",
                curve_style=CurveStyle("#d97800"),
            ),
            PlotDefinition(
                "ay",
                "Y-Beschleunigung",
                "Zeit [s]",
                "Beschleunigung [m/s²]",
                "m/s²",
                curve_style=CurveStyle("#d97800"),
            ),
            PlotDefinition(
                "xy",
                "X/Y-Bahn",
                "X [m]",
                "Y [m]",
                "m",
                True,
                curve_style=CurveStyle("#25823b"),
            ),
            PlotDefinition(
                "distance",
                "Weglänge",
                "Zeit [s]",
                "Weglänge [m]",
                "m",
                curve_style=CurveStyle("#25823b"),
            ),
            PlotDefinition(
                "speed",
                "Bahngeschwindigkeit",
                "Zeit [s]",
                "Bahngeschwindigkeit [m/s]",
                "m/s",
            ),
            PlotDefinition(
                "acceleration",
                "Bahnbeschleunigung",
                "Zeit [s]",
                "Bahnbeschleunigung [m/s²]",
                "m/s²",
                curve_style=CurveStyle("#d97800"),
            ),
        ],
    )
    if include_reference:
        comparison = PlotDefinition(
            "xy_comparison",
            "Vergleich mit der Eingabebahn",
            "X [m]",
            "Y [m]",
            "m",
            True,
            CurveStyle("#b84c00"),
        )
        definitions[1].insert(4, comparison)
    return definitions, axis_limits


def result_tab(
    results: dict[str, tuple[list[np.ndarray], float, float]],
    limits: PathLimits,
    axis_limits: dict[str, tuple[str, float, float, str]],
) -> QtWidgets.QWidget:
    tab = QtWidgets.QWidget()
    layout = QtWidgets.QVBoxLayout(tab)
    bounds = axis_limits.copy()
    bounds["speed"] = (
        "Bahngeschwindigkeit",
        0.0,
        limits.path_velocity_max,
        "m/s",
    )
    comparison = len(results) > 1
    headers = ["Grösse"]
    loads = []
    summary = QtWidgets.QFormLayout()
    for number, (values, total_time, velocity) in enumerate(
        results.values(), start=1
    ):
        title = f"Variante {number}"
        if comparison:
            headers.append(title)
        summary.addRow(
            title if comparison else "Ergebnis",
            QtWidgets.QLabel(
                f"Gesamtzeit: {format_number(total_time)} s    "
                f"Maximale Geschwindigkeit: {format_number(velocity)} m/s"
            ),
        )
        loads.append(peak_loads(values, total_time, bounds))
    layout.addLayout(summary)
    if not comparison:
        headers.extend(["Grenzwert", "Spitzenwert", "Auslastung"])
    table = QtWidgets.QTableWidget(len(bounds), len(headers))
    table.setHorizontalHeaderLabels(headers)
    table.verticalHeader().hide()
    table.setEditTriggers(
        QtWidgets.QAbstractItemView.EditTrigger.NoEditTriggers
    )
    table.horizontalHeader().setSectionResizeMode(
        QtWidgets.QHeaderView.ResizeMode.Stretch
    )
    group = QtWidgets.QGroupBox("Eingestellte Grenzwerte")
    form = QtWidgets.QFormLayout(group)
    for row, (key, (title, lower, upper, unit)) in enumerate(bounds.items()):
        table.setItem(row, 0, QtWidgets.QTableWidgetItem(title))
        for column, load in enumerate(loads, start=1):
            peak, limit, percent = load[key]
            if not comparison:
                table.setItem(
                    row,
                    1,
                    QtWidgets.QTableWidgetItem(
                        f"{format_number(limit)} {unit}"
                    ),
                )
                table.setItem(
                    row,
                    2,
                    QtWidgets.QTableWidgetItem(
                        f"{format_number(peak)} {unit}"
                    ),
                )
            item = QtWidgets.QTableWidgetItem(f"{format_number(percent)} %")
            if percent > 100 and not np.isclose(
                percent, 100, rtol=0, atol=1e-10
            ):
                item.setForeground(QtGui.QColor("#ef4444"))
            table.setItem(row, column if comparison else 3, item)
        form.addRow(
            title,
            QtWidgets.QLabel(
                f"{format_number(lower)} bis {format_number(upper)} {unit}"
            ),
        )
    layout.addWidget(QtWidgets.QLabel("Maximale Grenzauslastung"))
    layout.addWidget(table)
    if not comparison:
        layout.addWidget(group)
    return tab


def make_plot_tabs(
    values: list[np.ndarray],
    total_time: float,
    optimal_velocity: float,
    limits: PathLimits,
    font: QtGui.QFont,
    reference_path: np.ndarray | None = None,
    style: PlotStyle = DEFAULT_STYLE,
) -> tuple[QtWidgets.QTabWidget, Callable[[], None]]:
    return build_tabs(
        {"single": (values, total_time, optimal_velocity)},
        limits,
        reference_path,
        style,
        False,
    )


def make_variant_comparison(
    results: dict[str, tuple[list[np.ndarray], float, float]],
    limits: PathLimits,
    font: QtGui.QFont,
    reference_path: np.ndarray | None,
    style: PlotStyle = DEFAULT_STYLE,
) -> tuple[QtWidgets.QTabWidget, Callable[[], None]]:
    return build_tabs(
        results,
        limits,
        reference_path,
        replace(style, enable_extrema=False),
        True,
    )


def build_tabs(
    results: dict[str, tuple[list[np.ndarray], float, float]],
    limits: PathLimits,
    reference_path: np.ndarray | None,
    style: PlotStyle,
    comparison: bool,
) -> tuple[QtWidgets.QTabWidget, Callable[[], None]]:
    tabs = QtWidgets.QTabWidget()
    tabs.tabBar().setStyleSheet("QTabBar::tab { padding: 8px 16px; }")
    diagrams = QtWidgets.QWidget()
    tabs.addTab(diagrams, "Diagramme")
    grid, readout = make_plot_grid(diagrams)
    definitions, axis_limits = plot_specs(limits, reference_path is not None)
    if comparison:
        overview = pg.GraphicsLayoutWidget()
        overview.setObjectName("axis_limits_overview")
        overview.setBackground(style.background_color)
        overview.setMinimumSize(1040, 940)
        overview.diagrams = []
        scroll = QtWidgets.QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setWidget(overview)
        tabs.addTab(scroll, "Achsgrenzen")
    tabs.addTab(
        result_tab(results, limits, axis_limits),
        "Ergebnisse" if comparison else "Ergebnis",
    )
    panels = {}
    for column, items in enumerate(definitions):
        for row, definition in enumerate(items):
            panel = PlotPanel(definition, style, readout)
            grid.addWidget(
                panel, row, column, QtCore.Qt.AlignmentFlag.AlignTop
            )
            panels[definition.key] = panel
    grid.setRowStretch(grid.rowCount(), 1)

    drawn = False

    def draw() -> None:
        nonlocal drawn
        if drawn:
            return
        series = []
        paths = []
        reference_speed = None
        for number, (values, total_time, velocity) in enumerate(
            results.values(), start=1
        ):
            times, signals = plot_series(values, total_time, SAMPLE_COUNT)
            name = f"Variante {number}" if comparison else ""
            series.append((times, signals, name))
            if not comparison:
                reference_speed = velocity
            if reference_path is not None:
                path, path_times = sample_calculated_path(values, total_time)
                if comparison:
                    paths.append(
                        (path, path_times, name, VARIANT_STYLES[number - 1])
                    )
                else:
                    paths.append(
                        (
                            path,
                            path_times,
                            "Berechnete Bahn",
                            panels["xy_comparison"].definition.curve_style,
                        )
                    )
        for items in definitions:
            for definition in items:
                curve_style = definition.curve_style
                key = definition.key
                panel = panels[key]
                plot = panel.plot.getPlotItem()
                bounds = None
                if key in axis_limits:
                    _, lower, upper, _ = axis_limits[key]
                    bounds = PlotLimits(lower, upper)
                if key == "speed":
                    bounds = PlotLimits(
                        upper=limits.path_velocity_max,
                        reference_speed=reference_speed,
                    )
                if key == "xy_comparison":
                    panel.diagram = PathComparisonPlot(
                        plot, definition, reference_path, paths, style
                    )
                else:
                    curves = []
                    for index, (times, signals, name) in enumerate(series):
                        x = signals["x"] if key == "xy" else times
                        data = PlotData(x, signals[key], name, times)
                        line_style = (
                            VARIANT_STYLES[index]
                            if comparison
                            else curve_style
                        )
                        curves.append((data, line_style))
                    if comparison:
                        panel.diagram = OverlayPlot(
                            plot, definition, curves, style, bounds
                        )
                    else:
                        data, line_style = curves[0]
                        panel.diagram = SinglePlot(
                            plot,
                            definition,
                            data,
                            line_style,
                            style,
                            bounds,
                        )
                panel.diagram.draw()
        if comparison:
            draw_overview(overview, panels, axis_limits, style)
        drawn = True

    return tabs, draw


def draw_overview(
    overview: pg.GraphicsLayoutWidget,
    panels: dict[str, PlotPanel],
    axis_limits: dict[str, tuple[str, float, float, str]],
    style: PlotStyle,
) -> None:
    compact = replace(
        style, axis_font_size=11, tick_font_size=10, legend_font_size=10
    )
    for index, (key, (title, lower, upper, unit)) in enumerate(
        axis_limits.items()
    ):
        source = panels[key].diagram
        plot = overview.addPlot(
            row=index // 2, col=index % 2, axisItems=make_axes()
        )
        definition = replace(source.definition, y_label=f"{title} [{unit}]")
        diagram = OverlayPlot(
            plot, definition, source.series, compact, source.limits
        )
        overview.diagrams.append(diagram)
        diagram.draw()
        plot.setYRange(lower, upper, padding=0.1)


def save_plot_image(
    widget: pg.GraphicsView, path: Path, diagrams: list[AbstractPlot]
) -> None:
    widget.setFixedSize(EXPORT_WIDTH, EXPORT_HEIGHT)
    widget.setAttribute(QtCore.Qt.WidgetAttribute.WA_DontShowOnScreen)
    widget.show()
    widget.grab()
    for diagram in diagrams:
        diagram.plot.getViewBox().autoRange()
    widget.scene().prepareForPaint()
    widget.grab()
    for diagram in diagrams:
        diagram.update()
    exporter = ImageExporter(widget.scene())
    params = exporter.parameters()
    params.param("width").setValue(
        EXPORT_WIDTH, blockSignal=exporter.widthChanged
    )
    params.param("height").setValue(
        EXPORT_HEIGHT, blockSignal=exporter.heightChanged
    )
    image = exporter.export(toBytes=True)
    if not image.save(str(path), "PNG"):
        raise OSError(
            f"Die Grafik konnte nicht gespeichert werden: {path.name}"
        )


def export_plot_view(
    view: QtWidgets.QWidget, draw: Callable[[], None], directory: Path
) -> int:
    directory.mkdir()
    try:
        draw()
        panels = view.findChildren(PlotPanel)
        for panel in panels:
            save_plot_image(
                panel.plot,
                directory / f"{panel.objectName()}.png",
                [panel.diagram],
            )
        overview = view.findChild(
            pg.GraphicsLayoutWidget, "axis_limits_overview"
        )
        if overview is not None:
            save_plot_image(
                overview,
                directory / "achsgrenzen_uebersicht.png",
                overview.diagrams,
            )
        return len(panels) + int(overview is not None)
    finally:
        view.deleteLater()


def export_plots(
    directory: Path,
    results: dict[str, tuple[list[np.ndarray], float, float]],
    limits: PathLimits,
    font: QtGui.QFont,
    reference_path: np.ndarray | None,
) -> int:
    count = 0
    for number, result in enumerate(results.values(), start=1):
        folder = f"variante_{number}" if len(results) > 1 else "diagramme"
        view, draw = make_plot_tabs(
            *result,
            limits,
            font,
            reference_path,
            replace(DEFAULT_STYLE, enable_extrema=False),
        )
        count += export_plot_view(view, draw, directory / folder)
    if len(results) > 1:
        view, draw = make_variant_comparison(
            results, limits, font, reference_path
        )
        count += export_plot_view(view, draw, directory / "variantenvergleich")
    return count


def add_plot_export_button(
    window: QtWidgets.QMainWindow,
    input_file: Path,
    results: dict[str, tuple[list[np.ndarray], float, float]],
    limits: PathLimits,
    reference_path: np.ndarray | None,
) -> None:
    toolbar = window.addToolBar("Grafikexport")
    toolbar.setMovable(False)
    button = QtWidgets.QPushButton("Grafiken exportieren")
    toolbar.addWidget(button)

    def export() -> None:
        destination = QtWidgets.QFileDialog.getExistingDirectory(
            window,
            "Zielordner für die Grafiken wählen",
            str(Path(input_file).resolve().parent),
        )
        if not destination:
            return

        destination = Path(destination)
        name = f"{Path(input_file).stem}_grafiken"
        button.setEnabled(False)
        try:
            with TemporaryDirectory(
                prefix=".grafiken-", dir=destination
            ) as temporary:
                staging = Path(temporary) / "export"
                staging.mkdir()
                count = export_plots(
                    staging, results, limits, window.font(), reference_path
                )
                output = destination / name
                suffix = 2
                while output.exists():
                    output = destination / f"{name}_{suffix}"
                    suffix += 1
                staging.rename(output)
        except OSError as error:
            QtWidgets.QMessageBox.warning(
                window, "Grafikexport fehlgeschlagen", str(error)
            )
        else:
            QtWidgets.QMessageBox.information(
                window,
                "Grafiken exportiert",
                f"{count} PNG-Dateien gespeichert in:\n{output}",
            )
        finally:
            button.setEnabled(True)

    button.clicked.connect(export)


def show_plots(
    values: list[np.ndarray],
    total_time: float,
    optimal_velocity: float,
    limits: PathLimits,
    input_file: Path,
    reference_path: np.ndarray | None = None,
) -> int:
    app = pg.mkQApp("Bahnplots")
    window = make_plot_window(input_file)
    tabs, draw = make_plot_tabs(
        values,
        total_time,
        optimal_velocity,
        limits,
        window.font(),
        reference_path,
    )
    window.setCentralWidget(tabs)
    add_plot_export_button(
        window,
        input_file,
        {"single": (values, total_time, optimal_velocity)},
        limits,
        reference_path,
    )
    window.show()
    draw()
    return app.exec()


def show_variant_plots(
    results: dict[str, tuple[list[np.ndarray], float, float]],
    limits: PathLimits,
    input_file: Path,
    reference_path: np.ndarray | None = None,
) -> int:
    app = pg.mkQApp("Bahnplots")
    window = make_plot_window(input_file)
    variant_tabs = QtWidgets.QTabWidget()
    window.setCentralWidget(variant_tabs)

    pending_plots = {}
    for number, result in enumerate(results.values(), start=1):
        tabs, draw = make_plot_tabs(
            *result, limits, window.font(), reference_path
        )
        index = variant_tabs.addTab(tabs, f"Variante {number}")
        pending_plots[index] = draw

    comparison, draw = make_variant_comparison(
        results, limits, window.font(), reference_path
    )
    index = variant_tabs.addTab(comparison, "Variantenvergleich")
    pending_plots[index] = draw

    def draw_variant(index: int) -> None:
        draw = pending_plots.pop(index, None)
        if draw is not None:
            draw()

    variant_tabs.currentChanged.connect(draw_variant)
    add_plot_export_button(window, input_file, results, limits, reference_path)
    window.show()
    draw_variant(variant_tabs.currentIndex())
    return app.exec()
