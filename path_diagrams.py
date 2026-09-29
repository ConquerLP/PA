import math

import matplotlib.pyplot as plt
from matplotlib.path import Path
from matplotlib.patches import PathPatch

from path_optimizer import polynomial_value, polynomial_first_derivative


def bezier_values(poly, duration):
    # Exact cubic Bezier representation: no sampling of the path is needed.
    start = poly.a
    end = polynomial_value(poly, duration)
    return (start, start + poly.b * duration / 3.0,
            end - polynomial_first_derivative(poly, duration) * duration / 3.0,
            end)


def add_curve(axis, horizontal, vertical, color):
    vertices = list(zip(horizontal, vertical))
    path = Path(vertices, [Path.MOVETO, Path.CURVE4, Path.CURVE4, Path.CURVE4])
    axis.add_patch(PathPatch(path, fill=False, color=color, linewidth=1.6))


def create_diagrams(result, total_length, inputfile=""):
    figure, axes = plt.subplots(2, 2, figsize=(12, 8), layout="constrained")
    figure.canvas.manager.set_window_title(str(inputfile).replace("\\", "/").rsplit("/", 1)[-1])
    figure.suptitle(f"Total time: {result.total_time:.3f} s, Max velocity: {result.velocity:.3f} m/s, Feed: {result.velocity * 1000.0 * 60.0:.3f} mm/min, Total length: {total_length:.3f} m")
    x_axis, y_axis, position_axis, alpha_axis = axes.flat
    for i, segment in enumerate(result.segments):
        end = (result.segments[i + 1].tb
               if i + 1 < len(result.segments) else result.total_time)
        duration = end - segment.tb
        times = (segment.tb, segment.tb + duration / 3.0,
                 segment.tb + 2.0 * duration / 3.0, end)
        x = bezier_values(segment.x, duration)
        y = bezier_values(segment.y, duration)
        # Sampling is only for rendering atan2, never for optimization.
        plot_times = [duration*j/80 for j in range(81)]
        alpha = [math.degrees(segment.alpha.value(t)) for t in plot_times]
        add_curve(x_axis, times, x, "tab:blue")
        add_curve(y_axis, times, y, "tab:orange")
        alpha_axis.plot([segment.tb+t for t in plot_times], alpha, color="tab:purple")
        add_curve(position_axis, x, y, "tab:green")
    for axis, title, label in ((x_axis, "x(t)", "x [m]"),
                               (y_axis, "y(t)", "y [m]"),
                               (alpha_axis, "alpha(t)", "alpha [°/deg]")):
        axis.set(title=title, xlabel="time [s]", ylabel=label)
        axis.autoscale_view()
        axis.set_xlim(0.0, result.total_time)
        axis.grid(True, alpha=0.3)
    position_axis.set(title="p(t) = (x(t), y(t))", xlabel="x [m]", ylabel="y [m]")
    position_axis.autoscale_view()
    position_axis.set_aspect("equal", adjustable="datalim")
    position_axis.grid(True, alpha=0.3)
    # Time labels indicate direction and progress along the parametric curve.
    for fraction in (0.0, 0.25, 0.5, 0.75, 1.0):
        time = fraction * result.total_time
        segment = result.segments[0]
        for candidate in result.segments:
            if candidate.tb > time:
                break
            segment = candidate
        local_time = time - segment.tb
        x = polynomial_value(segment.x, local_time)
        y = polynomial_value(segment.y, local_time)
        position_axis.plot(x, y, "o", color="tab:green", markersize=4)
        position_axis.annotate(f"{time:.3f} s", (x, y),
                               xytext=(6, 6), textcoords="offset points")
    return figure


def show_diagrams(result, total_length, inputfile=""):
    create_diagrams(result, total_length, inputfile)
    plt.show()
