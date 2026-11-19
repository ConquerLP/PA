"""Display the calculated trajectory and its timing in a desktop window."""

from collections.abc import Callable, Mapping
import tkinter as tk
from tkinter import ttk

import numpy as np


def show_plots(
    splines: Mapping[str, tuple[Callable, Callable, Callable]],
    segment_times: np.ndarray,
    vmax: float,
) -> None:
    """Display position, velocity and acceleration splines for x, y and alpha."""
    from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
    from matplotlib.figure import Figure

    samples = [
        np.linspace(start, end, 50, endpoint=False)
        for start, end in zip(segment_times[:-1], segment_times[1:])
    ]
    times = np.concatenate([*samples, segment_times[-1:]])
    figure = Figure(figsize=(9, 14), dpi=100, layout="constrained")
    axes = figure.subplots(5, 2).ravel()
    plot_groups = (
        ("x", "X", "m", (0, 2, 4)),
        ("y", "Y", "m", (1, 3, 5)),
        ("alpha", "α", "rad", (6, 8, 7)),
    )
    quantities = ("Position", "Geschwindigkeit", "Beschleunigung")
    for key, label, unit, indices in plot_groups:
        for order, (spline, index) in enumerate(zip(splines[key], indices)):
            axis = axes[index]
            units = (unit, f"{unit}/s", f"{unit}/s²")
            axis.plot(times, spline(times))
            axis.set(title=f"{label} – {quantities[order]}",
                     xlabel="Zeit [s]", ylabel=f"[{units[order]}]")
            axis.grid(alpha=0.25)

    path_axis = axes[9]
    path_axis.plot(splines["x"][0](times), splines["y"][0](times))
    path_axis.set(title="X/Y-Bahn", xlabel="X [m]", ylabel="Y [m]", aspect="equal")
    path_axis.grid(alpha=0.25)

    window = tk.Tk()
    window.title("Bahnplots und Ergebnisse")
    window.geometry("960x760")
    window.protocol("WM_DELETE_WINDOW", window.quit)
    try:
        tabs = ttk.Notebook(window)
        tabs.pack(fill="both", expand=True)
        plots = ttk.Frame(tabs)
        results = ttk.Frame(tabs, padding=12)
        tabs.add(plots, text="Plots")
        tabs.add(results, text="Ergebnisse")

        viewport = tk.Canvas(plots, highlightthickness=0)
        scrollbar = ttk.Scrollbar(plots, orient="vertical", command=viewport.yview)
        viewport.configure(yscrollcommand=scrollbar.set)
        scrollbar.pack(side="right", fill="y")
        viewport.pack(side="left", fill="both", expand=True)
        figure_canvas = FigureCanvasTkAgg(figure, master=viewport)
        plot_widget = figure_canvas.get_tk_widget()
        plot_item = viewport.create_window(0, 0, anchor="nw", window=plot_widget)
        viewport.bind("<Configure>", lambda event: viewport.itemconfigure(
            plot_item, width=event.width
        ))
        plot_widget.bind("<Configure>", lambda event: viewport.configure(
            scrollregion=viewport.bbox("all")
        ), add="+")
        plot_widget.bind("<MouseWheel>", lambda event: viewport.yview_scroll(
            -int(event.delta / 120), "units"
        ))
        figure_canvas.draw()

        ttk.Label(results, text=f"vmax = {vmax:.9g} m/s").pack(anchor="w")
        ttk.Label(results, text=f"Gesamtzeit = {segment_times[-1]:.9g} s").pack(anchor="w")
        window.mainloop()
    finally:
        window.destroy()
