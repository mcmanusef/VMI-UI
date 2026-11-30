"""Live-shared Tk variable bundles for fields that should be the *same*
control across multiple tabs -- not just "same default on next launch", but
literally the same Tk variable, so editing it in one tab updates every tab
that shares it immediately. Each variable is also persisted (via
app_settings) so the shared value survives a restart too.

- make_plot_shared_vars(): the histogram/plot settings HistogramPlotPanel
  needs (log toggles, gamma, per-plot bins/min/max) -- shared between the
  Diagnostics and Monitored Acquisition tabs.
- make_acquisition_shared_vars(): frame time / run duration / save folder /
  metadata -- shared between the Collection parameters and Monitored
  Acquisition tabs (and the metadata subset is reused by the Parameter
  Sweep tab too).

Notes text can't be wired to a Tk variable the way Entry/Scale fields can
(tk.Text has no textvariable), so it's handled separately: load_notes() /
save_notes() persist the last text, but each tab keeps its own Text widget
rather than being live-mirrored keystroke for keystroke.
"""
import datetime
import qtk as tk

import app_settings
import chip_correction
import chip_layout
import platform_paths
from cluster_timing import DEFAULT_MODE as CLUSTER_TIMING_DEFAULT_MODE
from cluster_timing import MODE_SETTINGS_KEY as CLUSTER_TIMING_MODE_KEY
from plot_panel import DEFAULT_HIST_SETTINGS, ROTATION_DEFAULTS
from tpx_processing import DEFAULT_MIN_CLUSTER_SIZE, MIN_CLUSTER_SIZE_KEY

_LOG_KEYS = (
    "log_pixel_var",
    "log_cluster_var",
    "log_counts_var",
    "log_itof_var",
    "log_cluster_t_var",
    "log_etof_var",
    "log_etof_corr_var",
)


def sync_cluster_plot_defaults(shared):
    """Brings the default cluster plot range and rotation centre in line
    with the canvas cluster positions span right now (it grows by the
    inter-chip gap while the seam correction is on), and moves the shared
    fields along with them -- unless the user has set a field to something
    other than a default."""
    layout = chip_layout.get_active_layout()
    width, height = chip_correction.cluster_canvas(layout)
    targets = (
        (DEFAULT_HIST_SETTINGS["cluster"], "max", shared["hist_vars"]["cluster"]["max"],
         max(width, height), float(layout.size)),
        (ROTATION_DEFAULTS, "cx", shared["rotation_vars"]["cx"], width / 2, layout.width / 2),
        (ROTATION_DEFAULTS, "cy", shared["rotation_vars"]["cy"], height / 2, layout.height / 2),
    )
    for defaults, field, var, new, plain in targets:
        old = defaults[field]
        defaults[field] = new
        try:
            current = float(str(var.get()).strip())
        except ValueError:
            continue
        at_default = any(abs(current - value) < 1e-6 for value in (old, plain))
        if at_default and abs(current - new) >= 1e-6:
            var.set(f"{new:g}")


def make_plot_shared_vars(master):
    shared = {
        name: app_settings.persistent_var(master, tk.BooleanVar, f"plot.{name}", False)
        for name in _LOG_KEYS
    }
    shared["gamma_var"] = app_settings.persistent_var(master, tk.DoubleVar, "plot.gamma", 1.0)
    shared["gamma_label_var"] = tk.StringVar(master, value=f"{shared['gamma_var'].get():.2f}")

    hist_vars = {}
    for key, cfg in DEFAULT_HIST_SETTINGS.items():
        hist_vars[key] = {
            "bins": app_settings.persistent_var(master, tk.StringVar, f"plot.{key}.bins", str(int(cfg["bins"]))),
            "min": app_settings.persistent_var(master, tk.StringVar, f"plot.{key}.min", f"{cfg['min']:g}"),
            "max": app_settings.persistent_var(master, tk.StringVar, f"plot.{key}.max", f"{cfg['max']:g}"),
        }
    shared["hist_vars"] = hist_vars
    # Whether a panel built with etof_correlation=True shows its x / y vs
    # e-ToF maps.
    shared["show_etof_corr_var"] = app_settings.persistent_var(master, tk.BooleanVar, "plot.show_etof_corr", False)
    shared["etof_walk_corr_var"] = app_settings.persistent_var(master, tk.BooleanVar, "plot.etof_walk_corr", False)
    # Cluster x / y rotation: the plot panels' cluster and x / y vs e-ToF
    # maps, and the Coincidence tab's uncalibrated x / y columns.
    shared["rotation_vars"] = {
        field: app_settings.persistent_var(master, tk.StringVar, f"plot.rotation.{field}", f"{value:g}")
        for field, value in ROTATION_DEFAULTS.items()
    }
    sync_cluster_plot_defaults(shared)
    # Not a plot setting, but every tab with a plot panel clusters, and
    # sharing it here keeps their "Min cluster size" fields in step.
    shared["min_cluster_size_var"] = app_settings.persistent_var(
        master, tk.StringVar, MIN_CLUSTER_SIZE_KEY, str(DEFAULT_MIN_CLUSTER_SIZE)
    )
    # Likewise the estimator a cluster timing calibration (.npz) is applied with.
    shared["cluster_timing_mode_var"] = app_settings.persistent_var(
        master, tk.StringVar, CLUSTER_TIMING_MODE_KEY, CLUSTER_TIMING_DEFAULT_MODE
    )
    return shared


def min_cluster_size_var(master, plot_shared_vars=None):
    """The shared "Min cluster size" field's variable, or (for a tab built
    without shared vars) its own one backed by the same saved setting."""
    shared = (plot_shared_vars or {}).get("min_cluster_size_var")
    if shared is not None:
        return shared
    return app_settings.persistent_var(master, tk.StringVar, MIN_CLUSTER_SIZE_KEY, str(DEFAULT_MIN_CLUSTER_SIZE))


def cluster_timing_mode_var(master, plot_shared_vars=None):
    """The shared "Cluster timing mode" field's variable, or (for a tab built
    without shared vars) its own one backed by the same saved setting."""
    shared = (plot_shared_vars or {}).get("cluster_timing_mode_var")
    if shared is not None:
        return shared
    return app_settings.persistent_var(
        master, tk.StringVar, CLUSTER_TIMING_MODE_KEY, CLUSTER_TIMING_DEFAULT_MODE
    )


def _default_shared_save_folder():
    return platform_paths.dated_data_folder("acquisition")


def make_acquisition_shared_vars(master):
    return {
        "frame_time_var": app_settings.persistent_var(master, tk.StringVar, "acq.frame_time", "1"),
        # 0 means "run until stopped" on Monitored Acquisition, but Collection
        # parameters requires a positive duration -- default to a value valid
        # for both rather than either tab's own default.
        "run_duration_var": app_settings.persistent_var(master, tk.StringVar, "acq.run_duration", "10"),
        "save_folder_var": app_settings.persistent_var(
            master, tk.StringVar, "acq.save_folder", _default_shared_save_folder()
        ),
        "target_var": app_settings.persistent_var(master, tk.StringVar, "acq.target", ""),
        "target_pressure_var": app_settings.persistent_var(master, tk.StringVar, "acq.target_pressure", ""),
        "background_pressure_var": app_settings.persistent_var(master, tk.StringVar, "acq.background_pressure", ""),
        "power_var": app_settings.persistent_var(master, tk.StringVar, "acq.power", ""),
        "spot_size_var": app_settings.persistent_var(master, tk.StringVar, "acq.spot_size", ""),
        "polarization_var": app_settings.persistent_var(master, tk.StringVar, "acq.polarization", ""),
        "wavelength_var": app_settings.persistent_var(master, tk.StringVar, "acq.wavelength", ""),
    }


def load_notes():
    return app_settings.get("acq.notes", "")


def save_notes(text):
    app_settings.set("acq.notes", text)


def wire_notes_widget(text_widget):
    """Load the persisted notes into `text_widget` and save back to
    app_settings whenever it changes (debounced via <FocusOut> and a Modified
    flag so we don't write on every keystroke)."""
    text_widget.insert("1.0", load_notes())

    def _on_modified(_event=None):
        if text_widget.edit_modified():
            save_notes(text_widget.get("1.0", "end-1c"))
            text_widget.edit_modified(False)

    text_widget.bind("<FocusOut>", _on_modified)
