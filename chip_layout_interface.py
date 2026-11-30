"""Hardware tab: where each Timepix3 chip sits on the detector image and
which way it faces (see chip_layout.py). Every decode -- Monitored
Acquisition, Analysis > conversion, "tpx to h5", Diagnostics, Timewalk
Calibration, Parameter Sweep -- places pixel hits with the layout saved
here, via chip_layout.get_active_layout(). Also switches on the optional
multi-chip corrections (see chip_correction.py).
"""
import qtk as tk
from qtk import ttk, messagebox

import app_settings
import chip_correction
import chip_layout
import ui_style


class ChipLayoutInterface(ttk.Frame):
    """Pure configuration -- the layout is saved the moment it changes."""

    def __init__(self, parent, server_var=None, on_correction_change=None, **kwargs):
        super().__init__(parent, **kwargs)
        self._server_var = server_var
        self._summary_var = tk.StringVar(self)
        self._seam_var = app_settings.persistent_var(self, tk.BooleanVar, chip_correction.SEAM_KEY, False)
        self._gap_x_var = app_settings.persistent_var(
            self, tk.StringVar, chip_correction.GAP_X_KEY, str(chip_correction.DEFAULT_GAP_X)
        )
        self._gap_y_var = app_settings.persistent_var(
            self, tk.StringVar, chip_correction.GAP_Y_KEY, str(chip_correction.DEFAULT_GAP_Y)
        )
        self._time_offsets_var = app_settings.persistent_var(
            self, tk.BooleanVar, chip_correction.TIME_OFFSETS_KEY, False
        )
        self._offsets_var = tk.StringVar(self)
        # Called when the seam correction or the layout changes what cluster
        # positions span (the app re-syncs the default cluster plot range).
        if on_correction_change is not None:
            for var in (self._seam_var, self._gap_x_var, self._gap_y_var):
                var.trace_add("write", lambda *_: on_correction_change())
        self._on_correction_change = on_correction_change
        self._build_ui()
        self._show(chip_layout.get_active_layout())
        self._refresh_offsets()

    def _build_ui(self):
        page = ui_style.build_page_layout(self)

        ui_style.add_note(
            page, 0,
            "How the chips of a multi-chip detector tile one image.",
            tip="Each chip's tile position and orientation, as Serval reports them. Fetch it from "
                "Serval whenever the detector or Serval's rotate/flip setting changes.\n\n"
                "Pixel and cluster maps span the whole image, so set their range to 0 to the image "
                "size.\n\n"
                "Files already converted keep the layout they were converted with.",
        )

        section = ui_style.build_section(page, 1, "Current Layout")
        ttk.Label(section, textvariable=self._summary_var, justify="left", font=("TkFixedFont", 9)).grid(
            row=0, column=0, columnspan=2, sticky="w", pady=4
        )
        ui_style.build_button_bar(section, 1, [
            ("Fetch from Serval", self._fetch),
            ("Single Chip", lambda: self._apply(chip_layout.single_chip_layout())),
            ("Restore Built-in Default", lambda: self._apply(chip_layout.default_layout())),
        ], columnspan=2)

        fixes = ui_style.build_section(page, 2, "Multi-chip Corrections")
        ui_style.add_note(
            fixes, 0,
            "Optional fixes for a multi-chip detector; no effect on a single chip.",
            tip="Seam correction: puts the physical gap between neighbouring chips back into cluster "
                "positions. Chips beyond a seam move out by the gap, and the pixels facing the seam, "
                "which collect charge from about twice the normal area, sit at the centre of that "
                "area. Cluster positions then run to the image size plus the gap (514.5 x 514.2 on a "
                "quad with the default gaps), and the default cluster plot range follows. Pixel maps keep "
                "their pixel grid; the seam rows and columns are scaled down by 1 + gap / 2 instead."
                "\n\n"
                "Chip time offsets: each chip's ToA has its own offset, which changes every time an "
                "acquisition starts. It is measured from clusters that fall across a chip boundary "
                "and subtracted from the pixel times before cluster times are computed -- once per "
                "acquisition (raw files sharing a folder and a name up to the running number). A "
                "file with too few such clusters is left uncorrected until one of its acquisition's "
                "files has enough.\n\n"
                "Both apply from the next file decoded, and change cluster positions / times, so "
                "calibrations fitted without them need refitting. Files already converted keep what "
                "they were converted with (recorded in the cv4).",
        )
        ttk.Checkbutton(
            fixes, text="Seam correction: put the inter-chip gap back into cluster positions",
            variable=self._seam_var,
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ui_style.add_form_row(fixes, 2, "Gap along x (px):", ttk.Entry(fixes, textvariable=self._gap_x_var, width=10))
        ui_style.add_form_row(fixes, 3, "Gap along y (px):", ttk.Entry(fixes, textvariable=self._gap_y_var, width=10))
        ttk.Checkbutton(
            fixes, text="Chip time offsets: measure and subtract per acquisition",
            variable=self._time_offsets_var,
        ).grid(row=4, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ttk.Label(fixes, textvariable=self._offsets_var, justify="left", font=("TkFixedFont", 9)).grid(
            row=5, column=0, columnspan=2, sticky="w", pady=4
        )

    def _refresh_offsets(self):
        """Keeps the last measured chip time offsets on show (they are
        measured on worker threads, whenever a file is clustered)."""
        text = chip_correction.describe_last_estimate()
        if text != self._offsets_var.get():
            self._offsets_var.set(text)
        self.after(2000, self._refresh_offsets)

    def _server_url(self):
        url = self._server_var.get().strip() if self._server_var is not None else ""
        url = url or "http://localhost:8080"
        return url if url.startswith(("http://", "https://")) else f"http://{url}"

    def _fetch(self):
        try:
            layout = chip_layout.fetch_from_serval(self._server_url())
        except Exception as exc:
            messagebox.showerror("Fetch failed", f"Could not read the layout from Serval: {exc}", parent=self)
            return
        self._apply(layout)

    def _apply(self, layout):
        chip_layout.set_active_layout(layout)
        self._show(layout)
        if self._on_correction_change is not None:
            self._on_correction_change()

    def _show(self, layout):
        self._summary_var.set(layout.describe())
