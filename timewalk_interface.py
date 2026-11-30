import pathlib
import threading
import time
from queue import Queue, Empty

import numpy as np
import qtk as tk
from qtk import ttk, filedialog, messagebox, grid_into

import pyqtgraph as pg
from PyQt5 import QtCore

import app_settings
import fit_cluster_timing
import platform_paths
import serval_client
import tdc_mapping
import ui_style
from qt_plots import hist_to_rgba, mpl_color, ZoomFocusViewBox
from timewalk import DEFAULT_CORRECTION_PATH, TimewalkCorrection, generate_correction
from tpx_processing import decode_tpx3, classify_tdcs, assign_to_pulses, pixel_times_on_tdc_clock


DEFAULT_TEMP_DIR = str(platform_paths.SCRATCH_ROOT / "serval_timewalk")
# Serval names this tab's files <prefix><time>..., and only those are read or
# cleaned up, so the temp folder can be any folder.
FILE_PREFIX = "twcal"
FILE_GLOB = f"{FILE_PREFIX}*.tpx3"
# Frames captured for a cluster timing fit from the live acquisition go in
# their own subfolder of the temp folder, under their own prefix, and stay
# there until the next such fit.
FIT_SUBDIR = "cluster_fit"
FIT_PREFIX = "ctfit"
FIT_GLOB = f"{FIT_PREFIX}*.tpx3"
# A live fit gives up after this many frames in a row that wrote no file.
FIT_MAX_EMPTY_FRAMES = 5

SOURCE_LIVE = "live"
SOURCE_FILES = "files"


class TimewalkInterface(ttk.Frame):
    """Accumulates a 2D histogram of pixel (ToT, t) across frames and fits a
    time-walk correction from it: t should not depend on ToT, so any
    ToT-dependent drift of the hit-time ridge is walk to correct out. The
    correction is anchored to ~0 at the high-ToT end (those hits are least
    affected and should stay essentially unchanged), then saved to a JSON
    file that the Diagnostics / Monitored Acquisition tabs can load and
    apply to pixel times before clustering.

    The "Cluster timing fit" section instead fits a cluster timing
    calibration (.npz, see cluster_timing.py) from raw files with an e-ToF
    (or i-ToF) reference, in the background -- the same fit as
    fit_cluster_timing.py on the command line.

    Both read the one "Data source": the live acquisition (frames taken
    from Serval) or a raw .tpx3 file / a folder of them. Live, Start
    accumulates frame after frame until stopped and the fit first captures
    its own frames; from a file or folder, Start reads every file once and
    the fit reads them directly.
    """

    def __init__(self, parent, server_var=None, coordinator=None, **kwargs):
        super().__init__(parent, **kwargs)

        self._server_var = server_var
        self._fallback_server_var = tk.StringVar(self, value="http://localhost:8080")
        self._coordinator = coordinator
        if coordinator is not None:
            coordinator.register(self)

        # Loaded from whatever was last saved via the "Save current as
        # default" button (next to the tab bar); untouched until then.
        self.frame_rate_var = tk.StringVar(self, value=app_settings.get("timewalk.frame_rate", "10"))
        self.max_packets_var = tk.StringVar(self, value=app_settings.get("timewalk.max_packets", "10000"))
        self.temp_dir_var = tk.StringVar(self, value=app_settings.get("timewalk.temp_dir", DEFAULT_TEMP_DIR))
        # The defaults carry over the settings these two replaced: the "Use
        # test file" checkbox + file, and the cluster timing fit's own folder.
        self.source_var = tk.StringVar(self, value=app_settings.get(
            "timewalk.source", SOURCE_FILES if app_settings.get("timewalk.use_test_file", False) else SOURCE_LIVE,
        ))
        self.source_path_var = tk.StringVar(self, value=app_settings.get(
            "timewalk.source_path",
            app_settings.get("timewalk.ct_raw_folder", "") or app_settings.get("timewalk.test_file", ""),
        ))
        self.status_var = tk.StringVar(self, value="Idle")

        self.tot_bins_var = tk.StringVar(self, value=app_settings.get("timewalk.tot_bins", "256"))
        self.tot_min_var = tk.StringVar(self, value=app_settings.get("timewalk.tot_min", "0"))
        self.tot_max_var = tk.StringVar(self, value=app_settings.get("timewalk.tot_max", "1024"))
        self.t_bins_var = tk.StringVar(self, value=app_settings.get("timewalk.t_bins", "500"))
        self.t_min_var = tk.StringVar(self, value=app_settings.get("timewalk.t_min", "0"))
        self.t_max_var = tk.StringVar(self, value=app_settings.get("timewalk.t_max", "1000"))
        self.min_counts_var = tk.StringVar(self, value=app_settings.get("timewalk.min_counts", "20"))
        self.anchor_frac_var = tk.StringVar(self, value=app_settings.get("timewalk.anchor_frac", "10"))
        self.log_color_var = tk.BooleanVar(self, value=app_settings.get("timewalk.log_color", True))

        self.correction_path_var = tk.StringVar(
            self, value=app_settings.get("timewalk.correction_path", str(DEFAULT_CORRECTION_PATH))
        )
        self.correction_info_var = tk.StringVar(self, value="No correction generated yet.")

        self.ct_out_var = tk.StringVar(self, value=app_settings.get("timewalk.ct_out", ""))
        self.ct_max_files_var = tk.StringVar(self, value=app_settings.get("timewalk.ct_max_files", "24"))
        self.ct_reference_var = tk.StringVar(self, value=app_settings.get("timewalk.ct_reference", "etof"))
        self.ct_mapping_var = tk.StringVar(self, value=app_settings.get("timewalk.ct_mapping", "active"))
        self.ct_info_var = tk.StringVar(self, value="No cluster timing fit run yet.")
        self._fit_thread = None
        self._fit_stop = threading.Event()
        self._fit_queue: Queue = Queue()
        # True while a live cluster timing fit is taking its frames from
        # Serval (set here, cleared by the fit thread).
        self._fit_capturing = False
        # Whether the last accumulation started was a live one, i.e. whether
        # Stop has a Serval measurement to end.
        self._last_run_live = True

        self._stop_event = threading.Event()
        self._queue: Queue = Queue()
        self._worker = None
        self._temp_dir = None

        self._hist2d = None
        self._tot_edges = None
        self._t_edges = None
        self._correction = None

        self._build_ui()
        self._poll_queue()
        self._redraw()

    # ---- UI construction --------------------------------------------------

    def _build_ui(self):
        sidebar, main = ui_style.build_sidebar_layout(self)
        main.rowconfigure(0, weight=1)
        # Trailing empty row keeps content packed at the top as sections
        # collapse (see Monitored Acquisition).
        sidebar.rowconfigure(7, weight=1)

        ui_style.build_button_bar(sidebar, 0, [
            ("Start", self.start),
            ("Stop", self.stop),
            ("Reset Accumulation", self.reset_accumulation),
        ])
        self._status_block = ui_style.StatusBlock(sidebar, 1, self.status_var)

        source = ui_style.build_section(sidebar, 2, "Data source")
        ttk.Radiobutton(
            source, text="Live acquisition", value=SOURCE_LIVE, variable=self.source_var
        ).grid(row=0, column=0, columnspan=2, sticky="w")
        ttk.Radiobutton(
            source, text="Raw file or folder", value=SOURCE_FILES, variable=self.source_var
        ).grid(row=1, column=0, columnspan=2, sticky="w", pady=(4, 0))
        ui_style.build_path_field(source, self.source_path_var).grid(
            row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0)
        )
        ui_style.build_button_bar(
            source, 3, [("Choose File...", self._browse_source_file), ("Choose Folder...", self._browse_source_folder)],
            pady=(4, 4), columnspan=2,
        )
        ui_style.add_form_row(
            source, 4, "Max packets per file:", ttk.Entry(source, textvariable=self.max_packets_var, width=18)
        )
        ui_style.add_note(
            source, 5, "Used by Start and by Fit Cluster Timing.",
            tip="Live acquisition: Start accumulates frames from Serval until stopped, and Fit Cluster "
                "Timing first captures its own frames (as many as “Files to use”).\n\n"
                "Raw file or folder: Start reads the .tpx3 file, or every .tpx3 file in the folder and "
                "its subfolders, once; Fit Cluster Timing fits from the same files.\n\n"
                "Max packets per file limits how much of each file or frame goes into the histogram "
                "(0 = all of it). The cluster timing fit always reads whole files.",
        )

        params = ui_style.build_section(sidebar, 3, "Live acquisition parameters")
        ui_style.add_form_row(
            params, 0, "Frame rate (fps):", ttk.Entry(params, textvariable=self.frame_rate_var, width=18)
        )
        ui_style.add_form_row(
            params, 1, "Temp folder:", ui_style.build_path_field(params, self.temp_dir_var, self._browse_temp_dir),
        )
        ui_style.add_note(
            params, 2, f"Older {FILE_PREFIX}*.tpx3 files here are deleted.",
            tip=f"Serval writes each frame here as {FILE_PREFIX}*.tpx3; older {FILE_PREFIX}*.tpx3 files "
                "in it are deleted as new ones arrive. Other files are left alone.\n\n"
                f"Frames captured for a cluster timing fit go in its {FIT_SUBDIR} subfolder as "
                f"{FIT_PREFIX}*.tpx3 and are kept until the next live fit replaces them.",
        )

        # Set-once bins/bounds start collapsed, same as the plot panel's.
        hist = ui_style.build_section(sidebar, 4, "Histogram bins / bounds", collapsed=True, columns_stretch=None)
        ttk.Label(hist, text="Axis").grid(row=0, column=0, sticky="w", padx=(6, 4), pady=(4, 2))
        ttk.Label(hist, text="Bins").grid(row=0, column=1, pady=(4, 2))
        ttk.Label(hist, text="Min").grid(row=0, column=2, pady=(4, 2))
        ttk.Label(hist, text="Max").grid(row=0, column=3, pady=(4, 2))
        axes = [
            ("ToT", self.tot_bins_var, self.tot_min_var, self.tot_max_var),
            ("t (ns)", self.t_bins_var, self.t_min_var, self.t_max_var),
        ]
        for row_idx, (label, *field_vars) in enumerate(axes, start=1):
            bottom_pad = 4 if row_idx == len(axes) else 1
            ttk.Label(hist, text=label).grid(row=row_idx, column=0, sticky="w", padx=(6, 4), pady=(1, bottom_pad))
            for col, var in enumerate(field_vars, start=1):
                ttk.Entry(hist, textvariable=var, width=9).grid(row=row_idx, column=col, padx=2, pady=(1, bottom_pad))
        ttk.Checkbutton(hist, text="Log color scale", variable=self.log_color_var, command=self._redraw).grid(
            row=len(axes) + 1, column=0, columnspan=4, sticky="w", padx=(6, 0), pady=(4, 0)
        )

        fit = ui_style.build_section(sidebar, 5, "Correction fit")
        ui_style.add_form_row(
            fit, 0, "Min counts per column:", ttk.Entry(fit, textvariable=self.min_counts_var, width=18)
        )
        ui_style.add_form_row(
            fit, 1, "Anchor top % of ToT:", ttk.Entry(fit, textvariable=self.anchor_frac_var, width=18)
        )
        ui_style.build_button_bar(
            fit, 2, [("Generate Correction", self.generate_correction)], pady=(4, 6), columnspan=2
        )
        ui_style.add_form_row(fit, 3, "Correction file:", ui_style.build_path_field(fit, self.correction_path_var))
        ui_style.build_button_bar(
            fit, 4, [("Save As...", self.save_correction), ("Load...", self.load_correction)],
            pady=(4, 6), columnspan=2,
        )
        ui_style.add_note(fit, 5, textvariable=self.correction_info_var)

        ct = ui_style.build_section(sidebar, 6, "Cluster timing fit", pady=0)
        ui_style.add_note(
            ct, 0,
            "Fits a cluster timing calibration (.npz) from the data source.",
            tip="Uses the e-ToF (or i-ToF) TDC as each electron's reference time. Half the chosen "
                "files are fitted, the other half check the result (a single file is fitted with no "
                "check). With the live acquisition as the source, “Files to use” frames are captured "
                "first. Load the .npz in a tab's time-walk field to use it.",
        )
        ui_style.add_form_row(
            ct, 1, "Output (.npz):", ui_style.build_path_field(ct, self.ct_out_var, self._browse_ct_out),
        )
        ui_style.add_form_row(ct, 2, "Files to use:", ttk.Entry(ct, textvariable=self.ct_max_files_var, width=18))
        ui_style.add_form_row(ct, 3, "Reference:", ttk.Combobox(
            ct, textvariable=self.ct_reference_var, values=("etof", "itof"), state="readonly", width=16,
        ))
        ui_style.add_form_row(ct, 4, "TDC mapping:", ttk.Combobox(
            ct, textvariable=self.ct_mapping_var, values=fit_cluster_timing.TDC_MAPPING_CHOICES,
            state="readonly", width=16,
        ))
        ui_style.add_note(
            ct, 5,
            "TDC mapping: active or the built-in default.",
            tip="active = the tdc mapping Hardware tab. default = the built-in FPGA-TDC scheme "
                "(needed for older data).",
        )
        self._ct_buttons = ui_style.build_button_bar(
            ct, 6, [("Fit Cluster Timing", self.fit_cluster_timing), ("Cancel Fit", self.cancel_cluster_timing_fit)],
            pady=(4, 6), columnspan=2,
        )
        ui_style.add_note(ct, 7, textvariable=self.ct_info_var)

        self._glw = pg.GraphicsLayoutWidget()
        self._plot_hist = self._glw.addPlot(row=0, col=0, viewBox=ZoomFocusViewBox())
        self._plot_hist.addLegend()
        self._plot_corr = self._glw.addPlot(row=0, col=1, viewBox=ZoomFocusViewBox())
        grid_into(self._glw, main, row=0, column=0, sticky="nsew")

    # ---- settings -----------------------------------------------------

    def _read_hist_settings(self):
        tot_bins = max(1, min(2048, int(float(self.tot_bins_var.get()))))
        tot_min = float(self.tot_min_var.get())
        tot_max = float(self.tot_max_var.get())
        t_bins = max(1, min(8192, int(float(self.t_bins_var.get()))))
        t_min = float(self.t_min_var.get())
        t_max = float(self.t_max_var.get())
        if tot_max <= tot_min or t_max <= t_min:
            raise ValueError("ToT/t max must be greater than min.")
        return tot_bins, tot_min, tot_max, t_bins, t_min, t_max

    def reset_accumulation(self):
        self._hist2d = None
        self._tot_edges = None
        self._t_edges = None
        self._correction = None
        self.correction_info_var.set("No correction generated yet.")
        self._redraw()

    def _browse_temp_dir(self):
        chosen = filedialog.askdirectory(
            initialdir=self.temp_dir_var.get().strip() or DEFAULT_TEMP_DIR,
            title="Choose temp folder for timewalk frames",
            parent=self,
        )
        if chosen:
            self.temp_dir_var.set(chosen)

    def _browse_source_file(self):
        initial = self.source_path_var.get().strip()
        chosen = filedialog.askopenfilename(
            title="Choose a raw file",
            initialdir=str(pathlib.Path(initial).parent) if initial else None,
            filetypes=[("TPX3", "*.tpx3")],
            parent=self,
        )
        if chosen:
            self._set_source_path(chosen)

    def _browse_source_folder(self):
        initial = self.source_path_var.get().strip()
        if initial and pathlib.Path(initial).is_file():
            initial = str(pathlib.Path(initial).parent)
        chosen = filedialog.askdirectory(
            initialdir=initial or None,
            title="Choose a raw data folder",
            parent=self,
        )
        if chosen:
            self._set_source_path(chosen)

    def _set_source_path(self, chosen):
        """A browsed-to path: picking one also switches the source to it,
        and suggests where the cluster timing fit saves if that's unset."""
        self.source_path_var.set(chosen)
        self.source_var.set(SOURCE_FILES)
        if not self.ct_out_var.get().strip():
            path = pathlib.Path(chosen)
            folder = path.parent if path.is_file() else path
            run = folder.parent if folder.name.lower() == "raw" else folder
            self.ct_out_var.set(str(run / f"cluster_timing_{run.name}.npz"))

    def _source_files_path(self):
        """The raw file / folder to read, or None (with the status set) if
        the field is blank or names nothing that exists."""
        text = self.source_path_var.get().strip()
        if not text:
            self.status_var.set("Choose a raw file or folder as the data source.")
            return None
        path = pathlib.Path(text).expanduser()
        if not path.exists():
            self.status_var.set(f"Data source not found: {path}")
            return None
        return path

    # ---- server / worker (mirrors the Diagnostics tab's file-per-exposure loop) --

    def _server_url(self):
        url = ""
        if self._server_var is not None:
            url = self._server_var.get().strip()
        if not url:
            url = self._fallback_server_var.get().strip() or "http://localhost:8080"
        if not url.startswith(("http://", "https://")):
            url = f"http://{url}"
        return url

    def _create_temp_dir(self):
        """The temp folder setting (blank: the default), created if needed."""
        folder = pathlib.Path(self.temp_dir_var.get().strip() or DEFAULT_TEMP_DIR).expanduser()
        folder.mkdir(parents=True, exist_ok=True)
        return str(folder)

    def _poll_queue(self):
        try:
            while True:
                result = self._queue.get_nowait()
                self._apply_result(result)
        except Empty:
            pass
        try:
            while True:
                self._apply_fit_message(self._fit_queue.get_nowait())
        except Empty:
            pass
        self.after(200, self._poll_queue)

    def _is_accumulating(self):
        return bool(self._worker and self._worker.is_alive())

    def is_running(self):
        """Accumulating, or capturing frames for a cluster timing fit --
        either way another tab must stop this one before it uses Serval."""
        return self._is_accumulating() or self._fit_capturing

    def default_fields(self):
        """Fields the global "Save current as default" button can persist."""
        return {
            "timewalk.frame_rate": self.frame_rate_var,
            "timewalk.max_packets": self.max_packets_var,
            "timewalk.temp_dir": self.temp_dir_var,
            "timewalk.source": self.source_var,
            "timewalk.source_path": self.source_path_var,
            "timewalk.tot_bins": self.tot_bins_var,
            "timewalk.tot_min": self.tot_min_var,
            "timewalk.tot_max": self.tot_max_var,
            "timewalk.t_bins": self.t_bins_var,
            "timewalk.t_min": self.t_min_var,
            "timewalk.t_max": self.t_max_var,
            "timewalk.min_counts": self.min_counts_var,
            "timewalk.anchor_frac": self.anchor_frac_var,
            "timewalk.log_color": self.log_color_var,
            "timewalk.correction_path": self.correction_path_var,
            "timewalk.ct_out": self.ct_out_var,
            "timewalk.ct_max_files": self.ct_max_files_var,
            "timewalk.ct_reference": self.ct_reference_var,
            "timewalk.ct_mapping": self.ct_mapping_var,
        }

    def _frame_time(self):
        """Seconds per live frame, from the frame rate field (ValueError if
        that isn't a number)."""
        frame_rate = float(self.frame_rate_var.get())
        return 1.0 / frame_rate if frame_rate > 0 else 0.1

    def start(self):
        live = self.source_var.get() != SOURCE_FILES
        if live and self._fit_capturing:
            self.status_var.set("A cluster timing fit is capturing frames. Cancel it or wait before starting.")
            return
        # Reading files doesn't touch Serval, so it leaves the other tabs alone.
        if live and self._coordinator is not None:
            self._coordinator.stop_others(self)

        if self._is_accumulating():
            self.stop()

        try:
            frame_time = self._frame_time() if live else None
            # 0 (or less) reads each file / frame whole.
            max_packets = int(self.max_packets_var.get())
            max_packets = max_packets if max_packets > 0 else None
            hist_settings = self._read_hist_settings()
        except ValueError as exc:
            self.status_var.set(f"Invalid setting: {exc}")
            return

        if not live:
            source = self._source_files_path()
            if source is None:
                return
            self._stop_event.clear()
            self._last_run_live = False
            self.status_var.set(f"Reading {source}...")
            self._worker = threading.Thread(
                target=self._files_loop, args=(source, max_packets, hist_settings), daemon=True,
            )
            self._worker.start()
            return

        self._stop_event.clear()
        try:
            self._temp_dir = self._create_temp_dir()
        except OSError as exc:
            self.status_var.set(f"Could not use the temp folder: {exc}")
            return

        try:
            serval_client.configure_single_trigger_destination(
                self._server_url(), frame_time, self._temp_dir, f"{FILE_PREFIX}%Hms_"
            )
        except Exception as exc:
            self.status_var.set(f"Config failed: {exc}")
            return
        self._last_run_live = True
        self.status_var.set(f"Running. Temp dir: {self._temp_dir}")

        self._worker = threading.Thread(
            target=self._worker_loop,
            args=(pathlib.Path(self._temp_dir), max_packets, hist_settings, frame_time),
            daemon=True,
        )
        self._worker.start()

    def stop(self):
        self._stop_event.set()
        # A live fit's frame capture is this tab using Serval too; stopping
        # cancels that fit (the capture loop ends the measurement itself).
        capturing = self._fit_capturing
        if capturing:
            self._fit_stop.set()
        if self._last_run_live and not capturing:
            try:
                serval_client.stop_measurement(self._server_url())
            except Exception:
                pass
        self.status_var.set("Stopping...")
        if self._worker:
            self._worker.join(timeout=2)
        self.status_var.set("Stopped.")

    def _files_loop(self, source: pathlib.Path, max_packets, hist_settings):
        """One pass over the raw file, or every raw file under the folder."""
        try:
            files = fit_cluster_timing.find_raw_files([source])
        except OSError as exc:
            self._queue.put({"error": str(exc)})
            return
        if not files:
            self._queue.put({"error": f"No .tpx3 files found in {source}"})
            return
        failed = empty = 0
        for k, path in enumerate(files, 1):
            if self._stop_event.is_set():
                return
            try:
                result = self._process_file(path, max_packets, hist_settings)
            except Exception as exc:
                failed += 1
                self._queue.put({"error": f"{path.name}: {exc}"})
                continue
            if self._stop_event.is_set():
                return
            if result is None:
                empty += 1
                result = {}
            result["status"] = f"Reading files: {k}/{len(files)} ({path.name})..."
            self._queue.put(result)
        read = len(files) - failed
        summary = f"Finished: read {read} file{'' if read == 1 else 's'} from {source}."
        if failed:
            summary += f" {failed} could not be read."
        if empty:
            summary += f" {empty} had no pixel hits after a trigger (check the TDC mapping)."
        self._queue.put({"status": summary})

    def _worker_loop(self, temp_dir: pathlib.Path, max_packets, hist_settings, frame_time=0.1):
        server = self._server_url()

        while not self._stop_event.is_set():
            try:
                # One frame per start: wait for Serval to report it
                # finished (not just for the file to go quiet, which
                # can happen mid-exposure), so the next start never
                # lands on a running measurement.
                try:
                    files = serval_client.capture_single_frame(
                        server, temp_dir, frame_time, self._stop_event, pattern=FILE_GLOB,
                    )
                except Exception as exc:
                    self._queue.put({"error": f"Frame failed: {exc}"})
                    self._stop_event.wait(1.0)
                    continue
                if not files:
                    continue
                newest = files[-1]

                newest_stat = newest.stat()
                if newest_stat.st_size == 0:
                    time.sleep(0.2)
                    continue

                # Earlier frames are done with (the histogram only needs
                # the newest).
                for old in temp_dir.glob(FILE_GLOB):
                    if old == newest:
                        continue
                    try:
                        old.unlink()
                    except OSError:
                        pass

                result = self._process_file(newest, max_packets, hist_settings)
                if result is not None:
                    self._queue.put(result)
            except Exception as exc:
                self._queue.put({"error": str(exc)})
                time.sleep(1)

    def _process_file(self, path, max_packets, hist_settings):
        tot_bins, tot_min, tot_max, t_bins, t_min, t_max = hist_settings

        pixels, tdcs, _, _ = decode_tpx3(str(path), max_packets=max_packets)
        mapping = tdc_mapping.get_active_mapping()
        _, _, pulses = classify_tdcs(tdcs, mapping)
        pixel_time = pixel_times_on_tdc_clock(pixels.time_ns, mapping)
        pulse_idx = assign_to_pulses(pixel_time, pulses)
        after_pulse = pulse_idx >= 0
        if not after_pulse.any():
            return None
        tots = pixels.tot[after_pulse]
        ts = pixel_time[after_pulse] - pulses[pulse_idx[after_pulse]]

        tot_edges = np.linspace(tot_min, tot_max, tot_bins + 1)
        t_edges = np.linspace(t_min, t_max, t_bins + 1)
        hist2d, _, _ = np.histogram2d(tots, ts, bins=[tot_edges, t_edges])
        return {"hist2d": hist2d, "tot_edges": tot_edges, "t_edges": t_edges}

    def _apply_result(self, result):
        if "error" in result:
            self.status_var.set(f"Processing error: {result['error']}")
            return
        # Progress queued before a Stop must not replace "Stopped.".
        if "status" in result and not self._stop_event.is_set():
            self.status_var.set(result["status"])
        if "hist2d" not in result:
            return

        hist2d = result["hist2d"]
        tot_edges = result["tot_edges"]
        t_edges = result["t_edges"]

        if (
            self._hist2d is None
            or self._hist2d.shape != hist2d.shape
            or not np.array_equal(self._tot_edges, tot_edges)
            or not np.array_equal(self._t_edges, t_edges)
        ):
            self._hist2d = hist2d.copy()
            self._tot_edges = tot_edges
            self._t_edges = t_edges
        else:
            self._hist2d = self._hist2d + hist2d

        self._redraw()

    # ---- correction generation / persistence -------------------------

    def generate_correction(self):
        if self._hist2d is None or self._hist2d.sum() == 0:
            self.status_var.set("No accumulated data to fit a correction from yet.")
            return
        try:
            min_counts = int(float(self.min_counts_var.get()))
            anchor_top_frac = max(0.001, min(1.0, float(self.anchor_frac_var.get()) / 100.0))
        except ValueError:
            self.status_var.set("Invalid min-counts / anchor-% setting.")
            return

        try:
            self._correction = generate_correction(
                self._hist2d, self._tot_edges, self._t_edges,
                min_counts=min_counts, anchor_top_frac=anchor_top_frac,
            )
        except ValueError as exc:
            self.status_var.set(str(exc))
            return

        anchor = self._correction.meta["anchor_ns"]
        lo = float(self._correction.correction_ns.min())
        hi = float(self._correction.correction_ns.max())
        self.correction_info_var.set(
            f"Correction fit from {int(self._hist2d.sum())} pixel hits. "
            f"Anchor (high-ToT) t = {anchor:.3f} ns. "
            f"Correction ranges {lo:.3f} to {hi:.3f} ns across ToT. Not yet saved."
        )
        self.status_var.set("Correction generated. Review the plot, then Save As.")
        self._redraw()

    def save_correction(self):
        if self._correction is None:
            self.status_var.set("Generate a correction first.")
            return
        initial = self.correction_path_var.get().strip() or str(DEFAULT_CORRECTION_PATH)
        chosen = filedialog.asksaveasfilename(
            title="Save time-walk correction",
            defaultextension=".json",
            initialfile=pathlib.Path(initial).name,
            initialdir=str(pathlib.Path(initial).parent),
            filetypes=[("JSON", "*.json")],
            parent=self,
        )
        if not chosen:
            return
        try:
            self._correction.save(chosen)
        except Exception as exc:
            self.status_var.set(f"Save failed: {exc}")
            return
        self.correction_path_var.set(chosen)
        self.status_var.set(f"Saved correction to {chosen}")

    def load_correction(self):
        initial = self.correction_path_var.get().strip() or str(DEFAULT_CORRECTION_PATH)
        chosen = filedialog.askopenfilename(
            title="Load time-walk correction",
            initialdir=str(pathlib.Path(initial).parent),
            filetypes=[("JSON", "*.json")],
            parent=self,
        )
        if not chosen:
            return
        try:
            self._correction = TimewalkCorrection.load(chosen)
        except Exception as exc:
            self.status_var.set(f"Load failed: {exc}")
            return
        self.correction_path_var.set(chosen)
        anchor = self._correction.meta.get("anchor_ns", float("nan"))
        self.correction_info_var.set(
            f"Loaded correction from {chosen}. Anchor (high-ToT) t = {anchor:.3f} ns."
        )
        self.status_var.set(f"Loaded {chosen}")
        self._redraw()

    # ---- cluster timing fit (background thread) ------------------------

    def _browse_ct_out(self):
        initial = self.ct_out_var.get().strip()
        chosen = filedialog.asksaveasfilename(
            title="Save cluster timing calibration",
            defaultextension=".npz",
            initialfile=pathlib.Path(initial).name if initial else "cluster_timing.npz",
            initialdir=str(pathlib.Path(initial).parent) if initial else None,
            filetypes=[("Cluster timing", "*.npz")],
            parent=self,
        )
        if chosen:
            self.ct_out_var.set(chosen)

    def fit_cluster_timing(self):
        if self._fit_thread is not None and self._fit_thread.is_alive():
            self.status_var.set("A cluster timing fit is already running.")
            return
        live = self.source_var.get() != SOURCE_FILES
        source = None
        if not live:
            source = self._source_files_path()
            if source is None:
                return
        out = self.ct_out_var.get().strip()
        if not out:
            self.status_var.set("Choose where to save the cluster timing calibration (.npz).")
            return
        if not out.lower().endswith(".npz"):
            out += ".npz"
            self.ct_out_var.set(out)
        try:
            max_files = int(self.ct_max_files_var.get())
            if max_files < 2:
                raise ValueError
        except ValueError:
            self.status_var.set("Files to use must be a whole number of at least 2 (half fit, half validate).")
            return
        capture = None
        if live:
            try:
                frame_time = self._frame_time()
            except ValueError as exc:
                self.status_var.set(f"Invalid setting: {exc}")
                return
        if pathlib.Path(out).exists() and not messagebox.askyesno(
            "File exists", f"{out} already exists.\nOverwrite it?", parent=self,
        ):
            return
        if live:
            # The capture drives Serval, so it takes over from whatever
            # else is: another tab's measurement or this tab's accumulation.
            if self._coordinator is not None:
                self._coordinator.stop_others(self)
            if self._is_accumulating():
                self.stop()
            try:
                capture_dir = pathlib.Path(self._create_temp_dir()) / FIT_SUBDIR
                capture_dir.mkdir(parents=True, exist_ok=True)
            except OSError as exc:
                self.status_var.set(f"Could not use the temp folder: {exc}")
                return
            capture = (self._server_url(), capture_dir, frame_time, max_files)
            source = capture_dir
            self._fit_capturing = True

        self._fit_stop.clear()
        self.ct_info_var.set("Starting cluster timing fit...")
        self.status_var.set(
            "Capturing frames for the cluster timing fit..." if live
            else "Cluster timing fit running in the background."
        )
        args = (source, out, max_files, self.ct_reference_var.get(), self.ct_mapping_var.get(), capture)
        self._fit_thread = threading.Thread(target=self._fit_worker, args=args, daemon=True)
        self._fit_thread.start()

    def cancel_cluster_timing_fit(self):
        if self._fit_thread is None or not self._fit_thread.is_alive():
            return
        self._fit_stop.set()
        self.ct_info_var.set("Cancelling after the current step...")

    def _fit_worker(self, source, out, max_files, reference, mapping, capture=None):
        """Fit from `source` (a raw file or folder). With `capture` --
        (server, folder, frame time, frame count) -- that many frames are
        first taken from Serval into the folder, which is then the source."""
        def log(line):
            self._fit_queue.put({"log": line})

        try:
            if capture is not None:
                try:
                    self._capture_fit_frames(*capture, log)
                finally:
                    self._fit_capturing = False
                self._fit_queue.put({"status": "Cluster timing fit running in the background."})
            _, report = fit_cluster_timing.run_fit(
                [source], out, max_files=max_files, reference=reference, mapping=mapping,
                log=log, stop_event=self._fit_stop,
            )
            self._fit_queue.put({"done": out, "report": report})
        except fit_cluster_timing.FitCancelled:
            self._fit_queue.put({"cancelled": True})
        except Exception as exc:
            self._fit_queue.put({"error": f"{type(exc).__name__}: {exc}"})

    def _capture_fit_frames(self, server, folder, frame_time, n_frames, log):
        """Take n_frames single frames from Serval into `folder`, replacing
        the frames of the previous live fit. Raises FitCancelled if the fit
        is cancelled (or this tab stopped) meanwhile."""
        for old in folder.glob(FIT_GLOB):
            try:
                old.unlink()
            except OSError:
                pass
        serval_client.configure_single_trigger_destination(server, frame_time, str(folder), f"{FIT_PREFIX}%Hms_")
        captured = empty = 0
        while captured < n_frames:
            files = serval_client.capture_single_frame(server, folder, frame_time, self._fit_stop, pattern=FIT_GLOB)
            if self._fit_stop.is_set():
                raise fit_cluster_timing.FitCancelled("Fit cancelled.")
            if not files:
                empty += 1
                if empty >= FIT_MAX_EMPTY_FRAMES:
                    raise fit_cluster_timing.FitError(
                        f"Serval wrote no raw file for {empty} frames in a row; check the temp folder "
                        "is one Serval can write to."
                    )
                continue
            empty = 0
            captured += 1
            log(f"Captured frame {captured}/{n_frames}: {files[-1].name}")

    def _apply_fit_message(self, msg):
        if "log" in msg:
            self.ct_info_var.set(msg["log"].strip())
        elif "status" in msg:
            self.status_var.set(msg["status"])
        elif "done" in msg:
            lines = [f"Saved {msg['done']}"]
            if msg.get("report"):
                lines.append("Validation (electron cluster time - reference):")
                lines += fit_cluster_timing.format_report(msg["report"])
            self.ct_info_var.set("\n".join(lines))
            self.status_var.set("Cluster timing fit finished.")
        elif "cancelled" in msg:
            self.ct_info_var.set("Cluster timing fit cancelled; nothing new was saved unless it said so above.")
            self.status_var.set("Cluster timing fit cancelled.")
        elif "error" in msg:
            self.ct_info_var.set(f"Cluster timing fit failed: {msg['error']}")
            self.status_var.set("Cluster timing fit failed.")

    # ---- drawing --------------------------------------------------------

    def _redraw(self):
        self._plot_hist.clear()
        self._plot_corr.clear()

        has_hist = self._hist2d is not None and self._hist2d.sum() > 0
        if has_hist:
            x0, x1 = self._tot_edges[0], self._tot_edges[-1]
            y0, y1 = self._t_edges[0], self._t_edges[-1]
            img = pg.ImageItem(hist_to_rgba(self._hist2d, log=self.log_color_var.get()))
            img.setRect(QtCore.QRectF(x0, y0, x1 - x0, y1 - y0))
            self._plot_hist.addItem(img)

        self._plot_hist.setTitle("Pixel hits: ToT vs t")
        self._plot_hist.setLabel("bottom", "ToT")
        self._plot_hist.setLabel("left", "t (ns, relative to pulse)")

        if self._correction is not None:
            tot_c = self._correction.tot_centers
            ridge = np.asarray(self._correction.meta.get("ridge_ns", []))
            if ridge.size == tot_c.size:
                self._plot_hist.addItem(
                    pg.PlotDataItem(tot_c, ridge, pen=pg.mkPen("w", width=1.2), name="fitted ridge")
                )

            self._plot_corr.addItem(
                pg.PlotDataItem(tot_c, self._correction.correction_ns, pen=pg.mkPen(mpl_color("tab:orange")))
            )
            self._plot_corr.addItem(
                pg.InfiniteLine(pos=0.0, angle=0, pen=pg.mkPen("gray", width=0.8, style=QtCore.Qt.DashLine))
            )
        self._plot_corr.setTitle("Fitted correction")
        self._plot_corr.setLabel("bottom", "ToT")
        self._plot_corr.setLabel("left", "Correction subtracted from t (ns)")

        self._plot_hist.autoRange()
        self._plot_corr.autoRange()

        # clear() above removes the placeholders too, so they're re-added
        # on every redraw.
        ui_style.show_empty_placeholder(
            self._plot_hist, ui_style.add_empty_placeholder(self._plot_hist), not has_hist
        )
        ui_style.show_empty_placeholder(
            self._plot_corr,
            ui_style.add_empty_placeholder(self._plot_corr, "No correction yet — press Generate Correction"),
            self._correction is None,
        )
