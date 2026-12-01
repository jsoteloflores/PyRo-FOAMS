import contextlib
import ctypes
import io
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import threading
import time
import tkinter as tk
import tkinter.font as tkfont
import unittest
from pathlib import Path
from tkinter import ttk
from unittest.mock import patch

import cv2
import numpy as np
from PIL import Image, ImageGrab

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from main.core.sample_project import (
    accept_draft,
    add_image,
    create_analysis_snapshot,
    create_project,
    set_analysis_included,
    set_calibration,
    update_draft,
)
from main.core.stereology import colorize_labels as real_colorize_labels
from main.gui import batch_controller, postprocessing, preprocessing, processing, sample_analysis

LIVE_TK = os.environ.get("PYRO_FOAMS_LIVE_TK") == "1"


def review_client_sizes(info, mode):
    targets = ((1280, 800), (1400, 900))
    if mode == "exact":
        return targets
    if mode != "available":
        raise ValueError("GUI display mode must be exact or available")
    left, top, right, bottom = info["work_area"]
    outer = info["decorated_outer_bounds"]
    client_width, client_height = info["client_size"]
    border_width = outer[2] - outer[0] - client_width if outer is not None else 0
    border_height = outer[3] - outer[1] - client_height if outer is not None else 0
    available_width = min(right - left - border_width, info["wm_max_size"][0])
    available_height = min(bottom - top - border_height, info["wm_max_size"][1])
    minimum_width = max(980, info["wm_min_size"][0])
    minimum_height = max(640, info["wm_min_size"][1])
    if available_width < minimum_width or available_height < minimum_height:
        raise ValueError(f"Available client area {available_width}x{available_height} is below the supported minimum {minimum_width}x{minimum_height}")
    return tuple(dict.fromkeys((min(width, available_width), min(height, available_height)) for width, height in targets))


class TestGuiDisplayPolicy(unittest.TestCase):
    def test_available_mode_accounts_for_decorations_and_wm_limits(self):
        info = {"work_area": [0, 0, 1024, 728], "decorated_outer_bounds": [0, 0, 1016, 739],
                "client_size": [1000, 700], "wm_min_size": [980, 640], "wm_max_size": [1028, 749]}
        self.assertEqual(review_client_sizes(info, "available"), ((1008, 689),))
        self.assertEqual(review_client_sizes(info, "exact"), ((1280, 800), (1400, 900)))

    def test_available_mode_rejects_unsupported_display(self):
        info = {"work_area": [0, 0, 800, 600], "decorated_outer_bounds": None,
                "client_size": [800, 600], "wm_min_size": [980, 640], "wm_max_size": [800, 600]}
        with self.assertRaisesRegex(ValueError, "below the supported minimum"):
            review_client_sizes(info, "available")


class TestLiveSampleProjectGui(unittest.TestCase):
    def setUp(self):
        if not LIVE_TK:
            self.skipTest("Set PYRO_FOAMS_LIVE_TK=1 on a display-capable host to run live Tk integration.")
        self.callback_errors = []
        self._setup_ready = False
        self.tk_stderr = io.StringIO()
        self.stderr_redirect = contextlib.redirect_stderr(self.tk_stderr)
        self.stderr_redirect.__enter__()
        self.addCleanup(self._cleanup_setup_failure)
        self.root = tk.Tk()
        self.root.report_callback_exception = self._report_callback_exception
        self.display_mode = os.environ.get("PYRO_FOAMS_GUI_DISPLAY_MODE", "exact")
        self.assertIn(self.display_mode, ("exact", "available"))
        self.geometry_records = []
        self.root.geometry("1280x800+0+0")
        self.root.deiconify()
        self.app = preprocessing.PreprocessApp(self.root)
        self.root.update()
        self.window_manager_probe = None
        self._settle_geometry(self.root)
        self._record_geometry(self.root, "environment", requested_size=[1280, 800], settled=True)
        if os.environ.get("PYRO_FOAMS_GUI_REQUIRE_WM") == "1":
            def manager_ready():
                probe = subprocess.run(["xprop", "-root", "_NET_SUPPORTING_WM_CHECK"],
                                       capture_output=True, text=True, timeout=1)
                self.window_manager_probe = probe.stdout.strip()
                return probe.returncode == 0 and "window id # 0x" in probe.stdout
            try:
                self._wait_until(manager_ready, self.root)
            finally:
                self._record_geometry(self.root, "window-manager-readiness")
        width, height = self._review_sizes(self.root)[0]
        self._request_geometry(self.root, width, height)
        self._setup_ready = True

    def _cleanup_setup_failure(self):
        if self._setup_ready:
            return
        if hasattr(self, "root"):
            try:
                preprocessing.cancel_debounced_callbacks(self.root)
                self.root.destroy()
            except tk.TclError:
                pass
        self.stderr_redirect.__exit__(None, None, None)

    def tearDown(self):
        try:
            if hasattr(self, "root") and self.root.tk.call("info", "commands", str(self.root)):
                for child in tuple(self.root.winfo_children()):
                    if isinstance(child, tk.Toplevel):
                        close = getattr(child, "_on_close", None)
                        if callable(close):
                            close()
                        else:
                            child.destroy()
                preprocessing.cancel_debounced_callbacks(self.root)
                self.root.destroy()
        finally:
            self.stderr_redirect.__exit__(None, None, None)
        self.assertNotRegex(
            self.tk_stderr.getvalue(),
            r"invalid command name|Exception in Tkinter callback|Traceback \(most recent call last\)",
        )

    def _report_callback_exception(self, exception_type, exception, traceback):
        self.callback_errors.append((exception_type, exception, traceback))

    def _geometry_info(self, window):
        work_area = [0, 0, window.winfo_screenwidth(), window.winfo_screenheight()]
        outer = None
        if sys.platform == "win32":
            from ctypes import wintypes
            user32 = ctypes.windll.user32
            rect = wintypes.RECT()
            if user32.SystemParametersInfoW(48, 0, ctypes.byref(rect), 0):
                work_area = [rect.left, rect.top, rect.right, rect.bottom]
            handle = int(window.wm_frame(), 16)
            user32.GetWindowRect.argtypes = (wintypes.HWND, ctypes.POINTER(wintypes.RECT))
            if user32.GetWindowRect(handle, ctypes.byref(rect)):
                outer = [rect.left, rect.top, rect.right, rect.bottom]
        left, top = window.winfo_rootx(), window.winfo_rooty()
        return {"platform": platform.platform(), "python": sys.version, "mode": self.display_mode,
            "windowing_system": str(window.tk.call("tk", "windowingsystem")),
            "display": os.environ.get("DISPLAY"), "window_manager_probe": self.window_manager_probe,
            "focused_widget": str(window.focus_get()) if window.focus_get() is not None else None,
                "screen": [window.winfo_screenwidth(), window.winfo_screenheight()],
                "virtual_root": [window.winfo_vrootx(), window.winfo_vrooty(), window.winfo_vrootwidth(), window.winfo_vrootheight()],
                "tk_scaling": float(window.tk.call("tk", "scaling")),
                "tk_patchlevel": str(window.tk.call("info", "patchlevel")),
                "wm_min_size": list(window.wm_minsize()), "wm_max_size": list(window.wm_maxsize()),
                "client_size": [window.winfo_width(), window.winfo_height()],
                "client_bounds": [left, top, left + window.winfo_width(), top + window.winfo_height()],
                "decorated_outer_bounds": outer, "work_area": work_area}

    def _record_geometry(self, window, state, **fields):
        record = self._geometry_info(window)
        record.update(state=state, **fields)
        self.geometry_records.append(record)
        artifacts = Path(os.environ.get("PYRO_FOAMS_GUI_ARTIFACTS", "main/tests/gui_smoke_artifacts"))
        artifacts.mkdir(parents=True, exist_ok=True)
        (artifacts / f"display-{self._testMethodName}-{self.display_mode}.json").write_text(
            json.dumps(self.geometry_records, indent=2), encoding="utf-8")
        print("GUI_DISPLAY: " + json.dumps(record), flush=True)
        return record

    def _review_sizes(self, window):
        self._settle_geometry(window)
        info = self._geometry_info(window)
        try:
            sizes = review_client_sizes(info, self.display_mode)
        except ValueError:
            self._record_geometry(window, "unsupported-available-display")
            raise
        self._record_geometry(window, "declared-matrix", tested_sizes=sizes)
        return sizes

    def _request_geometry(self, window, width, height):
        work = self._geometry_info(window)["work_area"]
        window.geometry(f"{width}x{height}+{work[0]}+{work[1]}")
        window.deiconify()
        self._settle_geometry(window)
        info = self._record_geometry(window, "geometry-request", requested_size=[width, height])
        if info["client_size"] != [width, height]:
            outer = info["decorated_outer_bounds"]
            border_width = outer[2] - outer[0] - info["client_size"][0] if outer else 0
            border_height = outer[3] - outer[1] - info["client_size"][1] if outer else 0
            work = info["work_area"]
            self._record_geometry(window, "geometry-mismatch", requested_size=[width, height],
                exceeds_wm_max=width > info["wm_max_size"][0] or height > info["wm_max_size"][1],
                exceeds_work_area=width + border_width > work[2] - work[0] or height + border_height > work[3] - work[1])
            self._capture_owned_window(window, f"geometry-mismatch-{width}x{height}.png", check_bounds=False)
        self.assertEqual(info["client_size"], [width, height], json.dumps(info))

    def _capture_owned_window(self, window, name, directory=None, check_bounds=True):
        window.deiconify()
        window.lift()
        window.attributes("-topmost", True)
        self._settle_geometry(window)
        info = self._geometry_info(window)
        if self.display_mode == "available" and check_bounds:
            width, height = review_client_sizes(info, self.display_mode)[-1]
            if window.winfo_width() > width or window.winfo_height() > height:
                self._request_geometry(window, width, height)
                info = self._geometry_info(window)
        bounds = info["decorated_outer_bounds"] or info["client_bounds"]
        directory = directory or Path(os.environ.get("PYRO_FOAMS_GUI_ARTIFACTS", "main/tests/gui_smoke_artifacts"))
        directory.mkdir(parents=True, exist_ok=True)
        if self.display_mode == "available":
            actual = f"{window.winfo_width()}x{window.winfo_height()}"
            name = "available-" + name.replace("1280x800", actual).replace("1400x900", actual)
        try:
            image = ImageGrab.grab(bbox=tuple(bounds))
            image.save(directory / name)
            work = info["work_area"]
            complete = bounds[0] >= work[0] and bounds[1] >= work[1] and bounds[2] <= work[2] and bounds[3] <= work[3]
            self._record_geometry(window, "screenshot", screenshot=name, screenshot_bounds=bounds,
                                  screenshot_size=list(image.size), complete_owned_window=complete,
                                  screenshot_scope="decorated" if info["decorated_outer_bounds"] else "client")
            self.assertEqual(image.size, (bounds[2] - bounds[0], bounds[3] - bounds[1]))
            if check_bounds:
                self.assertGreaterEqual(bounds[0], work[0], json.dumps(info))
                self.assertGreaterEqual(bounds[1], work[1], json.dumps(info))
                self.assertLessEqual(bounds[2], work[2], json.dumps(info))
                self.assertLessEqual(bounds[3], work[3], json.dumps(info))
        finally:
            window.attributes("-topmost", False)

    def _settle_geometry(self, window):
        deadline = time.monotonic() + 3.0
        last = None
        stable_since = None
        while time.monotonic() < deadline:
            window.update()
            self.assertFalse(self.callback_errors, repr(self.callback_errors))
            geometry = (window.winfo_width(), window.winfo_height(), window.winfo_rootx(), window.winfo_rooty())
            now = time.monotonic()
            if geometry != last:
                last, stable_since = geometry, now
            elif now - stable_since >= 0.1 and window.winfo_ismapped():
                return
            tick = []
            timer = window.after(10, lambda: tick.append(True))
            try:
                while not tick and time.monotonic() < deadline:
                    window.update()
            finally:
                if not tick:
                    window.after_cancel(timer)
        self._record_geometry(window, "settling-timeout")
        self.fail("Window geometry did not settle within the bounded event-loop deadline")

    def _checkpoint(self, name):
        print(f"LIVE_TK_GATE: {name}", flush=True)

    def _top_levels(self, root):
        return [child for child in root.winfo_children() if isinstance(child, tk.Toplevel)]

    def _walk(self, widget):
        yield widget
        for child in widget.winfo_children():
            yield from self._walk(child)

    def _wait_until(self, predicate, root, timeout=8.0):
        deadline = time.monotonic() + timeout
        while not predicate() and time.monotonic() < deadline:
            root.update()
            self.assertFalse(self.callback_errors, repr(self.callback_errors))
            threading.Event().wait(0.005)
        self.assertTrue(predicate(), "timed out waiting for live Tk workflow state")
        self.assertFalse(self.callback_errors, repr(self.callback_errors))

    def test_analysis_settings_workers_and_native_rendering(self):
        from main.core.sample_analysis import prepare_legacy_analysis, run_legacy_analysis, run_modern_analysis
        from main.core.sample_project_io import open_project, save_project
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        project.analysis_setup = {"schema": 1, "mode": "Modern analysis", "legacy": {
            "minimum_diameter_px": None, "size_lower_cutoff_mm": None, "size_upper_cutoff_mm": None,
            "selection_mode": None, "perimeter_profile": None, "shape_statistics_mode": None}}
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        window.modeVar.set("Original FOAMS 1.0.5")
        artifacts = Path(os.environ.get("PYRO_FOAMS_GUI_ARTIFACTS", "main/tests/gui_smoke_artifacts"))

        def finish(allow_render_error=False):
            self._wait_until(lambda: not window._busy, self.root)
            if not allow_render_error:
                self.assertNotIn("Rendering failed", window.statusVar.get())

        def capture(name):
            self._capture_owned_window(window, name, artifacts)

        with patch("tkinter.messagebox.showerror", side_effect=AssertionError("unexpected modal error")):
            with patch("main.gui.sample_analysis.prepare_legacy_analysis", wraps=prepare_legacy_analysis) as preparation:
                for profile in ("R2025b", "PerimeterOld"):
                    window.perimeterProfileVar.set(profile)
                    window.runButton.invoke()
                    finish()
                    self.assertEqual(window.statusVar.get(), "Original run complete", window.resultsText.get("1.0", "end"))
                    direct = run_legacy_analysis(window.snapshot, window._parse_legacy_config())
                    actual = window._latest_legacy.analysis
                    self.assertEqual(actual.binned_selection_result.rows, direct.analysis.binned_selection_result.rows)
                    self.assertEqual(actual.raw_selection_result.selected_identities, direct.analysis.raw_selection_result.selected_identities)
                    self.assertEqual(actual.volume_result.adjusted_volume_fractions, direct.analysis.volume_result.adjusted_volume_fractions)
                    self.assertGreater(len(window.distributionTable.get_children()), 0)
                capture("analysis-distributions.png")
                calls = preparation.call_count
                window.volumeModeVar.set("integrated_2d")
                window.runButton.invoke()
                finish()
                self.assertEqual(preparation.call_count, calls)
                rows = [row_id for row_id, row in window._table_rows.items() if row[0] == "legacy"]
                window.distributionTable.selection_set(rows)
                window.binGroupVar.set("group-1")
                window.applyBinsButton.invoke()
                self.assertEqual(window.selectionModeVar.get(), "manual")
                window.runButton.invoke()
                finish()
                self.assertEqual(window.statusVar.get(), "Original run complete")
                self.assertEqual(preparation.call_count, calls)
                capture("analysis-manual-cutoffs.png")
                direct = run_legacy_analysis(window.snapshot, window._parse_legacy_config())
                self.assertEqual(window._latest_legacy.analysis.raw_selection_result.selected_identities,
                                 direct.analysis.raw_selection_result.selected_identities)
                self.assertGreater(window._latest_legacy.analysis.raw_selection_result.selected_count, 0)
                window.volumeModeVar.set("known_vesicularity")
                window.knownVesicularityVar.set("25")
                window.runButton.invoke()
                finish()
                self.assertEqual(window.statusVar.get(), "Original run complete")
                self.assertEqual(preparation.call_count, calls)
                window.shapeMinimumVar.set("2.5")
                window.shapeUpdateButton.invoke()
                finish()
                self.assertEqual(window._latest_legacy.analysis.analysis_settings.shape_statistics_mode, "updated_minimum")
                self.assertEqual(preparation.call_count, calls)
                window.suggestButton.invoke()
                finish()
                self.assertIn("Suggested ranges", window.statusVar.get())
                suggestion = window.manualRangesVar.get()
                window.selectionModeVar.set("autosmart")
                window.manualRangesVar.set(suggestion)
                self.assertEqual(window.selectionModeVar.get(), "manual")
            window.modeVar.set("Modern analysis")
            window.modernMinDetectableVar.set("0.001")
            window.modernEdgesVar.set("0.001,0.01,0.1")
            window.minimumDiameterVar.set("unfinished")
            window.runButton.invoke()
            finish()
            self.assertEqual(window.statusVar.get(), "Modern run complete")
            window.saveSetupButton.invoke()
            setup = dict(project.analysis_setup)
            window._on_close()
            with tempfile.TemporaryDirectory() as folder:
                save_project(project, Path(folder))
                project = open_project(Path(folder))
            window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
            self.assertEqual(window.modernEdgesVar.get(), "0.001,0.01,0.1")
            self.assertEqual(window.minimumDiameterVar.get(), "unfinished")
            self.assertEqual(window.manualRangesVar.get(), setup["drafts"]["manualRangesVar"])
            self.assertEqual(window.volumeModeVar.get(), "known_vesicularity")
            self.assertEqual(window.shapeModeVar.get(), "updated_minimum")
            window.minimumDiameterVar.set("2")
            window.modeVar.set("Original FOAMS 1.0.5")
            window.runButton.invoke()
            finish()
            self.assertEqual(window.statusVar.get(), "Original run complete")
            self.assertEqual(tuple(tuple(item) for item in project.analysis_setup["legacy"]["manual_ranges"]),
                             window._parse_manual_ranges())
            window.modeVar.set("Compare methods")
            window.runButton.invoke()
            finish()
            self.assertIsNotNone(window._latest_compare.legacy_result)
            self.assertIsNotNone(window._latest_compare.modern_result)
            direct = run_modern_analysis(window.snapshot, window._parse_modern_config())
            self.assertEqual(window._latest_compare.modern_result.nesting_result.counts, direct.nesting_result.counts)
            capture("analysis-comparison.png")
            window.modernMinDetectableVar.set("")
            window.runButton.invoke()
            finish()
            self.assertIsNotNone(window._latest_compare.legacy_result)
            self.assertIsNone(window._latest_compare.modern_result)
            window.modernMinDetectableVar.set("0.001")
            window.runButton.invoke()
            finish()
            fonts = {name: tkfont.nametofont(name).cget("size") for name in tkfont.names()}
            try:
                for scale in (1, 2):
                    for name, size in fonts.items():
                        tkfont.nametofont(name).configure(size=size * scale)
                    for width, height in self._review_sizes(window):
                        self._request_geometry(window, width, height)
                        self.root.update()
                        window.resultsNotebook.select(window.plotCanvas.get_tk_widget().master)
                        self.root.update()
                        capture(f"analysis-plot-{width}x{height}-font{scale}x.png")
                        self._assert_analysis_results_layout(window, width, height, scale, "existing-compare-success")
                        self.assertGreater(window.plotCanvas.get_tk_widget().winfo_height(), 100)
                        window.plotCanvas.draw()
                        pixels = np.asarray(window.plotCanvas.buffer_rgba())
                        self.assertGreater(np.count_nonzero(np.any(pixels[:, :, :3] < 200, axis=2)), 100)
                        self.assertTrue(window.stagePrimaryButton.winfo_ismapped())
                        self.assertLessEqual(window.statusVar.get().count("\n"), 1)
            finally:
                for name, size in fonts.items():
                    tkfont.nametofont(name).configure(size=size)
                window.resultsNotebook.select(window.distributionTable.master)
            previous_text = window.resultsText.get("1.0", "end")
            previous_values = [window.distributionTable.item(row_id, "values") for row_id in window.distributionTable.get_children()]
            with patch.object(window, "_render_compare", side_effect=RuntimeError("injected renderer failure")):
                window.runButton.invoke()
                finish(allow_render_error=True)
            self.assertIn(previous_text.strip(), window.resultsText.get("1.0", "end"))
            self.assertEqual(previous_values, [window.distributionTable.item(row_id, "values") for row_id in window.distributionTable.get_children()])
            self.assertIn("Rendering failed", window.statusVar.get())
            window.manualRangesVar.set("group-1:123:456")
            window.runButton.invoke()
            finish()
            self.assertIsNone(window._latest_compare.legacy_result)
            self.assertIsNotNone(window._latest_compare.modern_result)
            self.assertIn("failed", window.statusVar.get())
            capture("analysis-validation-error.png")

            entered, release = threading.Event(), threading.Event()
            thread_ids = []
            real_prepare = prepare_legacy_analysis

            def slow_prepare(*args, **kwargs):
                thread_ids.append(threading.get_ident())
                entered.set()
                if not release.wait(5):
                    raise RuntimeError("test worker timeout")
                return real_prepare(*args, **kwargs)

            window._legacy_prepare_cache.clear()
            with patch("main.gui.sample_analysis.prepare_legacy_analysis", side_effect=slow_prepare):
                window.suggestButton.invoke()
                self._wait_until(entered.is_set, self.root)
                self.assertNotEqual(thread_ids[0], threading.get_ident())
                self.assertEqual(str(window.methodPresetSelector.cget("state")), "disabled")
                set_calibration(project.images[0], 0.004, "mm")
                release.set()
                finish()
                self.assertIn("Discarded stale", window.statusVar.get())
            window._on_close()

    def _capture_workspace(self, artifact_dir, name):
        self._capture_owned_window(self.root, name, artifact_dir)

    def test_analysis_explicit_modern_plan_and_cancellation(self):
        from main.core.sample_analysis import prepare_modern_analysis
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, snapshot = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
        window.modeVar.set("Modern analysis")
        window.modernMinDetectableVar.set("0.001")
        window.prepareButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertIsNotNone(window._prepared_modern.distribution_result)
        self.assertIsNone(window._latest_modern)
        for group, start, stop in (("group-2", 0, 4), ("group-1", 4, 8)):
            rows = [row_id for row_id, row in window._table_rows.items()
                    if row[0] == "modern" and row[1] == group and start <= row[2] < stop]
            self.assertEqual(len(rows), stop - start)
            window.distributionTable.selection_set(rows)
            window.binGroupVar.set(group)
            window.applyBinsButton.invoke()
        self.assertEqual(window.modernSegmentsVar.get(), "group-2:0:4;group-1:4:8")
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        nested = window._latest_modern.nesting_result
        self.assertEqual(nested.source_group_ids, ("group-2",) * 4 + ("group-1",) * 4)
        for index, group in enumerate(nested.source_group_ids):
            native = window._latest_modern.distribution_result.groups[(project.project_id, group)]
            self.assertEqual(nested.eligible_areas_mm2[index], native.eligible_areas_mm2[index])
            self.assertEqual(nested.counts[index], native.counts[index])

        completed = window._latest_modern
        entered, release = threading.Event(), threading.Event()

        def delayed(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test cancellation timeout")
            return prepare_modern_analysis(*args, **kwargs)

        try:
            with patch("main.gui.sample_analysis.prepare_modern_analysis", side_effect=delayed):
                window.runButton.invoke()
                self._wait_until(entered.is_set, self.root)
                window.cancelButton.focus_force()
                self.root.update()
                self.assertIs(self.root.focus_get(), window.cancelButton)
                window.cancelButton.invoke()
                self.assertFalse(window._busy)
                release.set()
                self._wait_until(lambda: not window._worker.is_alive(), self.root)
                self.assertIs(window._latest_modern, completed)
                self.assertIn("Cancelled", window.statusVar.get())
        finally:
            release.set()
        image = project.images[0]
        update_draft(image, mask=np.zeros_like(image.accepted_mask), labels=None, settings={})
        self.assertEqual(window._completed_inputs, window._input_signature())
        accept_draft(image)
        self._wait_until(lambda: "Inputs changed" in window.statusVar.get(), self.root)
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertEqual(window._last_completed_snapshot.images[0].snapshot_id, image.accepted_snapshot.snapshot_id)
        self.assertIsNot(window._latest_modern, completed)
        window._on_close()

    def test_schema1_null_method_setup_restores_runs_and_saves(self):
        from main.core.legacy_perimeter import FOAMS105_PERIMETER_PROFILE_CURRENT
        from main.core.sample_analysis import LegacyRunConfig, prepare_legacy_analysis
        from main.core.sample_project_io import open_project, save_project
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        for mode in ("Original FOAMS 1.0.5", "Modern analysis"):
            with self.subTest(mode=mode):
                project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
                set_analysis_included(project.images[2], False)
                snapshot = create_analysis_snapshot(project)
                labels = prepare_legacy_analysis(snapshot, LegacyRunConfig(minimum_diameter_px=3.0)).prepared.label_preparation_result.bin_labels_mm
                legacy = {"minimum_diameter_px": 3.0, "perimeter_profile": FOAMS105_PERIMETER_PROFILE_CURRENT,
                    "selection_mode": "manual", "manual_ranges": [["group-1", labels[0], labels[-1]]],
                    "size_lower_cutoff_mm": 0.3, "size_upper_cutoff_mm": 0.8}
                modern = {"min_detectable_mm": 0.001, "max_reliable_mm": None,
                          "bin_edges_mm": [0.001, 0.01, 0.1]}
                project.analysis_setup = {"schema": 1, "mode": mode,
                    "legacy": legacy if mode.startswith("Original") else None,
                    "modern": modern if mode == "Modern analysis" else None}
                window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
                self.assertEqual(window.modeVar.get(), sample_analysis.SampleAnalysisWorkspace._mode_label(mode))
                self.assertIsNone(window._displayed_request)
                self.assertFalse(window._successful_results)
                self.assertIsNone(project.analysis_setup["modern" if mode.startswith("Original") else "legacy"])
                window.saveSetupButton.invoke()
                self.assertEqual(window.statusVar.get(), "Setup saved; no calculation performed")
                self.assertEqual(project.analysis_setup["schema"], 2)
                self.assertIsInstance(project.analysis_setup["legacy"], dict)
                self.assertIsInstance(project.analysis_setup["modern"], dict)
                if mode.startswith("Original"):
                    self.assertEqual(window.minimumDiameterVar.get(), "3.0")
                    self.assertEqual(window.sizeLowerCutoffVar.get(), "0.3")
                    self.assertEqual(window._parse_modern_config().min_detectable_mm, None)
                else:
                    self.assertEqual(window.modernMinDetectableVar.get(), "0.001")
                    self.assertEqual(window.modernMaxReliableVar.get(), "")
                    self.assertEqual(window.minimumDiameterVar.get(), "2.0")
                window.runButton.invoke()
                self._wait_until(lambda: not window._busy, self.root)
                self.assertEqual(window.statusVar.get(), "Original run complete" if mode.startswith("Original") else "Modern run complete",
                                 window.resultsText.get("1.0", "end"))
                window.modeVar.set("Modern analysis" if mode.startswith("Original") else "Original FOAMS 1.0.5")
                for variable in (window.minimumDiameterVar, window.sizeLowerCutoffVar, window.sizeUpperCutoffVar,
                                 window.modernMinDetectableVar, window.modernMaxReliableVar):
                    self.assertNotEqual(variable.get(), "None")
                window.modeVar.set(mode)
                window.saveSetupButton.invoke()
                window._on_close()
                with tempfile.TemporaryDirectory() as folder:
                    save_project(project, Path(folder))
                    restored = open_project(Path(folder))
                self.assertEqual(restored.analysis_setup["schema"], 2)
                if mode == "Modern analysis":
                    self.assertIsNone(restored.analysis_setup["modern"]["max_reliable_mm"])
                self.assertEqual(restored.analysis_setup["mode"], mode)
                reopened = sample_analysis.SampleAnalysisWorkspace(self.root, restored, create_analysis_snapshot(restored))
                self.assertEqual(reopened.modeVar.get(), sample_analysis.SampleAnalysisWorkspace._mode_label(mode))
                self.assertIsNone(reopened._displayed_request)
                self.assertFalse(reopened._successful_results)
                reopened._on_close()

    def test_comparison_current_and_previous_provenance_are_separate(self):
        from main.core.sample_analysis import prepare_legacy_analysis, prepare_modern_analysis
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, snapshot = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
        labels = prepare_legacy_analysis(snapshot).prepared.label_preparation_result.bin_labels_mm
        window.selectionModeVar.set("manual")
        window.manualRangesVar.set(f"group-1:{labels[0]!r}:{labels[-1]!r}")

        def run():
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root)
            self.assertNotIn("Rendering failed", window.statusVar.get())

        def table():
            return [window.distributionTable.item(row_id, "values") for row_id in window.distributionTable.get_children()]

        def capture(name):
            self._capture_owned_window(window, name)

        run()
        self.assertEqual(window.statusVar.get(), "Original run complete", window.resultsText.get("1.0", "end"))
        original_a = window._displayed_envelopes[0]
        window.modeVar.set("Modern analysis")
        window.modernMinDetectableVar.set("0.001")
        window.modernSegmentsVar.set("group-2:0:4;group-1:4:8")
        window.modernReconstructVar.set(True)
        window.modernUpperTailVar.set(True)
        run()
        self.assertEqual(window.statusVar.get(), "Modern run complete")
        modern_a = window._displayed_envelopes[0]
        window.plotTypeVar.set(sample_analysis.NA_PLOT)
        window.plotTypeSelector.event_generate("<<ComboboxSelected>>")
        self.root.update()
        table_a = table()
        curves_a = [(line.get_label(), line.get_xdata().copy(), line.get_ydata().copy()) for line in window.plotAxes.lines]
        label_a = next(label for label, envelope in window._successful_results.items() if envelope is modern_a)
        self.assertNotEqual(original_a.request.request_id, modern_a.request.request_id)
        set_calibration(project.images[0], 0.004, "mm")
        set_calibration(project.images[1], 0.004, "mm")
        window.modeVar.set("Compare methods")
        for legacy_fails, modern_fails in ((False, False), (False, True), (True, False), (True, True)):
            with self.subTest(legacy_fails=legacy_fails, modern_fails=modern_fails):
                window.minimumDiameterVar.set("-1" if legacy_fails else "2")
                window.modernMinDetectableVar.set("" if modern_fails else "0.001")
                if not legacy_fails:
                    labels = prepare_legacy_analysis(create_analysis_snapshot(project)).prepared.label_preparation_result.bin_labels_mm
                    window.manualRangesVar.set(f"group-1:{labels[0]!r}:{labels[-1]!r}")
                run()
                request_b = window._displayed_request
                self.assertNotEqual(request_b.request_id, modern_a.request.request_id)
                self.assertEqual(window.resultViewVar.get(), "Current request")
                self.assertEqual(len(window._displayed_envelopes), int(not legacy_fails) + int(not modern_fails))
                self.assertTrue(all(envelope.request is request_b for envelope in window._displayed_envelopes))
                self.assertEqual(request_b.snapshot.images[0].mm_per_px, 0.004)
                for fails, method, label in ((legacy_fails, "legacy", sample_analysis.MODE_ORIGINAL),
                                             (modern_fails, "modern", sample_analysis.MODE_BINNED)):
                    self.assertIn(f"{label}: {'failed' if fails else 'success'}", window.resultProvenanceVar.get())
                    method_rows = [row for row in table() if row[0].startswith(label)]
                    legends = [line.get_label() for line in window.plotAxes.lines if line.get_label().startswith(label)]
                    if fails:
                        self.assertFalse(method_rows)
                        self.assertFalse(legends)
                    else:
                        self.assertTrue(method_rows)
                        self.assertTrue(legends)
                if modern_fails and not legacy_fails:
                    capture("analysis-21b-current-partial-failure.png")
                window.inverseGraphButton.invoke()
                self.root.update()
                self.assertEqual(window._plotted_metadata["run_id"], request_b.request_id)
                self.assertEqual({item["method_id"] for item in window._plotted_metadata["series"]},
                                 {method for failed, method in ((legacy_fails, "legacy"), (modern_fails, "modern")) if not failed})
                for failed, method in ((legacy_fails, "legacy"), (modern_fails, "modern")):
                    if failed:
                        self.assertIn(method + " failed", window.graphInfoLabel.cget("text"))
                window.plotTypeVar.set(sample_analysis.NA_PLOT)
                window.plotTypeSelector.event_generate("<<ComboboxSelected>>")
                window.resultViewVar.set(label_a)
                window.resultViewSelector.event_generate("<<ComboboxSelected>>")
                self.root.update()
                self.assertIs(window._displayed_request, modern_a.request)
                self.assertEqual(window._displayed_envelopes, (modern_a,))
                self.assertEqual(table(), table_a)
                self.assertEqual(len(window.plotAxes.lines), len(curves_a))
                for line, (label, diameters, values) in zip(window.plotAxes.lines, curves_a):
                    self.assertEqual(line.get_label(), label)
                    np.testing.assert_array_equal(line.get_xdata(), diameters)
                    np.testing.assert_array_equal(line.get_ydata(), values)
                self.assertIn("Previous successful result", window.resultProvenanceVar.get())
                self.assertIn("Inputs changed", window.resultProvenanceVar.get())
                self.assertIn(modern_a.request.request_id, window.resultsText.get("1.0", "end"))
                self.assertEqual(modern_a.request.modern_config.min_detectable_mm, 0.001)
                self.assertEqual(modern_a.request.snapshot.images[0].mm_per_px, 0.003)
                if modern_fails and not legacy_fails:
                    capture("analysis-21b-previous-success.png")
                window.resultViewVar.set("Current request")
                window.resultViewSelector.event_generate("<<ComboboxSelected>>")
                self.root.update()
                self.assertIs(window._displayed_request, request_b)
        window.resultViewVar.set(label_a)
        window.resultViewSelector.event_generate("<<ComboboxSelected>>")
        self.root.update()
        provenance_a = window.resultProvenanceVar.get()

        def failed_render(_result):
            window._clear_distribution()
            raise RuntimeError("injected partial render failure")

        with patch.object(window, "_render_compare", side_effect=failed_render):
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root)
        self.assertIs(window._displayed_request, modern_a.request)
        self.assertEqual(window.resultViewVar.get(), label_a)
        self.assertEqual(window.resultProvenanceVar.get(), provenance_a)
        self.assertEqual(table(), table_a)
        entered, release = threading.Event(), threading.Event()

        def delayed(*args, **kwargs):
            entered.set()
            if not release.wait(5):
                raise RuntimeError("test worker timeout")
            return prepare_modern_analysis(*args, **kwargs)

        try:
            with patch("main.gui.sample_analysis.prepare_modern_analysis", side_effect=delayed):
                window.runButton.invoke()
                self._wait_until(entered.is_set, self.root)
                set_calibration(project.images[0], 0.006, "mm")
                release.set()
                self._wait_until(lambda: not window._busy, self.root)
                self.assertIn("Discarded stale", window.statusVar.get())
                self.assertIs(window._displayed_request, modern_a.request)
                self.assertEqual(table(), table_a)
                self.assertEqual(window.resultViewVar.get(), label_a)
        finally:
            release.set()
            window._on_close()

    def _assert_analysis_results_layout(self, window, width, height, font_scale, state, focused=True):
        window.deiconify()
        window.lift()
        window.attributes("-topmost", True)
        self._settle_geometry(window)
        window.plotCanvas.draw()
        plot = window.plotCanvas.get_tk_widget()
        metrics = {"state": state, "requested_size": [width, height],
                   "actual_size": [window.winfo_width(), window.winfo_height()],
                   "font_scale": font_scale, "tk_scaling": float(window.tk.call("tk", "scaling")),
                   "plot_height": plot.winfo_height(), "plot_width": plot.winfo_width(),
                   "setup_visible": window._setup_visible,
                   "region_heights": {name: widget.winfo_height() if widget.winfo_ismapped() else 0 for name, widget in (
                       ("header", window._summary_frame), ("workflow", window._stage_frame),
                        ('setup', window.setupBody), ("secondary_actions", window._secondary_actions),
                       ("secondary_actions", window._secondary_actions), ("status", window._status_frame),
                       ("result_selector", window.resultViewSelector), ("provenance", window.resultProvenanceLabel),
                       ("notebook", window.resultsNotebook), ("plot_toolbar", window.plotToolbar))}}
        print("ANALYSIS_LAYOUT: " + json.dumps(metrics), flush=True)
        self._record_geometry(window, state, **{key: value for key, value in metrics.items() if key != "state"})
        self._capture_owned_window(window, f"analysis-21c-{state}-{width}x{height}-font{font_scale}x.png")
        diagnostic = json.dumps(metrics)
        self.assertEqual(metrics["actual_size"], metrics["requested_size"], diagnostic)
        self.assertEqual(window._setup_visible, not focused, diagnostic)
        self.assertGreaterEqual(plot.winfo_height(), 240, diagnostic)
        self.assertGreaterEqual(plot.winfo_rooty(), window.winfo_rooty(), diagnostic)
        self.assertLessEqual(plot.winfo_rooty() + plot.winfo_height(), window.winfo_rooty() + window.winfo_height(), diagnostic)
        self.assertGreaterEqual(window.plotAxes.get_window_extent(window.plotCanvas.get_renderer()).height, 120, diagnostic)
        for control in (window.stagePrimaryButton, window.stageBackButton, window.cancelButton, window.setupToggleButton,
                        window.resultViewSelector, window.resultSaveGraphButton):
            self.assertTrue(control.winfo_ismapped(), diagnostic)
            self.assertGreaterEqual(control.winfo_rooty(), window.winfo_rooty(), diagnostic)
            self.assertLessEqual(control.winfo_rooty() + control.winfo_height(), window.winfo_rooty() + window.winfo_height(), diagnostic)
            self.assertLessEqual(control.winfo_rootx() + control.winfo_width(), window.winfo_rootx() + window.winfo_width(), diagnostic)
        self.assertLessEqual(window._status_canvas.winfo_height(), tkfont.nametofont("TkDefaultFont").metrics("linespace") * 2 + 4)

    def test_analysis_results_focused_layout_preserves_state(self):
        from main.core.sample_analysis import prepare_legacy_analysis, prepare_modern_analysis
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        project.sample_name = "Long physical sample name with several acquisition details " * 8
        snapshot = create_analysis_snapshot(project)
        labels = prepare_legacy_analysis(snapshot).prepared.label_preparation_result.bin_labels_mm
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
        window.manualRangesVar.set(f"group-1:{labels[0]!r}:{labels[-1]!r}")
        window.modernMinDetectableVar.set("0.001")
        window.modernEdgesVar.set("0.001,0.01,0.1")
        window.modernReconstructVar.set(True)
        window.modernUpperTailVar.set(True)
        font_sizes = {name: tkfont.nametofont(name).cget("size") for name in tkfont.names()}
        previous_label = None
        try:
            with patch("main.gui.sample_analysis.prepare_legacy_analysis", wraps=prepare_legacy_analysis) as legacy_calls, \
                 patch("main.gui.sample_analysis.prepare_modern_analysis", wraps=prepare_modern_analysis) as modern_calls:
                for state in ("original-success", "modern-success", "compare-success", "partial-failure", "both-failed", "previous-inputs-changed"):
                    if state == "previous-inputs-changed":
                        set_calibration(project.images[0], 0.004, "mm")
                        window.resultViewVar.set(previous_label)
                        window.resultViewSelector.event_generate("<<ComboboxSelected>>")
                        self.root.update()
                        self.assertIn("Previous successful result", window.resultProvenanceVar.get())
                        self.assertIn("Inputs changed", window.resultProvenanceVar.get())
                    else:
                        window.modeVar.set("Original FOAMS 1.0.5" if state == "original-success" else
                                           "Modern analysis" if state == "modern-success" else "Compare methods")
                        window.minimumDiameterVar.set("-1" if state in ("partial-failure", "both-failed") else "2")
                        window.modernMinDetectableVar.set("" if state == "both-failed" else "0.001")
                        window.runButton.invoke()
                        self._wait_until(lambda: not window._busy, self.root)
                        if state == "original-success":
                            self.assertEqual(window.statusVar.get(), "Original run complete")
                        elif state == "modern-success":
                            self.assertEqual(window.statusVar.get(), "Modern run complete")
                            envelope = window._displayed_envelopes[0]
                            previous_label = next(label for label, saved in window._successful_results.items() if saved is envelope)
                        else:
                            self.assertEqual(window._latest_compare.legacy_result is None, state in ("partial-failure", "both-failed"))
                            self.assertEqual(window._latest_compare.modern_result is None, state == "both-failed")
                    window.inverseGraphButton.invoke()
                    self.root.update()
                    self.assertFalse(window._setup_visible)
                    for font_scale in (1, 2):
                        for name, size in font_sizes.items():
                            tkfont.nametofont(name).configure(size=size * font_scale)
                        for width, height in self._review_sizes(window):
                            self._request_geometry(window, width, height)
                            window.statusVar.set("A long operational diagnostic, retained in the scrollable status area. " * 12)
                            self.root.update()
                            self._assert_analysis_results_layout(window, width, height, font_scale, state)
                            request = window._displayed_request
                            envelopes = window._displayed_envelopes
                            provenance = window.resultProvenanceVar.get()
                            signature = window._settings_signature()
                            counts = (legacy_calls.call_count, modern_calls.call_count)
                            window.setupToggleButton.invoke()
                            self.root.update()
                            self.assertTrue(window.setupBody.winfo_ismapped())
                            self._assert_analysis_results_layout(window, width, height, font_scale,
                                                                 state + "-setup-open", focused=False)
                            if state == "compare-success" and font_scale == 2:
                                old_width = window.setupControls.cget("width")
                                old_height = window.setupControls.cget("height")
                                propagation = window.setupControls.pack_propagate()
                                try:
                                    requested_height = window.setupControls.winfo_reqheight()
                                    window.setupControls.configure(width=width * 2, height=requested_height)
                                    window.setupControls.pack_propagate(False)
                                    self.root.update()
                                    self.assertTrue(window._setup_horizontal.winfo_ismapped())
                                    self._assert_analysis_results_layout(window, width, height, font_scale,
                                                                         state + "-setup-horizontal", focused=False)
                                finally:
                                    window.setupControls.configure(width=old_width, height=old_height)
                                    window.setupControls.pack_propagate(propagation)
                                    self.root.update()
                            window.setupToggleButton.invoke()
                            self.root.update()
                            self.assertFalse(window.setupBody.winfo_ismapped())
                            self.assertIs(window._displayed_request, request)
                            self.assertEqual(window._displayed_envelopes, envelopes)
                            self.assertEqual(window.resultProvenanceVar.get(), provenance)
                            self.assertEqual(window._settings_signature(), signature)
                            self.assertEqual((legacy_calls.call_count, modern_calls.call_count), counts)
                            window.stagePrimaryButton.focus_force()
                            self.root.update()
                            reached = set()
                            for _ in range(12):
                                focused = self.root.focus_get()
                                reached.add(focused)
                                focused.event_generate("<Tab>")
                                self.root.update()
                            self.assertTrue({window.stagePrimaryButton, window.stageBackButton, window.setupToggleButton,
                                             window.resultViewSelector, window.resultSaveGraphButton}.issubset(reached))
                    for name, size in font_sizes.items():
                        tkfont.nametofont(name).configure(size=size)
        finally:
            for name, size in font_sizes.items():
                tkfont.nametofont(name).configure(size=size)
            window._on_close()

    def _assert_keyboard_traversal_reaches_primary_controls(self):
        expected = set(self.app.workspaceFocusControls)
        expected.discard(self.app.includeButton)
        visited = set()
        for scrollbar in (self.app.imagesVerticalScrollbar, self.app.imagesHorizontalScrollbar):
            if scrollbar.winfo_ismapped():
                expected.add(scrollbar)
        self.app.sampleEntry.focus_set()
        self.root.update()
        for _ in range(len(expected) + 3):
            current = self.root.focus_get()
            self.assertIsNotNone(current)
            if current in expected:
                visited.add(current)
            current.event_generate("<Tab>")
            self.root.update()
        self.assertTrue(expected.issubset(visited), "Tab traversal omitted a primary workspace control")
        sequences = ["<Shift-Tab>"]
        if self.root.tk.call("tk", "windowingsystem") == "x11":
            sequences.append("<ISO_Left_Tab>")
        for sequence in sequences:
            for source in (self.app.addImagesButton, self.app.imagesCanvas):
                self._assert_dispatched_preparation_tab(source, self.app.saveProjectButton, sequence)
            self._assert_dispatched_preparation_tab(self.app.setCalibrationButton, self.app.renameImageButton, sequence)
            previous = self.app.importMaskButton
            for scrollbar in (self.app.imagesVerticalScrollbar, self.app.imagesHorizontalScrollbar):
                if scrollbar.winfo_ismapped():
                    self._assert_dispatched_preparation_tab(scrollbar, previous, sequence)
                    previous = scrollbar
            original_state = self.app.renameImageButton.cget("state")
            try:
                self.app.renameImageButton.configure(state="disabled")
                self._assert_dispatched_preparation_tab(self.app.setCalibrationButton, self.app.addImagesButton, sequence)
                self._assert_dispatched_preparation_tab(self.app.addImagesButton, self.app.setCalibrationButton, "<Tab>")
            finally:
                self.app.renameImageButton.configure(state=original_state)
        original_groups = [(group, group.cget("width"), group.cget("height"), group.pack_propagate())
                           for group in self.app.imagesToolbarGroups]
        try:
            width = self.app.imagesCanvas.winfo_width() + 100
            for index, (group, _width, _height, _propagation) in enumerate(original_groups):
                height = 200 if index == 0 else group.winfo_reqheight()
                group.pack_propagate(False)
                group.configure(width=width, height=height)
            self.app._reflowPreparationToolbar()
            self._settle_geometry(self.root)
            self.assertTrue(self.app.imagesVerticalScrollbar.winfo_ismapped())
            self.assertTrue(self.app.imagesHorizontalScrollbar.winfo_ismapped())
            for sequence in sequences:
                self._assert_dispatched_preparation_tab(self.app.imagesVerticalScrollbar, self.app.importMaskButton, sequence)
                self._assert_dispatched_preparation_tab(self.app.imagesHorizontalScrollbar, self.app.imagesVerticalScrollbar, sequence)
        finally:
            for group, width, height, propagation in original_groups:
                group.configure(width=width, height=height)
                group.pack_propagate(propagation)
            self.app._reflowPreparationToolbar()
            self._settle_geometry(self.root)

    def _assert_dispatched_preparation_tab(self, source, expected, sequence="<Shift-Tab>"):
        source.focus_set()
        self.root.update()
        original_tags = source.bindtags()
        probe_tag = f"ReverseTabProbe{id(source)}"
        events = []
        transitions = []
        focus_notifications = []

        def record_key(event):
            delivered_sequence = "<ISO_Left_Tab>" if event.keysym == "ISO_Left_Tab" else sequence
            events.append({"keysym": event.keysym, "keycode": event.keycode, "state": event.state,
                           "widget": str(event.widget), "focus_before": str(self.root.focus_get()),
                           "bindtags": list(original_tags), "delivered_sequence": delivered_sequence,
                           "widget_binding": source.bind(delivered_sequence),
                           "shift_tab_binding": source.bind("<Shift-Tab>"),
                           "native_reverse_binding": source.bind("<ISO_Left_Tab>") if self.root.tk.call("tk", "windowingsystem") == "x11" else None,
                           "class_binding": source.bind_class(source.winfo_class(), delivered_sequence),
                           "all_binding": source.bind_class("all", delivered_sequence)})

        def record_focus(widget, detail):
            focus_notifications.append({"widget": widget, "detail": detail})
            if detail not in ("NotifyVirtual", "NotifyNonlinearVirtual"):
                transitions.append(widget)

        bindings = []
        focus_command = None
        probe_binding = None
        try:
            focus_command = self.root.register(record_focus)
            source.bindtags((probe_tag, *original_tags))
            probe_binding = self.root.bind_class(probe_tag, "<KeyPress>", record_key)
            for control in dict.fromkeys((*self.app.workspaceFocusControls,
                                         self.app.imagesVerticalScrollbar, self.app.imagesHorizontalScrollbar)):
                original_binding = control.bind("<FocusIn>")
                bindings.append((control, original_binding))
                self.root.tk.call("bind", str(control), "<FocusIn>", f"+{focus_command} %W %d")
            source.event_generate(sequence, when="tail")
            self.root.update()
            self._record_geometry(self.root, "forward-tab" if sequence == "<Tab>" else "reverse-tab", generated_sequence=sequence,
                                  source=str(source), expected=str(expected), delivered_events=events,
                                  focus_transitions=transitions, final_focus=str(self.root.focus_get()),
                                  focus_notifications=focus_notifications,
                                  font_size=tkfont.nametofont("TkDefaultFont").cget("size"))
            if self.root.focus_get() is not expected or transitions != [str(expected)]:
                artifacts = Path(os.environ.get("PYRO_FOAMS_GUI_ARTIFACTS", "main/tests/gui_smoke_artifacts"))
                self._capture_workspace(artifacts, "keyboard-navigation-failure.png")
            self.assertEqual(len(events), 1, repr(events))
            self.assertEqual(transitions, [str(expected)], repr(events))
            self.assertIs(self.root.focus_get(), expected, repr(events))
            if expected in self.app._preparationControls:
                canvas = self.app.imagesCanvas
                self.assertGreaterEqual(expected.winfo_rootx(), canvas.winfo_rootx(), repr(events))
                self.assertGreaterEqual(expected.winfo_rooty(), canvas.winfo_rooty(), repr(events))
                self.assertLessEqual(expected.winfo_rootx() + expected.winfo_width(), canvas.winfo_rootx() + canvas.winfo_width(), repr(events))
                self.assertLessEqual(expected.winfo_rooty() + expected.winfo_height(), canvas.winfo_rooty() + canvas.winfo_height(), repr(events))
        finally:
            source.bindtags(original_tags)
            if probe_binding is not None:
                self.root.unbind_class(probe_tag, "<KeyPress>")
                self.root.deletecommand(probe_binding)
            for control, binding in bindings:
                self.root.tk.call("bind", str(control), "<FocusIn>", binding)
            if focus_command is not None:
                self.root.deletecommand(focus_command)

    def test_keyboard_probe_cleanup_allows_fresh_root_fonts(self):
        source = self.app.addImagesButton
        original_tags = source.bindtags()
        original_focus = source.bind("<FocusIn>")
        with patch.object(self.root, "bind_class", side_effect=RuntimeError("injected probe registration failure")):
            with self.assertRaisesRegex(RuntimeError, "injected probe registration failure"):
                self._assert_dispatched_preparation_tab(source, self.app.saveProjectButton)
        self.assertEqual(source.bindtags(), original_tags)
        self.assertEqual(source.bind("<FocusIn>"), original_focus)
        for _ in range(3):
            for source, expected in ((self.app.addImagesButton, self.app.saveProjectButton),
                                     (self.app.imagesCanvas, self.app.saveProjectButton),
                                     (self.app.setCalibrationButton, self.app.renameImageButton)):
                original_tags = source.bindtags()
                original_focus = source.bind("<FocusIn>")
                self._assert_dispatched_preparation_tab(source, expected)
                self.assertEqual(source.bindtags(), original_tags)
                self.assertEqual(source.bind("<FocusIn>"), original_focus)
                self.assertEqual(self.root.bind_class(f"ReverseTabProbe{id(source)}", "<KeyPress>"), "")
        preprocessing.cancel_debounced_callbacks(self.root)
        self.root.destroy()
        self.root = tk.Tk()
        self.root.report_callback_exception = self._report_callback_exception
        self.assertGreater(tkfont.nametofont("TkDefaultFont").metrics("linespace"), 0)
        self.assertGreater(tkfont.nametofont("TkDefaultFont", root=self.root).metrics("linespace"), 0)
        self.root.update()

    def test_saved_runs_reopen_inspect_and_export_without_science(self):
        from main.core.sample_analysis import prepare_legacy_analysis
        from main.core.sample_project_io import open_project, save_project
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        project.sample_name = 'Sample, "pore"\n\u00e9vidence'
        snapshot = create_analysis_snapshot(project)
        labels = prepare_legacy_analysis(snapshot).prepared.label_preparation_result.bin_labels_mm
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
        window.manualRangesVar.set(f"group-1:{labels[0]!r}:{labels[-1]!r}")
        window.modernMinDetectableVar.set("0.001")
        window.modernEdgesVar.set("0.001,0.01,0.1")
        for mode in ("Original FOAMS 1.0.5", "Modern analysis", "Compare methods"):
            window.modeVar.set(mode)
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root)
            self.assertIsNotNone(window._displayed_request)
            self.assertEqual(project.analysis_runs[-1].run_id, window._displayed_request.request_id)
        record_a = project.analysis_runs[0]
        before = tuple(run.payload for run in project.analysis_runs)
        set_calibration(project.images[0], 0.004, "mm")
        set_analysis_included(project.images[1], False)
        project.sample_name = "Changed sample display name"
        window.modeVar.set("Modern analysis")
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertEqual(tuple(run.payload for run in project.analysis_runs[:3]), before)
        self.assertEqual(len(project.analysis_runs), 4)
        window._on_close()
        with tempfile.TemporaryDirectory() as folder:
            project_folder = Path(folder) / "project"
            save_project(project, project_folder)
            with contextlib.ExitStack() as mocks:
                for name in ("prepare_legacy_analysis", "prepare_modern_analysis", "analyze_legacy_prepared", "analyze_modern_prepared"):
                    mocks.enter_context(patch("main.gui.sample_analysis." + name, side_effect=AssertionError("history reran science")))
                restored = open_project(project_folder)
                self.assertEqual(tuple(run.payload for run in restored.analysis_runs[:3]), before)
                window = sample_analysis.SampleAnalysisWorkspace(self.root, restored, create_analysis_snapshot(restored))
                self.root.update()
                self.assertIsNone(window._displayed_request)
                label = next(label for label, record in window._saved_labels.items() if record.run_id == record_a.run_id)
                window.resultViewVar.set(label)
                window.resultViewSelector.event_generate("<<ComboboxSelected>>")
                self._wait_until(lambda: window._selected_saved_run is not None, self.root)
                self.assertEqual(window._selected_saved_run.payload, record_a.payload)
                self.assertEqual(window._distribution_rows, record_a.data()["tables"]["distributions"])
                self.assertEqual(window._object_rows, record_a.data()["tables"]["objects"])
                self.assertIn("Inputs changed", window.resultProvenanceVar.get())
                self.assertIn("Previous saved run", window.resultProvenanceVar.get())
                inputs = tuple(image.accepted_snapshot.snapshot_id for image in restored.images if image.analysis_included)
                window.useRunSettingsButton.invoke()
                self.assertEqual(tuple(image.accepted_snapshot.snapshot_id for image in restored.images if image.analysis_included), inputs)
                self.assertEqual(len(restored.analysis_runs), 4)
                for tab in (window._overview_frame, window.objectsTable.master, window.distributionTable.master, window._plot_frame):
                    window.resultsNotebook.select(tab)
                    self.root.update()
                artifacts = Path(os.environ.get("PYRO_FOAMS_GUI_ARTIFACTS", "main/tests/gui_smoke_artifacts"))
                self._capture_owned_window(window, "analysis-22-reopened-stale-run.png", artifacts)
                export_parent = Path(folder) / "exports"
                export_parent.mkdir()
                with patch("main.gui.sample_analysis.filedialog.askdirectory", return_value=str(export_parent)):
                    window.exportRunButton.invoke()
                self._wait_until(lambda: not window._exporting, self.root)
                self.assertIn("Export complete", window.statusVar.get())
                destination = export_parent / ("run-" + record_a.run_id)
                manifest = json.loads((destination / "manifest.json").read_text())
                self.assertEqual(manifest["run_id"], record_a.run_id)
                self.assertEqual((destination / "original_compatible" / "manifest.json").read_bytes(),
                    restored.analysis_assets[next(item["sha256"] for item in record_a.data()["canonical_original"] if item["filename"] == "manifest.json")])
                self._capture_owned_window(window, "analysis-22-export-complete.png", artifacts)
                window._on_close()

    def test_large_saved_object_pages_and_history_cancel_do_not_rerun(self):
        project = create_project("Large native object table")
        image = add_image(project, np.zeros((128, 128), dtype=np.uint8), "large.png")
        labels = np.zeros((128, 128), dtype=np.int32)
        for index in range(900):
            row, column = 2 + (index // 30) * 4, 2 + (index % 30) * 4
            labels[row:row + 2, column:column + 2] = index + 1
        update_draft(image, mask=(labels > 0).astype(np.uint8) * 255, labels=labels, settings={})
        accept_draft(image)
        set_calibration(image, 0.001, "mm")
        set_analysis_included(image, True)
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        window.modeVar.set("Modern analysis")
        window.modernMinDetectableVar.set("0.0001")
        window.modernEdgesVar.set("0.0001,0.001,0.01")
        responsive = []
        self.root.after(10, lambda: responsive.append(True))
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertTrue(responsive)
        self.assertEqual(len(window._object_rows), 900)
        self.assertEqual(len(window.objectsTable.get_children()), 250)
        record = project.analysis_runs[-1]
        label = next(label for label, saved in window._saved_labels.items() if saved is record)
        original_request = window._displayed_request
        with patch("main.gui.sample_analysis.prepare_modern_analysis", side_effect=AssertionError("paging reran science")):
            started = time.monotonic()
            window._page_objects(1)
            self.root.update()
            self.assertLess(time.monotonic() - started, 2)
            self.assertEqual(len(window.objectsTable.get_children()), 250)
            window.resultViewVar.set(label)
            window.resultViewSelector.event_generate("<<ComboboxSelected>>")
            window.cancelButton.invoke()
            self.root.update()
            self.assertIs(window._displayed_request, original_request)
            self.assertIsNone(window._selected_saved_run)
            self.assertEqual(len(project.analysis_runs), 1)
            window.resultViewVar.set(label)
            window.resultViewSelector.event_generate("<<ComboboxSelected>>")
            self._wait_until(lambda: window._selected_saved_run is not None, self.root)
            self.assertEqual(window._selected_saved_run.run_id, record.run_id)
            self.assertEqual(len(window.objectsTable.get_children()), 250)
        window._on_close()

    def test_history_route_without_valid_current_inputs(self):
        from main.core.sample_project_io import open_project, save_project
        from main.tests.test_analysis_runs import TestSavedAnalysisRuns

        for case in ("excluded", "uncalibrated", "unavailable"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as folder:
                project, projection, _ = TestSavedAnalysisRuns().completed("Modern analysis")
                if case == "uncalibrated":
                    set_calibration(project.images[0], None, None)
                else:
                    for image in project.images:
                        set_analysis_included(image, False)
                root = Path(folder) / "project"
                save_project(project, root)
                if case == "unavailable":
                    (root / projection.record.index_entry()["path"]).write_bytes(b"corrupt history")
                restored = open_project(root)
                self.app.project = restored
                self.app._refreshProjectBackedLists()
                with contextlib.ExitStack() as mocks:
                    mocks.enter_context(patch("main.gui.preprocessing.create_analysis_snapshot", side_effect=AssertionError("history required current inputs")))
                    for function in ("prepare_legacy_analysis", "prepare_modern_analysis", "analyze_legacy_prepared", "analyze_modern_prepared"):
                        mocks.enter_context(patch("main.gui.sample_analysis." + function, side_effect=AssertionError("history ran science")))
                    previous_windows = set(self._top_levels(self.root))
                    self.app.resultsHistoryButton.invoke()
                    self.root.update()
                    window = next(child for child in self._top_levels(self.root)
                                  if child not in previous_windows and isinstance(child, sample_analysis.SampleAnalysisWorkspace))
                    self.assertIsNone(window.snapshot)
                    if case == "unavailable":
                        self.assertIn("unavailable", window.statusVar.get())
                        self.assertIn("Unavailable historical runs", window.resultsText.get("1.0", "end"))
                    else:
                        self._wait_until(lambda: window._selected_saved_run is not None, self.root)
                        self.assertEqual(window._selected_saved_run.payload, projection.record.payload)
                        self.assertIn("Current inputs unavailable", window.resultProvenanceVar.get())
                        window.saveSetupButton.invoke()
                        self.assertIn("Setup saved", window.statusVar.get())
                        window.useRunSettingsButton.invoke()
                        self.assertIsNone(window.snapshot)
                        output = Path(folder) / "exports"
                        output.mkdir()
                        with patch("main.gui.sample_analysis.filedialog.askdirectory", return_value=str(output)):
                            window.exportRunButton.invoke()
                        self._wait_until(lambda: not window._exporting, self.root)
                        manifest = json.loads((output / ("run-" + projection.record.run_id) / "manifest.json").read_text())
                        self.assertEqual(manifest["run_id"], projection.record.run_id)
                        window.runButton.invoke()
                        self.assertIn("Validation failed", window.statusVar.get())
                        self.assertEqual(window._selected_saved_run.run_id, projection.record.run_id)
                        self._capture_owned_window(window, "analysis-22a-history-only-" + case + ".png")
                    window._on_close()

    def test_delayed_history_selection_is_owned_by_view_intent(self):
        from main.core.run_exports import run_tables as real_tables
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        window.modeVar.set("Modern analysis")
        window.modernMinDetectableVar.set("0.001")
        window.modernEdgesVar.set("0.001,0.01,0.1")
        for _ in range(2):
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root)
        run_a, run_b = project.analysis_runs
        label_a = next(label for label, run in window._saved_labels.items() if run.run_id == run_a.run_id)
        label_b = next(label for label, run in window._saved_labels.items() if run.run_id == run_b.run_id)
        previous_live = next(label for label, envelope in window._successful_results.items() if envelope.request.request_id == run_a.run_id)

        def select(label):
            window.resultViewVar.set(label)
            window._select_result_view()

        def signature():
            return (window.resultViewVar.get(), window._selected_saved_run, window._displayed_request,
                    window.resultProvenanceVar.get(), window.overviewText.get("1.0", "end"),
                    tuple(window.distributionTable.item(row, "values") for row in window.distributionTable.get_children()),
                    tuple(window.objectsTable.item(row, "values") for row in window.objectsTable.get_children()),
                    tuple((line.get_label(), tuple(line.get_xdata()), tuple(line.get_ydata())) for line in window.plotAxes.lines),
                    window._table_run_id, window.plotTypeVar.get(), window.plotScaleVar.get(),
                    json.dumps(window._plotted_metadata, sort_keys=True))

        expected = signature()
        with patch("main.gui.sample_analysis.run_tables", side_effect=ValueError("injected history load failure")):
            select(label_a)
            self._wait_until(lambda: not window._history_loading, self.root)
        self.assertEqual(signature(), expected)
        self.assertIn("History load failed", window.statusVar.get())
        count = len(project.analysis_runs)
        window.prepareButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertFalse(window._object_rows)
        self.assertFalse(window._distribution_rows)
        self.assertFalse(window.overviewText.get("1.0", "end").strip())
        self.assertIsNone(window._table_run_id)
        self.assertEqual(len(project.analysis_runs), count)
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)

        for destination in ("Current request", previous_live, label_b, "plot", "calculate", "cancel", "session", "close"):
            with self.subTest(destination=destination):
                select("Current request")
                expected_request = window._displayed_request
                entered, release, completed = threading.Event(), threading.Event(), threading.Event()
                queued = threading.Event()
                put = window._history_queue.put
                def record_put(item):
                    put(item)
                    if item[1].run_id == run_a.run_id:
                        queued.set()
                def delayed(record):
                    if record.run_id == run_a.run_id:
                        entered.set()
                        if not release.wait(5):
                            raise RuntimeError("history barrier timeout")
                    try:
                        return real_tables(record)
                    finally:
                        completed.set()
                try:
                    with patch("main.gui.sample_analysis.run_tables", side_effect=delayed), patch.object(window._history_queue, "put", side_effect=record_put):
                        select(label_a)
                        self._wait_until(entered.is_set, self.root)
                        if destination == "calculate":
                            window.runButton.invoke()
                            self.assertEqual(str(window.cancelButton.cget("state")), "normal")
                        elif destination == "cancel":
                            window.cancelButton.invoke()
                        elif destination == "plot":
                            window.plotTypeVar.set(sample_analysis.NV_PLOT)
                            window.plotTypeSelector.event_generate("<<ComboboxSelected>>")
                        elif destination == "close":
                            window._on_close()
                        elif destination == "session":
                            original_project_id = project.project_id
                            project.project_id = "replaced-project-session"
                        else:
                            select(destination)
                            if destination == label_b:
                                self._wait_until(lambda: window._selected_saved_run is not None, self.root)
                        if destination not in ("close", "session"):
                            expected = signature()
                        release.set()
                        self._wait_until(queued.is_set, self.root)
                        if destination == "close":
                            self.assertFalse(window.winfo_exists())
                            continue
                        if destination == "session":
                            self._wait_until(lambda: not window._history_loading, self.root)
                            self.assertIs(window._displayed_request, expected_request)
                            project.project_id = original_project_id
                            continue
                        if destination == "calculate":
                            self._wait_until(lambda: not window._busy, self.root)
                            self.assertNotEqual(window._displayed_request.request_id, run_a.run_id)
                            self.assertIsNone(window._selected_saved_run)
                            self.assertEqual(str(window.cancelButton.cget("state")), "disabled")
                        else:
                            self.root.update()
                            window._poll_history()
                            self.assertEqual(signature(), expected)
                            if destination in ("Current request", label_b):
                                self._capture_owned_window(window, "analysis-22a-switch-" + ("current" if destination == "Current request" else "saved") + ".png")
                finally:
                    release.set()
        self.assertEqual(project.analysis_runs[0].run_id, run_a.run_id)

    def test_jeppsson_run_graphs_save_reopen_and_export(self):
        import csv

        from main.core.sample_project_io import open_project, save_project
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        for image in project.images[:2]:
            set_calibration(image, 3.0, "um")
        mask = np.zeros((40, 40), dtype=np.uint8)
        mask[2:6, 2:6] = 255
        mask[10:16, 10:16] = 255
        mask[23:32, 23:32] = 255
        update_draft(project.images[0], mask=mask, labels=None, settings={})
        accept_draft(project.images[0])
        update_draft(project.images[1], mask=np.zeros((40, 40), dtype=np.uint8), labels=None, settings={})
        accept_draft(project.images[1])
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        window.modeVar.set(sample_analysis.MODE_INVERSE_RADIUS)
        window.stageVar.set("Analysis")
        window.inverseAdvancedButton.invoke()
        self.root.update()
        window.methodPresetSelector.focus_force()
        reached = set()
        for _ in range(100):
            focused = self.root.focus_get()
            if focused is not None:
                reached.add(focused)
                focused.event_generate("<Tab>")
            self.root.update()
        required = {window._committed_fields[key][1].entry for key in ("inverse_min", "inverse_max", "inverse_bandwidth")}
        required.update(window.inverseConfirmations)
        self.assertTrue(required.issubset(reached), str(required - reached))
        window._setup_canvas.yview_moveto(0)
        self.root.update()
        self._capture_owned_window(window, "analysis-30-synthetic-settings.png")
        for key, value in (("inverse_min", "2"), ("inverse_max", "80")):
            number = window._committed_fields[key][1]
            number.text.set(value)
            self.assertTrue(number.commit())
        for variable in (window.inverseIndependentVar, window.inverseExposureVar, window.inverseSpheresVar):
            variable.set(True)
        captured = []
        real_analysis = sample_analysis.analyze_inverse_radius
        def capture_analysis(snapshot, config):
            result = real_analysis(snapshot, config)
            captured.append((config, result))
            return result
        from main.core import sample_analysis as scientific_analysis
        with patch("main.gui.sample_analysis.analyze_inverse_radius", side_effect=capture_analysis), \
             patch("main.core.sample_analysis.estimate_accepted_snapshot", wraps=scientific_analysis.estimate_accepted_snapshot) as estimator, \
             patch("main.core.sample_analysis.reconstruct_inverse_saltykov", wraps=scientific_analysis.reconstruct_inverse_saltykov) as solver:
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root, timeout=90)
            self.assertEqual(estimator.call_count, 1)
            self.assertEqual(solver.call_count, 1)
            self.assertIs(solver.call_args.args[0], captured[0][1].kde)
        self.assertTrue(project.analysis_runs, window.statusVar.get())
        first = project.analysis_runs[-1]
        self.assertEqual(first.outcomes, ("success",), window.statusVar.get())
        native = first.data()["methods"][0]["native"]
        self.assertEqual(len(native["kde"]["fields"]), 2)
        self.assertAlmostEqual(native["kde"]["reliable_lower_mm"], 0.001)
        self.assertAlmostEqual(native["kde"]["reliable_upper_mm"], 0.04)
        self.assertEqual(window.plotTypeVar.get(), sample_analysis.RADIUS_3D_PLOT)
        self.assertEqual(len(native["reconstruction"]["centers_mm"]), 500)
        self.assertAlmostEqual(captured[0][0].min_detectable_diameter, 0.002)
        public = captured[0][1]
        self.assertIs(public.reconstruction.input_result, public.kde)
        line = window.plotAxes.lines[0]
        np.testing.assert_allclose(line.get_xdata(), public.reconstruction.operator.centers_mm * 1000)
        np.testing.assert_allclose(line.get_ydata(), [float("nan") if value is None else value * 0.001
            for value in public.reconstruction.final_3d_per_mm3_per_mm_radius], equal_nan=True)
        window.plotAxes.set_xlim(1, 20)
        self.root.update()
        self.assertEqual(window.plotAxes.get_xlim(), (1.0, 20.0))
        sizes = self._review_sizes(window)
        fonts = {name: tkfont.nametofont(name).cget("size") for name in tkfont.names()}
        try:
            for font_scale in (1, 2):
                for name, size in fonts.items():
                    tkfont.nametofont(name).configure(size=size * font_scale)
                for width, height in sizes:
                    self._request_geometry(window, width, height)
                    self._assert_analysis_results_layout(window, width, height, font_scale, "30-synthetic-3d")
        finally:
            for name, size in fonts.items():
                tkfont.nametofont(name).configure(size=size)
        window.plotTypeVar.set(sample_analysis.RADIUS_FIT_PLOT)
        window._refresh_graph()
        self.assertEqual([line.get_label() for line in window.plotAxes.lines],
                         ["Measured 2D KDE on inverse grid", "Predicted 2D sections"])
        if public.reconstruction is not None:
            np.testing.assert_allclose(window.plotAxes.lines[0].get_ydata(), np.asarray(public.reconstruction.observed_2d_per_mm2_per_mm_radius) * 0.001)
            np.testing.assert_allclose(window.plotAxes.lines[1].get_ydata(), np.asarray(public.reconstruction.predicted_2d_per_mm2_per_mm_radius) * 0.001)
        self._capture_owned_window(window, "analysis-30-synthetic-fit.png")
        window.plotTypeVar.set(sample_analysis.RADIUS_2D_PLOT)
        window.plotXAxisVar.set("Diameter")
        window.plotDensityUnitsVar.set("Match display units")
        window._refresh_graph()
        point = window._plotted_metadata["series"][0]["displayed_points"][0]
        self.assertAlmostEqual(point["coordinate"], native["kde"]["grid_mm"][0] * 2000)
        self.assertAlmostEqual(point["density"], native["kde"]["intensity_per_mm2_per_mm"][0] * 0.001 ** 3 / 2)
        np.testing.assert_allclose(window.plotAxes.lines[0].get_xdata(), np.asarray(public.kde.grid_mm) * 2000)
        np.testing.assert_allclose(window.plotAxes.lines[0].get_ydata(), np.asarray(public.kde.intensity_per_mm2_per_mm) * 0.001 ** 3 / 2)
        self._capture_owned_window(window, "analysis-30-synthetic-measured.png")
        for unit in sample_analysis.LENGTH_UNITS:
            scale = sample_analysis.unit_scale(unit)
            window.displayUnitVar.set(unit)
            for coordinate in ("Radius", "Diameter"):
                factor = 2 if coordinate == "Diameter" else 1
                window.plotXAxisVar.set(coordinate)
                for denominator_mode in ("Canonical mm", "Match display units"):
                    window.plotDensityUnitsVar.set(denominator_mode)
                    window.plotTypeVar.set(sample_analysis.RADIUS_3D_PLOT)
                    window._refresh_graph()
                    values = window._plotted_metadata["series"][0]["displayed_points"]
                    integral = sum(point["density"] * width * factor / scale for point, width in zip(values, public.reconstruction.operator.widths_mm) if point["density"] is not None)
                    denominator_scale = scale if denominator_mode == "Match display units" else 1
                    self.assertAlmostEqual(integral / denominator_scale ** 3, public.reconstruction.integrated_3d_abundance_per_mm3)
                    window.plotTypeVar.set(sample_analysis.RADIUS_FIT_PLOT)
                    window._refresh_graph()
                    points = window._plotted_metadata["series"][0]["displayed_points"]
                    integral_2d = sum(point["density"] * width * factor / scale for point, width in zip(points, public.reconstruction.operator.widths_mm))
                    canonical_2d = sum(value * width for value, width in zip(public.reconstruction.observed_2d_per_mm2_per_mm_radius, public.reconstruction.operator.widths_mm))
                    self.assertAlmostEqual(integral_2d / denominator_scale ** 2, canonical_2d)
        window.displayUnitVar.set("µm")
        window.plotDensityUnitsVar.set("Match display units")
        window.plotXAxisVar.set("Diameter")
        window.stageVar.set("Analysis")
        number = window._committed_fields["inverse_min"][1]
        number.text.set("4")
        self.assertTrue(number.commit())
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root, timeout=90)
        self.assertEqual(len(project.analysis_runs), 2)
        self.assertNotEqual(first.run_id, project.analysis_runs[-1].run_id)
        from main.core.sample_analysis import prepare_legacy_analysis
        labels = prepare_legacy_analysis(create_analysis_snapshot(project)).prepared.label_preparation_result.bin_labels_mm
        window.modeVar.set(sample_analysis.MODE_ORIGINAL)
        window.selectionModeVar.set("manual")
        window.manualRangesVar.set(f"group-1:{labels[0]!r}:{labels[-1]!r}")
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root, timeout=90)
        original = project.analysis_runs[-1]
        self.assertEqual(original.preset, sample_analysis.MODE_ORIGINAL)
        self.assertEqual(original.outcomes, ("success",), window.statusVar.get())
        self.assertEqual([(image["image_id"], image["snapshot_id"]) for image in first.data()["images"]],
                 [(image["image_id"], image["snapshot_id"]) for image in original.data()["images"]])
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_project(project, root / "project")
            restored = open_project(root / "project")
            set_analysis_included(restored.images[0], False)
            reopened = sample_analysis.SampleAnalysisWorkspace(self.root, restored, create_analysis_snapshot(restored))
            self.root.update()
            label = next(label for label, run in reopened._saved_labels.items() if run.run_id == first.run_id)
            with patch("main.core.sample_analysis.estimate_accepted_snapshot", side_effect=AssertionError("KDE rerun")), \
                 patch("main.core.sample_analysis.reconstruct_inverse_saltykov", side_effect=AssertionError("inverse rerun")):
                reopened.resultViewVar.set(label)
                reopened._select_result_view()
                self._wait_until(lambda: not reopened._history_loading, self.root)
                self.assertEqual(reopened._selected_saved_run.run_id, first.run_id)
                reopened.plotTypeVar.set(sample_analysis.RADIUS_FIT_PLOT)
                reopened._refresh_graph()
                self.assertEqual(reopened._plotted_metadata["run_id"], first.run_id)
                self.assertEqual(reopened._plotted_metadata["series"][0]["source_table"], "inverse_grid.csv")
                with patch("main.gui.sample_analysis.filedialog.asksaveasfilename", return_value=str(root / "graph.png")):
                    reopened._save_graph()
                figure_metadata = json.loads((root / "graph.png.json").read_text(encoding="utf-8"))
                self.assertEqual(figure_metadata["run_id"], first.run_id)
                with patch("main.gui.sample_analysis.filedialog.askdirectory", return_value=str(root)):
                    reopened._export_run()
                    self._wait_until(lambda: not reopened._exporting, self.root)
                output = root / ("run-" + first.run_id)
            with (output / "inverse_grid.csv").open(encoding="utf-8", newline="") as handle:
                rows = list(csv.DictReader(handle))
            total = sum(float(row["supported_cell_abundance_per_mm3"]) for row in rows if row["supported_cell_abundance_per_mm3"])
            self.assertAlmostEqual(total, native["reconstruction"]["integrated_3d_abundance_per_mm3"])
            displayed = figure_metadata["series"][0]["displayed_points"][0]
            self.assertEqual(displayed["row_ordinal"], int(rows[0]["row_ordinal"]))
            self.assertAlmostEqual(displayed["coordinate"], float(rows[0]["center_radius_mm"]) * 1000)
            self.assertTrue(all(row["run_id"] == first.run_id for row in rows))
            sample_row = next(row for row in rows if row["final_3d_per_mm3_per_mm_radius"])
            print("SYNTHETIC_30_EXAMPLE: " + json.dumps({"row": sample_row, "integral_per_mm3": total}), flush=True)

    def test_jeppsson_invalid_partial_cancelled_and_stale(self):
        from main.core.inverse_saltykov import RadiusInverseConvergenceError
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, snapshot = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
        window.modeVar.set(sample_analysis.MODE_INVERSE_RADIUS)
        self.assertIn("one resolution", window._current_input_problem())
        self.assertEqual(sum(image.analysis_included for image in project.images), 3)
        set_analysis_included(project.images[2], False)
        window.stageVar.set("Analysis")
        window.runButton.invoke()
        self.assertFalse(window._busy)
        self.assertIn("diameter", window.statusVar.get().lower())
        number = window._committed_fields["inverse_min"][1]
        number.text.set("0")
        number.commit()
        window.runButton.invoke()
        self.assertIn("confirm", window.statusVar.get().lower())
        for variable in (window.inverseIndependentVar, window.inverseExposureVar, window.inverseSpheresVar):
            variable.set(True)
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root, timeout=90)
        self.assertEqual(project.analysis_runs[-1].outcomes, ("failed",))
        self.assertIn("explicit", window.statusVar.get().lower())
        bandwidth = window._committed_fields["inverse_bandwidth"][1]
        bandwidth.text.set("3")
        bandwidth.commit()
        failure = RadiusInverseConvergenceError("synthetic nonconvergence", last_iterate=[1], solver_status=0)
        with patch("main.core.sample_analysis.reconstruct_inverse_saltykov", side_effect=failure):
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root, timeout=90)
        partial = project.analysis_runs[-1]
        self.assertEqual(partial.outcomes, ("partial",))
        self.assertEqual(window.plotTypeVar.get(), sample_analysis.RADIUS_2D_PLOT)
        self.assertIsNone(partial.data()["methods"][0]["native"]["reconstruction"])
        self.assertIn("nonconvergence", partial.data()["methods"][0]["diagnostics"][0]["message"])
        with tempfile.TemporaryDirectory() as folder:
            from main.core.run_exports import export_selected_run
            output = export_selected_run(partial, project.analysis_assets, Path(folder) / "partial")
            self.assertGreater((output / "inverse_kde.csv").stat().st_size, 200)
            self.assertEqual(len((output / "inverse_grid.csv").read_text(encoding="utf-8").splitlines()), 1)
            self.assertIn("nonconvergence", (output / "diagnostics.csv").read_text(encoding="utf-8"))
        count = len(project.analysis_runs)
        for cancel in (True, False):
            entered, release = threading.Event(), threading.Event()
            def blocked(*_args):
                entered.set()
                release.wait(10)
                raise ValueError("synthetic delayed failure")
            try:
                with patch("main.gui.sample_analysis.analyze_inverse_radius", side_effect=blocked):
                    window.runButton.invoke()
                    self._wait_until(entered.is_set, self.root)
                    if cancel:
                        window._cancel_job()
                    else:
                        window.inverseMinVar.set("0.001")
                    release.set()
                    if not cancel:
                        self._wait_until(lambda: not window._busy, self.root)
                        self.assertIn("stale", window.statusVar.get().lower())
                    else:
                        self._wait_until(lambda: not window._worker.is_alive(), self.root)
                    self.assertEqual(len(project.analysis_runs), count)
            finally:
                release.set()

    def test_inverse_graphs_method_controls_and_saved_figure_identity(self):
        from main.core.analysis_plots import NA_PLOT, NV_PLOT
        from main.core.sample_analysis import prepare_legacy_analysis
        from main.core.sample_project_io import open_project, save_project
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        snapshot = create_analysis_snapshot(project)
        labels = prepare_legacy_analysis(snapshot).prepared.label_preparation_result.bin_labels_mm
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, snapshot)
        self.root.update()
        self.assertTrue(window.originalSettings.winfo_ismapped())
        self.assertFalse(window.modernSettings.winfo_ismapped())
        self.assertFalse(window.settingRows["manual"].winfo_ismapped())
        self.assertFalse(window.advancedOriginalSettings.winfo_ismapped())
        window.selectionModeVar.set("manual")
        window.volumeModeVar.set("known_vesicularity")
        window.shapeModeVar.set("updated_minimum")
        window.advancedOriginalButton.invoke()
        self.root.update()
        for key in ("manual", "vesicularity", "shape_minimum", "perimeter"):
            self.assertTrue(window.settingRows[key].winfo_ismapped(), key)
        window.modeVar.set("Compare methods")
        self.root.update()
        self.assertTrue(window.originalSettingsToggle.winfo_ismapped())
        self.assertTrue(window.modernSettingsToggle.winfo_ismapped())
        for button, frame in ((window.originalSettingsToggle, window.originalSettings), (window.modernSettingsToggle, window.modernSettings)):
            button.invoke()
            self.root.update()
            self.assertFalse(frame.winfo_ismapped())
            button.invoke()
        window.modeVar.set("Original FOAMS 1.0.5")
        window.volumeModeVar.set("unnormalized")
        window.shapeModeVar.set("initial_analysis")
        window.knownVesicularityVar.set("unfinished inactive value")
        window.shapeMinimumVar.set("unfinished inactive value")
        window.manualRangesVar.set(f"group-1:{labels[0]!r}:{labels[-1]!r}")
        window.modernMinDetectableVar.set("0.001")
        window.modernEdgesVar.set("0.001,0.01,0.1")

        def finish():
            self._wait_until(lambda: not window._busy, self.root)
            self.assertNotIn("failed", window.statusVar.get().lower(), window.resultsText.get("1.0", "end"))

        window.runButton.invoke()
        finish()
        original = window._latest_legacy
        original_record = project.analysis_runs[-1]
        window.inverseGraphButton.invoke()
        self.root.update()
        line = next(line for line in window.plotAxes.lines if line.get_label() == "Original FOAMS 3D conversion")
        np.testing.assert_array_equal(line.get_xdata(), [row.label_mm for row in original.analysis.binned_selection_result.rows])
        np.testing.assert_array_equal(line.get_ydata(), original.analysis.conversion_result.signed_nv_per_mm3)
        self.assertEqual(window.plotAxes.get_yscale(), "linear")
        self.assertTrue(any(line.get_label() == "Zero" for line in window.plotAxes.lines))
        self._capture_owned_window(window, "analysis-24-original-inverse.png")
        current = window._capture_view()
        for values in ((0.0,), (-2.0,), (-1.0, -3.0), (-1.0, 0.0, 2.0, -4.0)):
            data = original_record.data()
            data["run_id"] = "synthetic-render-edge-case"
            native = data["methods"][0]["native"]
            native["selected"]["rows"] = native["selected"]["rows"][:len(values)]
            for row in native["selected"]["rows"]:
                row["label_mm"] = 0.1
            native["conversion"]["signed_nv_per_mm3"] = list(values)
            data["tables"]["distributions"] = [row for row in data["tables"]["distributions"] if row["stage"] == "selected"][:len(values)]
            window._render_inverse_graph(data)
            line = next(line for line in window.plotAxes.lines if line.get_label() == "Original FOAMS 3D conversion")
            np.testing.assert_array_equal(line.get_xdata(), [0.1] * len(values))
            np.testing.assert_array_equal(line.get_ydata(), values)
        window._restore_view(current)
        window.plotScaleVar.set("Log Y")
        window._graph_option_changed("Y axis")
        expected_negative = sum(value < 0 for value in original.analysis.conversion_result.signed_nv_per_mm3)
        expected_zero = sum(value == 0 for value in original.analysis.conversion_result.signed_nv_per_mm3)
        self.assertEqual(window._plotted_metadata["omitted"]["negative"], expected_negative)
        self.assertEqual(window._plotted_metadata["omitted"]["zero"], expected_zero)
        window.signedGraphButton.invoke()
        self.assertEqual(window.plotAxes.get_yscale(), "linear")

        window._set_setup_visible(True)
        window.modeVar.set("Modern analysis")
        self.root.update()
        self.assertFalse(window.originalSettings.winfo_ismapped())
        self.assertTrue(window.modernSettings.winfo_ismapped())
        self.assertFalse(window.suggestButton.winfo_ismapped())
        self.assertFalse(window.shapeUpdateButton.winfo_ismapped())
        self.assertFalse(window.settingRows["segments"].winfo_ismapped())
        self.assertFalse(window.modernUpperTailCheck.winfo_ismapped())
        self.assertIn("Minimum pore diameter reliably detectable", window.detectionHelp.cget("text"))
        window.methodPresetSelector.focus_force()
        reached = set()
        for _ in range(70):
            focused = self.root.focus_get()
            reached.add(focused)
            focused.event_generate("<Tab>")
            self.root.update()
        self.assertTrue({window.settingInputs["detection"], window.classModeSelector}.issubset(reached))
        self.assertFalse({window.settingInputs[key] for key in window.settingInputs if key not in ("detection", "edges")}.intersection(reached))
        self.assertNotIn(window.modernUpperTailCheck, reached)
        window._reveal_control(window.settingInputs["detection"], window._setup_canvas, window.setupControls)
        self._capture_owned_window(window, "analysis-24-modern-settings.png")
        for field, variable in (("detection", window.modernMinDetectableVar), ("reliability", window.modernMaxReliableVar), ("edges", window.modernEdgesVar)):
            previous = variable.get()
            variable.set("unfinished")
            window.runButton.invoke()
            self._wait_until(lambda: not window._busy, self.root)
            self.assertIn("dup.png", window._modern_feedback[field].cget("text"))
            variable.set(previous)
        window.runButton.invoke()
        finish()
        window.inverseGraphButton.invoke()
        self.root.update()
        self.assertIn("3D reconstruction was not calculated for this run", window.graphInfoLabel.cget("text"))
        self.assertTrue(window.graphSettingsButton.winfo_ismapped())
        window.graphSettingsButton.invoke()
        self.assertFalse(window.modernReconstructVar.get())
        self.assertFalse(window.modernUpperTailVar.get())
        window.minimumDiameterVar.set("unfinished Original edit")
        window.modernReconstructionCheck.invoke()
        self.root.update()
        self.assertTrue(window.modernUpperTailCheck.winfo_ismapped())
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertIn("upper", window._modern_feedback["reconstruction"].cget("text").lower())
        self.assertFalse(window.modernUpperTailVar.get())
        window.modernUpperTailCheck.invoke()
        window.runButton.invoke()
        finish()
        modern = window._latest_modern
        modern_record = project.analysis_runs[-1]
        window.inverseGraphButton.invoke()
        self.root.update()
        line = next(line for line in window.plotAxes.lines if line.get_label() == "PyRo binned spherical reconstruction")
        np.testing.assert_array_equal(line.get_xdata(), modern.reconstruction_result.operator.representative_diameters_mm)
        np.testing.assert_array_equal(line.get_ydata(), modern.reconstruction_result.signed_nv_per_mm3)
        self._capture_owned_window(window, "analysis-24-modern-inverse.png")
        draft = (window.minimumDiameterVar.get(), window.manualRangesVar.get(), window.modernMinDetectableVar.get(), window.modernEdgesVar.get())
        window.modeVar.set("Original FOAMS 1.0.5")
        window.modeVar.set("Modern analysis")
        self.assertEqual((window.minimumDiameterVar.get(), window.manualRangesVar.get(), window.modernMinDetectableVar.get(), window.modernEdgesVar.get()), draft)
        window.saveSetupButton.invoke()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_project(project, root / "project")
            window._on_close()
            restored = open_project(root / "project")
            for image in restored.images:
                set_analysis_included(image, False)
            window = sample_analysis.SampleAnalysisWorkspace(self.root, restored, None)
            self.assertEqual((window.minimumDiameterVar.get(), window.manualRangesVar.get(), window.modernMinDetectableVar.get(), window.modernEdgesVar.get()), draft)
            with contextlib.ExitStack() as mocks:
                for function in ("prepare_legacy_analysis", "prepare_modern_analysis", "analyze_legacy_prepared", "analyze_modern_prepared"):
                    mocks.enter_context(patch("main.gui.sample_analysis." + function, side_effect=AssertionError("graph reran science")))
                for record in (original_record, modern_record):
                    label = next(label for label, saved in window._saved_labels.items() if saved.run_id == record.run_id)
                    window.resultViewVar.set(label)
                    window.resultViewSelector.event_generate("<<ComboboxSelected>>")
                    self._wait_until(lambda: window._selected_saved_run is not None and window._selected_saved_run.run_id == record.run_id, self.root)
                    window.plotTypeVar.set(NV_PLOT)
                    window.plotTypeSelector.event_generate("<<ComboboxSelected>>")
                    self.root.update()
                    self.assertEqual(window._plotted_metadata["run_id"], record.run_id)
                    self.assertIn("Current inputs unavailable", window.resultProvenanceVar.get())
                    for extension in ("png", "svg"):
                        path = root / (record.run_id + "." + extension)
                        with patch("main.gui.sample_analysis.filedialog.asksaveasfilename", return_value=str(path)):
                            window.saveGraphButton.invoke()
                        self.assertTrue(path.is_file())
                        if extension == "svg":
                            self.assertIn(record.run_id[:12], path.read_text(encoding="utf-8"))
                        else:
                            with Image.open(path) as figure:
                                figure.load()
                                pixels = np.asarray(figure.convert("RGB"))
                                self.assertGreater(np.count_nonzero(np.any(pixels < 200, axis=2)), 100)
                        metadata = json.loads(path.with_suffix(path.suffix + ".json").read_text())
                        self.assertEqual(metadata["run_id"], record.run_id)
                        self.assertEqual(metadata["plot_type"], NV_PLOT)
                        self.assertEqual(metadata["y_scale"], "linear")
                        self.assertTrue(metadata["series"][0]["points"])
                    if record is original_record:
                        window.useRunSettingsButton.invoke()
                        self.assertEqual(window.modeVar.get(), "Original FOAMS 1.0.5")
                        self.assertEqual(window.manualRangesVar.get(), draft[1])
                        self.assertFalse(any(image.analysis_included for image in restored.images))
                window.plotTypeVar.set(NA_PLOT)
                window.plotTypeSelector.event_generate("<<ComboboxSelected>>")
                self.root.update()
                self.assertEqual(window._plotted_metadata["plot_type"], NA_PLOT)
                window.plotScaleVar.set("Linear Y")
                window._graph_option_changed("Y axis")
                self.assertEqual(window.plotAxes.get_yscale(), "linear")
                self.assertIn(sample_analysis.MODE_BINNED, window._plotted_metadata["caption"])
                with patch("main.gui.sample_analysis.filedialog.asksaveasfilename", return_value=str(root / "na.svg")):
                    window.saveGraphButton.invoke()
                self.assertIn(sample_analysis.MODE_BINNED, (root / "na.svg").read_text(encoding="utf-8"))
            window._on_close()

    def test_display_units_structured_inputs_and_density_identity(self):
        from main.core.sample_project_io import open_project, save_project
        from main.gui.analysis_inputs import MICROMETRES, inherited_unit
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        for alias in ("um", "\u00b5m", "\u03bcm"):
            for index, image in enumerate(project.images):
                set_calibration(image, 3 if index < 2 else 6, alias)
            self.assertEqual(inherited_unit(project), MICROMETRES)
        set_calibration(project.images[2], 0.006, "mm")
        self.assertEqual(inherited_unit(project), "mm")
        set_calibration(project.images[2], 6, "um")
        project.analysis_setup = {"schema": 2, "mode": "Modern analysis", "legacy": {},
                      "modern": {"bin_edges_mm": [0.01, 0.02]}}
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        self.root.update()
        self.assertEqual(window.displayUnitVar.get(), MICROMETRES)
        self.assertEqual(window.modernClassModeVar.get(), "Custom classes")
        self.assertEqual(window.classEditor.numbers[0].text.get(), "10")
        self.assertEqual(window._parse_modern_config().bin_edges_mm, (0.01, 0.02))
        window.modeVar.set("Original FOAMS 1.0.5")

        def enter(number, text):
            number.entry.focus_force()
            self.root.update()
            number.entry.delete(0, "end")
            number.entry.insert(0, text)
            number.entry.event_generate("<Return>")
            self.root.update()

        window.selectionModeVar.set("manual")
        window.originalRangeEditor.addButton.invoke()
        enter(window.originalRangeEditor.numbers[0], "10")
        enter(window.originalRangeEditor.numbers[1], "20")
        self.assertEqual(window._parse_legacy_config().manual_ranges, (("group-1", 0.01, 0.02),))
        self.assertIn("third.png", window.originalRangeEditor.groupSelectors[0].get())
        window.methodPresetSelector.set(sample_analysis.MODE_BINNED)
        window.classModeSelector.set("Custom classes")
        self.root.update()
        editor = window.classEditor
        next(child for child in editor.rows.winfo_children()[0].winfo_children() if isinstance(child, ttk.Button)).invoke()
        editor.addButton.invoke()
        enter(editor.numbers[0], "10")
        enter(editor.numbers[1], "20")
        self.assertEqual(window._parse_modern_config().bin_edges_mm, (0.01, 0.02))
        editor.addButton.invoke()
        enter(editor.numbers[-1], "40")
        enter(editor.numbers[1], "30")
        self.assertEqual(editor.numbers[2].text.get(), "30")
        self.assertEqual(window._parse_modern_config().bin_edges_mm, (0.01, 0.03, 0.04))
        enter(editor.numbers[-1], "10")
        self.assertIn("exceed", editor.message.cget("text"))
        enter(editor.numbers[-1], "nan")
        self.assertIn("finite", editor.numbers[-1].error.get())
        enter(editor.numbers[-1], "40")
        remove = next(child for child in editor.rows.winfo_children()[-1].winfo_children()
                      if isinstance(child, ttk.Button))
        remove.invoke()
        self.assertEqual(window._parse_modern_config().bin_edges_mm, (0.01, 0.03))
        enter(editor.numbers[1], "20")
        editor.addButton.invoke()
        enter(editor.numbers[-1], "200")
        enter(window._committed_fields["detection"][1], "1")
        window.modernGeometricStartVar.set("0.010000000000000002")
        window.modernGeometricCountVar.set("unfinished hidden generated input")
        for group_index, class_index in ((1, 0), (0, 1)):
            ranges = window.modernRangeEditor
            ranges.addButton.invoke()
            ranges.groupSelectors[-1].current(group_index)
            ranges.groupSelectors[-1].event_generate("<<ComboboxSelected>>")
            for selector in ranges.intervalSelectors[-2:]:
                selector.current(class_index)
                selector.event_generate("<<ComboboxSelected>>")
        config = window._parse_modern_config()
        self.assertEqual(config.nesting_segments, (("group-2", 0, 1), ("group-1", 1, 2)))
        self.assertEqual(config.bin_edges_mm, (0.01, 0.02, 0.2))
        self.assertEqual(config.min_detectable_mm, 0.001)
        window.classModeSelector.set("Generated classes")
        self.root.update()
        enter(window._committed_fields["geometric_start"][1], "10")
        enter(window._committed_fields["geometric_count"][1], "3")
        enter(window._committed_fields["geometric_step"][1], "0.1")
        generated = window._parse_modern_config()
        self.assertIsNone(generated.bin_edges_mm)
        self.assertEqual(generated.geometric_start_mm, 0.010000000000000002)
        self.assertEqual(generated.geometric_bin_count, 3)
        from main.core.distributions import geometric_diameter_bin_spec
        self.assertEqual(window._preview_edges, geometric_diameter_bin_spec(0.010000000000000002, 3, 0.1).edges_mm)
        enter(window._committed_fields["geometric_step"][1], "unfinished pending hidden edit")
        window.classModeSelector.set("Custom classes")
        self.root.update()
        window.modernGeometricStartVar.set("0.010000000000000002")
        window.modernGeometricCountVar.set("unfinished hidden generated input")
        self.assertEqual(window._parse_modern_config(), config)
        window.advancedModernButton.invoke()
        window.modernReconstructionCheck.invoke()
        window.modernUpperTailCheck.invoke()
        config = window._parse_modern_config()
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertEqual(window.statusVar.get(), "Modern run complete", window.resultsText.get("1.0", "end"))
        record = project.analysis_runs[-1]
        payload = record.payload
        identity = window._displayed_request.request_id
        signature = window._settings_signature()
        window.inverseGraphButton.invoke()
        expected = window._latest_modern.reconstruction_result
        self.assertTrue(any(value != 0 for value in expected.signed_nv_per_mm3))
        line = next(line for line in window.plotAxes.lines if line.get_label() == "PyRo binned spherical reconstruction")
        np.testing.assert_array_equal(line.get_ydata(), expected.signed_nv_per_mm3)
        np.testing.assert_allclose(line.get_xdata(), np.array(expected.operator.representative_diameters_mm) * 1000)
        with contextlib.ExitStack() as mocks:
            for function in ("prepare_legacy_analysis", "prepare_modern_analysis", "analyze_legacy_prepared", "analyze_modern_prepared"):
                mocks.enter_context(patch("main.gui.sample_analysis." + function, side_effect=AssertionError("presentation invoked science")))
            for unit in ("mm", MICROMETRES, "mm", MICROMETRES):
                window.displayUnitSelector.set(unit)
                window.displayUnitSelector.event_generate("<<ComboboxSelected>>")
                self.root.update()
                self.assertEqual(window._settings_signature(), signature)
                self.assertEqual(window._displayed_request.request_id, identity)
                self.assertEqual(record.payload, payload)
                self.assertEqual(window.modernGeometricStartVar.get(), "0.010000000000000002")
                self.assertEqual(window._committed_fields["geometric_step"][1].text.get(), "unfinished pending hidden edit")
                line = next(line for line in window.plotAxes.lines if line.get_label() == "PyRo binned spherical reconstruction")
                np.testing.assert_array_equal(line.get_ydata(), expected.signed_nv_per_mm3)
            window.plotDensityUnitsVar.set("Match display units")
            window._graph_option_changed("Density units")
            self.assertEqual(window._settings_signature(), signature)
            data = record.data()
            data["methods"][0]["native"]["reconstruction"]["signed_nv_per_mm3"] = [1e9, 2e9]
            window._render_inverse_graph(data)
            line = next(line for line in window.plotAxes.lines if line.get_label() == "PyRo binned spherical reconstruction")
            np.testing.assert_allclose(line.get_ydata(), [1, 2])
            self.assertEqual(window._plotted_metadata["display_units"]["N_V"], MICROMETRES + "^-3")
            self.assertEqual(window._plotted_metadata["series"][0]["points"][0]["signed_nv_per_mm3"], 1e9)
            self.assertEqual(window._plotted_metadata["series"][0]["displayed_points"][0]["number_density"], 1)
            window._refresh_graph()
            window.useRunSettingsButton.invoke()
            self.assertEqual(window.displayUnitVar.get(), MICROMETRES)
            self.assertEqual(window.classEditor.numbers[0].text.get(), "10")
            window.saveSetupButton.invoke()
        fonts = {name: tkfont.nametofont(name).cget("size") for name in tkfont.names()}
        try:
            for scale in (1, 2):
                for name, size in fonts.items():
                    tkfont.nametofont(name).configure(size=size * scale)
                for width, height in self._review_sizes(window):
                    self._request_geometry(window, width, height)
                    window._set_setup_visible(True)
                    self.root.update()
                    window._reveal_control(editor.numbers[0].entry, window._setup_canvas, window.setupControls)
                    self._assert_analysis_results_layout(window, width, height, scale, "24a-micrometre-inputs", focused=False)
                    window._set_setup_visible(False)
                    self.root.update()
                    self._assert_analysis_results_layout(window, width, height, scale, "24a-micrometre-3d")
        finally:
            for name, size in fonts.items():
                tkfont.nametofont(name).configure(size=size)
        with tempfile.TemporaryDirectory() as folder:
            destination = Path(folder)
            with patch("main.gui.sample_analysis.filedialog.asksaveasfilename", return_value=str(destination / "units.svg")):
                window.saveGraphButton.invoke()
            metadata = json.loads((destination / "units.svg.json").read_text(encoding="utf-8"))
            self.assertEqual(metadata["display_units"]["length"], MICROMETRES)
            self.assertEqual(metadata["run_id"], record.run_id)
            save_project(project, destination / "project")
            window._on_close()
            reopened = open_project(destination / "project")
            window = sample_analysis.SampleAnalysisWorkspace(self.root, reopened, create_analysis_snapshot(reopened))
            self.root.update()
            self.assertEqual(window.displayUnitVar.get(), MICROMETRES)
            self.assertEqual(window._parse_modern_config(), config)
            self.assertEqual(window.classEditor.numbers[0].text.get(), "10")
            self.assertEqual(reopened.analysis_runs[-1].payload, payload)
            window._on_close()

    def test_guided_stage_flow_and_requested_plot(self):
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        self.root.update()

        def idle(cycles=4):
            deadline = time.monotonic() + cycles * 0.2 + 0.1
            self._wait_until(lambda: time.monotonic() >= deadline, self.root)

        idle()
        self.assertEqual(window.stageVar.get(), "Inputs")
        self.assertEqual(window.stagePrimaryButton.cget("text"), "Continue to analysis")
        self.assertEqual(str(window.stagePrimaryButton.cget("state")), "normal")
        self.assertGreater(len(window.inputsTable.get_children()), 0)

        set_analysis_included(project.images[0], False)
        set_analysis_included(project.images[1], False)
        set_analysis_included(project.images[2], False)
        window._refresh_input_stage_table()
        window._refresh_stage_controls()
        self.assertEqual(str(window.stagePrimaryButton.cget("state")), "disabled")

        set_analysis_included(project.images[0], True)
        set_analysis_included(project.images[1], True)
        set_analysis_included(project.images[2], True)
        window._refresh_input_stage_table()
        window._refresh_stage_controls()
        self.assertEqual(str(window.stagePrimaryButton.cget("state")), "normal")

        window.stagePrimaryButton.invoke()
        idle()
        self.assertEqual(window.stageVar.get(), "Analysis")
        self.assertEqual(window.stagePrimaryButton.cget("text"), "Run analysis")

        window.modeVar.set(sample_analysis.MODE_BINNED)
        self.root.update()
        window.modernMinDetectableVar.set("0.001")
        window.modernEdgesVar.set("0.001,0.01,0.1")
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertIn("Review image ranges", window._modern_feedback["segments"].cget("text"))
        self.assertEqual(window.stageVar.get(), "Analysis")
        before = len(project.analysis_runs)
        window.modernSegmentsVar.set("group-2:0:1;group-1:1:2")
        window.outputIntentVar.set("Include 3D size distribution")
        window.modernUpperTailVar.set(True)
        self.assertTrue(window.modernReconstructVar.get())

        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertEqual(window.statusVar.get(), "Modern run complete", window.resultsText.get("1.0", "end"))
        self.assertEqual(window.stageVar.get(), "Results")
        self.assertEqual(window.plotTypeVar.get(), sample_analysis.NV_PLOT)
        self.assertEqual(window.resultsNotebook.select(), str(window._plot_frame))
        self.assertEqual(len(project.analysis_runs), before + 1)
        run_id = project.analysis_runs[-1].run_id
        reconstruction = window._latest_modern.reconstruction_result
        line = next(line for line in window.plotAxes.lines if line.get_label() == "PyRo binned spherical reconstruction")
        np.testing.assert_array_equal(line.get_ydata(), reconstruction.signed_nv_per_mm3)

        with contextlib.ExitStack() as mocks:
            for function in ("prepare_legacy_analysis", "prepare_modern_analysis", "analyze_legacy_prepared", "analyze_modern_prepared"):
                mocks.enter_context(patch("main.gui.sample_analysis." + function, side_effect=AssertionError("presentation invoked science")))
            idle()
            window.resultsNotebook.select(window.distributionTable.master)
            idle()
            self.assertEqual(window.resultsNotebook.select(), str(window.distributionTable.master))
            window.resultsNotebook.select(window._plot_frame)
            window.plotScaleVar.set("Log Y")
            window._graph_option_changed("Y axis")
            idle()
            self.assertEqual(window.stageVar.get(), "Results")
            self.assertEqual(window.resultsNotebook.select(), str(window._plot_frame))
            self.assertEqual(window.plotTypeVar.get(), sample_analysis.NV_PLOT)
            self.assertEqual(window.plotScaleVar.get(), "Log Y")
            self.assertEqual(window._plotted_metadata["run_id"], run_id)
            self.assertEqual(len(project.analysis_runs), before + 1)

        window.stageBackButton.invoke()
        self.root.update()
        self.assertEqual(window.stageVar.get(), "Analysis")
        window.outputIntentVar.set("2D measurements and size distribution")
        self.assertFalse(window.modernReconstructVar.get())
        window.runButton.invoke()
        self._wait_until(lambda: not window._busy, self.root)
        self.assertEqual(window.statusVar.get(), "Modern run complete", window.resultsText.get("1.0", "end"))
        self.assertEqual(window.stageVar.get(), "Results")
        self.assertEqual(window.plotTypeVar.get(), sample_analysis.NA_PLOT)
        self.assertEqual(len(project.analysis_runs), before + 2)
        window._on_close()

    def test_inputs_units_adjust_older_run_and_reopened_export(self):
        import csv

        from main.core.sample_project_io import open_project, save_project
        from main.gui.analysis_inputs import MICROMETRES
        from main.tests.test_sample_analysis import TestSampleAnalysisAdapters

        project, _ = TestSampleAnalysisAdapters()._snapshot_with_three_images()
        set_analysis_included(project.images[2], False)
        for image in project.images[:2]:
            set_calibration(image, 0.001, "mm")
        science = ("prepare_legacy_analysis", "prepare_modern_analysis", "analyze_legacy_prepared", "analyze_modern_prepared")

        def forbid_science(stack):
            for function in science:
                stack.enter_context(patch("main.gui.sample_analysis." + function, side_effect=AssertionError("presentation invoked science")))

        def choose_unit(window, unit):
            window.displayUnitSelector.set(unit)
            window.displayUnitSelector.event_generate("<<ComboboxSelected>>")
            self.root.update()

        def calibration_cell(window, image_id):
            row = next(row for row, owner in window._input_row_image_ids.items() if owner == image_id)
            return window.inputsTable.item(row, "values")[3]

        window = sample_analysis.SampleAnalysisWorkspace(self.root, project, create_analysis_snapshot(project))
        self.root.update()
        second = project.images[1].image_id
        row = next(row for row, owner in window._input_row_image_ids.items() if owner == second)
        window.inputsTable.selection_set(row)
        self.root.update()
        with contextlib.ExitStack() as mocks:
            forbid_science(mocks)
            self.assertEqual(calibration_cell(window, second), "0.001 mm/px")
            choose_unit(window, MICROMETRES)
            self.assertEqual(calibration_cell(window, second), f"1 {MICROMETRES}/px")
            self.assertEqual(window._input_row_image_ids[window.inputsTable.selection()[0]], second)
            choose_unit(window, "mm")
            self.assertEqual(calibration_cell(window, second), "0.001 mm/px")
            self.assertEqual(window._input_row_image_ids[window.inputsTable.selection()[0]], second)
        self.assertFalse(project.analysis_runs)

        window.stagePrimaryButton.invoke()
        window.modeVar.set(sample_analysis.MODE_BINNED)
        for detection, edges in (("0.001", "0.001,0.01,0.1"), ("0.002", "0.002,0.02,0.1")):
            window.modernMinDetectableVar.set(detection)
            window.modernEdgesVar.set(edges)
            window.stageVar.set("Analysis")
            window.stagePrimaryButton.invoke()
            self._wait_until(lambda: not window._busy, self.root)
            self.assertEqual(window.statusVar.get(), "Modern run complete", window.resultsText.get("1.0", "end"))
        older, newer = project.analysis_runs
        self.assertNotEqual(older.data()["draft_settings"]["modernEdgesVar"], newer.data()["draft_settings"]["modernEdgesVar"])
        window._on_close()

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            save_project(project, root / "project")
            restored = open_project(root / "project")
            accepted = tuple(image.accepted_snapshot.snapshot_id for image in restored.images if image.analysis_included)
            window = sample_analysis.SampleAnalysisWorkspace(self.root, restored, create_analysis_snapshot(restored))
            self.root.update()
            label_of = {saved.run_id: label for label, saved in window._saved_labels.items()}
            self.assertIn(sample_analysis.MODE_BINNED, label_of[older.run_id])

            def select(run_id, wait=True):
                window.resultViewVar.set(label_of[run_id])
                window.resultViewSelector.event_generate("<<ComboboxSelected>>")
                if wait:
                    self._wait_until(lambda: window._selected_saved_run is not None
                                     and window._selected_saved_run.run_id == run_id and not window._history_loading, self.root)

            with contextlib.ExitStack() as mocks:
                forbid_science(mocks)
                choose_unit(window, MICROMETRES)
                select(older.run_id)
                self.assertEqual(window.stageVar.get(), "Results")
                select(newer.run_id, wait=False)
                window.cancelButton.invoke()
                idle_until = time.monotonic() + 0.3
                self._wait_until(lambda: time.monotonic() >= idle_until, self.root)
                self.assertEqual(window._selected_saved_run.run_id, older.run_id)
                self.assertEqual(window.resultViewVar.get(), label_of[older.run_id])
                with patch("main.gui.sample_analysis.run_tables", side_effect=RuntimeError("injected history failure")):
                    select(newer.run_id, wait=False)
                    self._wait_until(lambda: not window._history_loading, self.root)
                self.assertIn("History load failed", window.statusVar.get())
                self.assertEqual(window._selected_saved_run.run_id, older.run_id)
                self.assertEqual(window.resultViewVar.get(), label_of[older.run_id])

                window.resultsNotebook.select(window._plot_frame)
                window.plotTypeVar.set(sample_analysis.NA_PLOT)
                window.plotTypeSelector.event_generate("<<ComboboxSelected>>")
                self.root.update()
                self.assertEqual(window._plotted_metadata["run_id"], older.run_id)
                self.assertEqual(window._plotted_metadata["display_units"]["length"], MICROMETRES)
                self.assertIn(f"({MICROMETRES})", window.plotAxes.get_xlabel())
                with patch("main.gui.sample_analysis.filedialog.askdirectory", return_value=str(root)):
                    window.stagePrimaryButton.invoke()
                    self._wait_until(lambda: not window._exporting, self.root)
                self.assertIn("Export complete", window.statusVar.get())
                with (root / ("run-" + older.run_id) / "distributions.csv").open(encoding="utf-8", newline="") as handle:
                    exported = list(csv.DictReader(handle))
                saved = {(row["run_id"], row["method_id"], row["row_ordinal"]): row for row in older.data()["tables"]["distributions"]}
                csv_row = next(row for row in exported if row["method_id"] == "modern" and row["stage"] == "selected"
                               and row["na_per_mm2"] and float(row["na_per_mm2"]) > 0)
                self.assertEqual(csv_row["run_id"], older.run_id)
                native = saved[(older.run_id, "modern", int(csv_row["row_ordinal"]))]
                self.assertEqual(float(csv_row["na_per_mm2"]), native["na_per_mm2"])
                self.assertEqual(float(csv_row["plot_diameter_mm"]), native["plot_diameter_mm"])
                line = next(line for line in window.plotAxes.lines
                            if line.get_label() == f"{sample_analysis.MODE_BINNED} {native['group_id']} selected")
                index = next(i for i, x in enumerate(line.get_xdata()) if math.isclose(x, native["plot_diameter_mm"] * 1000))
                self.assertEqual(line.get_ydata()[index], native["na_per_mm2"])
                window.plotDensityUnitsVar.set("Match display units")
                window._graph_option_changed("Density units")
                line = next(line for line in window.plotAxes.lines
                            if line.get_label() == f"{sample_analysis.MODE_BINNED} {native['group_id']} selected")
                self.assertAlmostEqual(line.get_ydata()[index], native["na_per_mm2"] * 1e-6)
                self.assertEqual(window._plotted_metadata["run_id"], older.run_id)
                print("GRAPH_CSV_EXAMPLE: " + json.dumps({"run_id": older.run_id, "method_id": "modern",
                    "row_ordinal": native["row_ordinal"], "csv_na_per_mm2": csv_row["na_per_mm2"],
                    "csv_plot_diameter_mm": csv_row["plot_diameter_mm"], "displayed_diameter": line.get_xdata()[index],
                    "displayed_diameter_unit": MICROMETRES, "displayed_na": line.get_ydata()[index],
                    "displayed_na_unit": window._display_units()["N_A"]}), flush=True)
                self.assertEqual(len(restored.analysis_runs), 2)

                set_calibration(restored.images[0], 0.0011, "mm")
                window.modernMinDetectableVar.set("0.005")
                window.stageBackButton.invoke()
                self.root.update()
            self.assertEqual(window.stageVar.get(), "Analysis")
            self.assertEqual(window.modeVar.get(), sample_analysis.MODE_BINNED)
            self.assertEqual(window.modernMinDetectableVar.get(), "0.001")
            self.assertEqual(window.modernEdgesVar.get(), "0.001,0.01,0.1")
            self.assertEqual(window.displayUnitVar.get(), MICROMETRES)
            self.assertIn("Current inputs differ", window.statusVar.get())
            self.assertEqual(tuple(image.accepted_snapshot.snapshot_id for image in restored.images if image.analysis_included), accepted)
            self.assertEqual(len(restored.analysis_runs), 2)
            window._on_close()

    def _assert_workspace_controls_fit(self, width, height, artifact_dir, font_scale):
        self._request_geometry(self.root, width, height)
        self._record_geometry(self.root, "preparation-layout", requested_size=[width, height], font_scale=font_scale)
        self.root.deiconify()
        self.root.lift()
        self.root.update_idletasks()
        self.app._reflowPreparationToolbar()
        self.root.update()
        left = self.root.winfo_rootx()
        top = self.root.winfo_rooty()
        right = left + self.root.winfo_width()
        bottom = top + self.root.winfo_height()
        controls = (
            self.app.newProjectButton,
            self.app.openProjectButton,
            self.app.saveProjectButton,
            self.app.addImagesButton,
            self.app.renameImageButton,
            self.app.setCalibrationButton,
            self.app.cropButton,
            self.app.processButton,
            self.app.editMasksButton,
            self.app.importMaskButton,
            self.app.acceptDraftButton,
            self.app.includeButton,
            self.app.analyzeIncludedButton,
        )
        preparation_controls = {
            self.app.addImagesButton,
            self.app.renameImageButton,
            self.app.setCalibrationButton,
            self.app.cropButton,
            self.app.cropMarginsCheckbutton,
            self.app.processButton,
            self.app.editMasksButton,
            self.app.importMaskButton,
        }
        for control in controls:
            self.assertTrue(control.winfo_ismapped(), control.cget("text"))
            self.assertGreater(control.winfo_width(), 1, control.cget("text"))
            if control in preparation_controls:
                group = control.master
                canvas = self.app.imagesCanvas
                bounds = canvas.bbox("all") or (0, 0, canvas.winfo_width(), canvas.winfo_height())
                canvas.xview_moveto(min(1.0, group.winfo_x() / max(1, bounds[2])))
                canvas.yview_moveto(min(1.0, group.winfo_y() / max(1, bounds[3])))
                self.root.update_idletasks()
                self.root.update()
                canvas_left = canvas.winfo_rootx()
                canvas_top = canvas.winfo_rooty()
                canvas_right = canvas_left + canvas.winfo_width()
                canvas_bottom = canvas_top + canvas.winfo_height()
                self.assertGreaterEqual(control.winfo_rootx(), canvas_left, control.cget("text"))
                self.assertLessEqual(control.winfo_rootx() + control.winfo_width(), canvas_right, control.cget("text"))
                self.assertGreaterEqual(control.winfo_rooty(), canvas_top, control.cget("text"))
                self.assertLessEqual(control.winfo_rooty() + control.winfo_height(), canvas_bottom, control.cget("text"))
            else:
                self.assertGreaterEqual(control.winfo_rootx(), left, control.cget("text"))
                self.assertLessEqual(control.winfo_rootx() + control.winfo_width(), right, control.cget("text"))
                self.assertGreaterEqual(control.winfo_rooty(), top, control.cget("text"))
                self.assertLessEqual(control.winfo_rooty() + control.winfo_height(), bottom, control.cget("text"))
            if str(control.cget("state")) != "disabled":
                control.focus_set()
                self.root.update()
                self.assertIs(self.root.focus_get(), control, f"{control.cget('text')} must be keyboard focusable")

        self.app.imagesCanvas.xview_moveto(0)
        self.app.imagesCanvas.yview_moveto(0)
        self._capture_workspace(
            artifact_dir,
            f"workspace_{width}x{height}_font{font_scale}x.png",
        )

    def _run_batch(self, window, root, target_indices, delayed=False):
        window.targetIndices = list(target_indices)
        started = threading.Event()
        release = threading.Event()
        timer_fired = threading.Event()
        real_process = batch_controller.process_batch_parallel

        def process(images, **kwargs):
            if delayed:
                started.set()
                release.wait(5.0)
            return real_process(images, **kwargs)

        messagebox_patch = patch("main.gui.processing.messagebox.showinfo")
        messagebox_patch.start()
        try:
            if delayed:
                with patch("main.gui.batch_controller.process_batch_parallel", side_effect=process):
                    root.after(20, timer_fired.set)
                    window.applySelectedButton.invoke()
                    self.assertTrue(started.wait(2.0))
                    self._wait_until(timer_fired.is_set, root)
                    self.assertTrue(timer_fired.is_set(), "Tk timer must fire while batch work is blocked")
                    release.set()
                    try:
                        self._wait_until(lambda: window._batchJobId is None, root)
                    except AssertionError as exc:
                        self.fail(
                            f"batch stalled: status={window.batchStatusVar.get()!r}, "
                            f"queue={window._batchCoordinator.events.qsize()}, "
                            f"workers={tuple(window._batchCoordinator._threads)}, "
                            f"Tk errors={self.callback_errors!r}; {exc}"
                        )
            else:
                with patch("main.gui.batch_controller.process_batch_parallel", side_effect=process):
                    window.applySelectedButton.invoke()
                    self._wait_until(lambda: window._batchJobId is None, root)
        finally:
            release.set()
            messagebox_patch.stop()
        self.assertEqual(window._batchSuccessCount, len(target_indices))
        self.assertEqual(window._batchFailureCount, 0)

    def _edit_active_draft(self, index):
        self.app._onThumbClick(index)
        accepted_snapshot = self.app.project.images[index].accepted_snapshot
        accepted_mask = (
            self.app.project.images[index].accepted_mask.copy()
            if self.app.project.images[index].accepted_mask is not None
            else None
        )
        self.app.editMasksButton.invoke()
        self.root.update()
        editor = next(window for window in self._top_levels(self.root) if isinstance(window, postprocessing.PostprocessWindow))
        before = editor.masks[index].copy()
        background = np.argwhere(~before)
        if background.size:
            y, x = (int(value) for value in background[0])
            paint = True
        else:
            foreground = np.argwhere(before)
            self.assertGreater(foreground.size, 0)
            y, x = (int(value) for value in foreground[0])
            paint = False
        editor.radiusVar.set(1)
        editor._stamp((x, y), paint)
        self.assertFalse(np.array_equal(before, editor.masks[index]))
        editor._notify_parent()
        self.assertIs(self.app.project.images[index].accepted_snapshot, accepted_snapshot)
        if accepted_mask is not None:
            np.testing.assert_array_equal(self.app.project.images[index].accepted_mask, accepted_mask)
        editor._on_close()
        self.root.update()

    def _set_active_calibration(self, index, value, unit):
        self.app._onThumbClick(index)
        self.app.setCalibrationButton.invoke()
        self.root.update()
        dialog = next(window for window in self._top_levels(self.root) if window.title() == "Set Calibration")
        entries = [widget for widget in self._walk(dialog) if isinstance(widget, ttk.Entry)]
        combos = [widget for widget in self._walk(dialog) if isinstance(widget, ttk.Combobox)]
        apply_button = next(
            widget for widget in self._walk(dialog)
            if isinstance(widget, ttk.Button) and widget.cget("text") == "Apply"
        )
        entries[0].delete(0, "end")
        entries[0].insert(0, str(value))
        combos[0].set(unit)
        apply_button.invoke()
        self.root.update()

    def test_project_workflow_export_responsive_batch_layout_and_round_trip(self):
        artifact_dir = Path(os.environ.get("PYRO_FOAMS_GUI_ARTIFACTS", tempfile.gettempdir()))
        with patch("main.gui.processing.runSeparationPipeline") as pipeline, patch(
            "main.core.stereology.measure_dataset"
        ) as measure_dataset:
            for width, height in self._review_sizes(self.root):
                self._assert_workspace_controls_fit(width, height, artifact_dir, 1)
            self._assert_keyboard_traversal_reaches_primary_controls()
            fonts = []
            for font_name in tkfont.names(self.root):
                font = tkfont.nametofont(font_name, root=self.root)
                original_size = int(font.cget("size"))
                if original_size != 0:
                    fonts.append((font, original_size))
                    font.configure(size=original_size * 2)
                    self.assertEqual(int(font.cget("size")), original_size * 2)
            try:
                self.app._reflowPreparationToolbar()
                for width, height in self._review_sizes(self.root):
                    self._assert_workspace_controls_fit(width, height, artifact_dir, 2)
                self._assert_keyboard_traversal_reaches_primary_controls()
            finally:
                for font, original_size in fonts:
                    font.configure(size=original_size)
                    self.assertEqual(int(font.cget("size")), original_size)
                self.app._reflowPreparationToolbar()
                self.root.update()
            pipeline.assert_not_called()
            measure_dataset.assert_not_called()
        self._checkpoint("layout-and-screenshots")

        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source_paths = []
            for index, name in enumerate(("same.tif", "same.tif", "excluded.png")):
                folder = root / str(index)
                folder.mkdir()
                image = np.zeros((72, 72), dtype=np.uint8)
                cv2.circle(image, (22 + index * 10, 36), 13, 210, -1)
                if index == 0:
                    source_image = image.astype(np.uint16) * 257
                    source_image[0, 0] = 10
                    source_image[0, 1] = 11
                    image = source_image
                path = folder / name
                self.assertTrue(cv2.imwrite(str(path), image))
                source_paths.append(str(path))

            project_path = root / "saved-project"
            csv_path = root / "accepted.csv"
            preview_path = root / "accepted-previews"
            preview_path.mkdir()
            with patch.object(preprocessing.filedialog, "askopenfilenames", return_value=tuple(source_paths)):
                self.app.addImagesButton.invoke()
            self.root.update()
            self._capture_workspace(artifact_dir, "workspace_populated_1280x800_font1x.png")
            self.assertEqual(len(self.app.project.images), 3)
            ids = [image.image_id for image in self.app.project.images]
            self.assertEqual(len(set(ids)), 3)
            self.assertEqual(self.app.project.images[0].display_name, self.app.project.images[1].display_name)
            self.assertEqual(self.app.project.images[0].source_image.dtype, np.uint16)
            self.assertEqual(self.app.project.images[0].source_image[0, 0], 10)
            self.assertEqual(self.app.project.images[0].source_image[0, 1], 11)
            self.assertEqual(self.app.project.images[0].working_image[0, 0], 0)
            self.assertEqual(self.app.project.images[0].working_image[0, 1], 0)
            self._checkpoint("import-duplicate-basenames")

            with patch("main.gui.preprocessing.messagebox.showwarning") as warning, patch.object(
                preprocessing.filedialog, "asksaveasfilename"
            ) as save_dialog:
                self.app.onExportAcceptedMeasurements()
                warning.assert_called_once()
                save_dialog.assert_not_called()

            self.app.batchSelection = {0, 1}
            self.app.processButton.invoke()
            self.root.update()
            processing_window = next(
                window for window in self._top_levels(self.root)
                if isinstance(window, processing.ProcessingWindow)
            )
            self._run_batch(processing_window, self.root, {0, 1}, delayed=True)
            self.assertIsNotNone(self.app.project.images[0].draft_mask)
            self.assertIsNotNone(self.app.project.images[1].draft_mask)
            self.assertIsNone(self.app.project.images[2].draft_mask)
            self.assertFalse(self.app.project.images[0].analysis_included)
            self._checkpoint("selected-responsive-batch")
            processing_window._onClose()
            self.root.update()

            self._edit_active_draft(0)
            self.app.acceptDraftButton.invoke()
            accepted_a = self.app.project.images[0].accepted_mask.copy()
            self.app.includeButton.invoke()
            self.assertEqual(self.app.includeButton.cget("text"), "Exclude")
            self.app.includeButton.focus_set()
            self.root.update()
            self.assertIs(self.root.focus_get(), self.app.includeButton)
            self._checkpoint("manual-edit-accept-include-first")

            self.app._onThumbClick(2)
            self.app.batchSelection = {2}
            self.app.processButton.invoke()
            self.root.update()
            processing_window = next(
                window for window in self._top_levels(self.root)
                if isinstance(window, processing.ProcessingWindow)
            )
            self._run_batch(processing_window, self.root, {2})
            self.assertIsNotNone(self.app.project.images[2].draft_mask)
            self.assertIsNone(self.app.project.images[2].accepted_snapshot)
            self.app._onThumbClick(2)
            self.app.acceptDraftButton.invoke()
            self.assertFalse(self.app.project.images[2].analysis_included)
            self.assertEqual(self.app.includeButton.cget("text"), "Include")
            processing_window._onClose()
            self.root.update()
            self._checkpoint("accept-excluded-third")

            self.app._onThumbClick(1)
            self.app.acceptDraftButton.invoke()
            self.app.includeButton.invoke()
            self._set_active_calibration(0, 2.0, "um")
            self._set_active_calibration(1, 0.003, "mm")
            self._set_active_calibration(2, 0.01, "cm")
            self._edit_active_draft(0)
            self._checkpoint("calibration-and-new-draft")
            self.assertFalse(np.array_equal(self.app.project.images[0].draft_mask, accepted_a))
            self.assertTrue(np.array_equal(self.app.project.images[0].accepted_mask, accepted_a))

            self.app.analyzeIncludedButton.invoke()
            self.root.update()
            analysis_window = next(
                window for window in self._top_levels(self.root)
                if isinstance(window, sample_analysis.SampleAnalysisWorkspace)
            )
            self.assertEqual(len(analysis_window.snapshot.images), 2)
            np.testing.assert_array_equal(
                analysis_window.snapshot.images[0].accepted_labels,
                self.app.project.images[0].accepted_labels,
            )
            with patch("tkinter.messagebox.showerror") as analysis_error:
                analysis_window.runButton.invoke()
                self._wait_until(lambda: str(analysis_window.runButton.cget("state")) == "normal", self.root)
                analysis_error.assert_not_called()
            original_text = analysis_window.resultsText.get("1.0", "end")
            self.assertIsNone(analysis_window._latest_legacy)
            self.assertIn("cannot analyze a group without positive phase-corrected area1 normalization", original_text)
            self.assertIn("stage=binned_selection", original_text)

            analysis_window.modeVar.set("Compare methods")
            analysis_window.modernMinDetectableVar.set("0.001")
            analysis_window.modernSegmentsVar.set("group-2:0:4;group-1:4:8")
            with patch("tkinter.messagebox.showerror") as compare_error:
                analysis_window.runButton.invoke()
                self._wait_until(lambda: str(analysis_window.runButton.cget("state")) == "normal", self.root)
                compare_error.assert_not_called()
            compare_text = analysis_window.resultsText.get("1.0", "end")
            self.assertIn("Compare methods", compare_text)
            self.assertIn(sample_analysis.MODE_ORIGINAL + " path:", compare_text)
            self.assertIn(sample_analysis.MODE_BINNED + " path:", compare_text)
            self._checkpoint("analyze-included")

            with patch.object(preprocessing.filedialog, "askdirectory", return_value=str(project_path)):
                self.app.saveProjectButton.invoke()
            self.assertTrue((project_path / "manifest.json").is_file())
            self._checkpoint("save-project")

            processing_window = None
            self.app._onThumbClick(0)
            self._checkpoint("before-export-processing-window")
            self.app.processButton.invoke()
            self._checkpoint("process-button-invoked-for-export")
            self.root.update()
            self._checkpoint("root-updated-for-export")
            processing_window = next(
                window for window in self._top_levels(self.root)
                if isinstance(window, processing.ProcessingWindow)
            )
            self._checkpoint("found-export-processing-window")
            self.assertIn("2", processing_window.exportMeasurementsButton.cget("text"))
            project_export_callback = processing_window.projectMeasurementExportCallback
            processing_window.projectMeasurementExportCallback = None
            with patch.object(processing.messagebox, "showerror") as export_error, patch.object(
                processing.filedialog, "asksaveasfilename"
            ) as save_dialog:
                processing_window.exportMeasurementsButton.invoke()
                export_error.assert_called_once()
                save_dialog.assert_not_called()
            processing_window.projectMeasurementExportCallback = project_export_callback

            def failing_project_export():
                raise RuntimeError("synthetic project export failure")

            processing_window.projectMeasurementExportCallback = failing_project_export
            with patch.object(processing.messagebox, "showerror") as export_error, patch.object(
                processing.filedialog, "asksaveasfilename"
            ) as save_dialog:
                processing_window.exportMeasurementsButton.invoke()
                export_error.assert_called_once()
                save_dialog.assert_not_called()
            processing_window.projectMeasurementExportCallback = project_export_callback
            captured = {}
            real_measure_dataset = __import__("main.core.stereology", fromlist=["measure_dataset"]).measure_dataset

            def capture_measurement_inputs(labels, scales):
                captured["labels"] = [label.copy() for label in labels]
                captured["scales"] = [dict(scale) for scale in scales]
                return real_measure_dataset(labels, scales)

            with patch("main.core.stereology.measure_dataset", side_effect=capture_measurement_inputs), patch.object(
                processing.filedialog, "asksaveasfilename", return_value=str(csv_path)
            ), patch.object(processing.messagebox, "askyesno", return_value=True), patch.object(
                processing.filedialog, "askdirectory", return_value=str(preview_path)
            ), patch.object(processing.messagebox, "showinfo"), patch(
                "main.core.stereology.colorize_labels", wraps=real_colorize_labels
            ) as colorize:
                self._checkpoint("before-real-export-invoke")
                processing_window.exportMeasurementsButton.invoke()
                self._checkpoint("after-real-export-invoke")
            self.assertTrue(csv_path.is_file())
            self.assertEqual(len(captured["labels"]), 2)
            np.testing.assert_array_equal(captured["labels"][0], accepted_a.astype(np.int32) // 255)
            self.assertAlmostEqual(captured["scales"][0]["unitsPerPx"], 0.002)
            self.assertEqual({scale["unitName"] for scale in captured["scales"]}, {"mm"})
            self.assertEqual(set(self.app.lastMeasurementExportImageIds), {ids[0], ids[1]})
            self.assertTrue((preview_path / f"{ids[0]}_accepted_labels.png").is_file())
            self.assertTrue((preview_path / f"{ids[1]}_accepted_labels.png").is_file())
            self.assertEqual(colorize.call_count, 2)
            np.testing.assert_array_equal(
                colorize.call_args_list[0].args[0],
                self.app.project.images[0].accepted_labels,
            )
            np.testing.assert_array_equal(
                colorize.call_args_list[1].args[0],
                self.app.project.images[1].accepted_labels,
            )
            self._checkpoint("accepted-measurement-export")

            with patch("main.gui.preprocessing.messagebox.showwarning") as warning, patch.object(
                preprocessing.filedialog, "asksaveasfilename"
            ) as save_dialog:
                set_calibration(self.app.project.images[0], None, None)
                processing_window.exportMeasurementsButton.invoke()
                warning.assert_called_once()
                self.assertIn("same.tif", warning.call_args.args[1])
                save_dialog.assert_not_called()
                set_calibration(self.app.project.images[0], 2.0, "um")
            self._checkpoint("calibration-blocked-export")

            processing_window._onClose()
            analysis_window._on_close()
            self.root.update()
            ids_before = [image.image_id for image in self.app.project.images]
            source_before = [image.source_image.copy() for image in self.app.project.images]
            accepted_before = [image.accepted_mask.copy() for image in self.app.project.images]
            with patch.object(preprocessing.messagebox, "askyesnocancel", return_value=False):
                self.app._onCloseRequested()

            reopened_root = tk.Tk()
            reopened_root.report_callback_exception = self._report_callback_exception
            reopened_root.geometry("1280x800+0+0")
            reopened_app = preprocessing.PreprocessApp(reopened_root)
            reopened_root.update()
            width, height = self._review_sizes(reopened_root)[0]
            self._request_geometry(reopened_root, width, height)
            with patch.object(preprocessing.filedialog, "askdirectory", return_value=str(project_path)):
                reopened_app.openProjectButton.invoke()
            reopened_root.update()
            self._checkpoint("reopen-project")
            self.assertEqual([image.image_id for image in reopened_app.project.images], ids_before)
            self.assertEqual(reopened_app.project.images[0].source_fidelity, "preserved")
            self.assertTrue(reopened_app.project.images[0].analysis_included)
            self.assertTrue(reopened_app.project.images[1].analysis_included)
            self.assertFalse(reopened_app.project.images[2].analysis_included)
            self.assertAlmostEqual(preprocessing.calibration_mm_per_px(reopened_app.project.images[0]), 0.002)
            self.assertAlmostEqual(preprocessing.calibration_mm_per_px(reopened_app.project.images[1]), 0.003)
            for index, image in enumerate(reopened_app.project.images):
                np.testing.assert_array_equal(image.source_image, source_before[index])
                if accepted_before[index] is not None:
                    np.testing.assert_array_equal(image.accepted_mask, accepted_before[index])
            reopened_app._onCloseRequested()

        self.assertEqual(self.callback_errors, [])

    def test_close_cancels_delayed_batch_without_late_project_write(self):
        with tempfile.TemporaryDirectory() as temporary:
            image_path = Path(temporary) / "delayed.png"
            image = np.zeros((48, 48), dtype=np.uint8)
            cv2.circle(image, (24, 24), 10, 200, -1)
            self.assertTrue(cv2.imwrite(str(image_path), image))
            with patch.object(preprocessing.filedialog, "askopenfilenames", return_value=(str(image_path),)):
                self.app.addImagesButton.invoke()
            self.root.update()

            callback_calls = []
            self.app._acceptBatchDraftResult = lambda result: callback_calls.append(result) or True
            self.app.batchSelection = {0}
            self.app.processButton.invoke()
            self.root.update()
            window = next(
                item for item in self._top_levels(self.root)
                if isinstance(item, processing.ProcessingWindow)
            )
            started = threading.Event()
            release = threading.Event()
            real_process = batch_controller.process_batch_parallel

            def delayed(images, **kwargs):
                started.set()
                release.wait(5.0)
                return real_process(images, **kwargs)

            try:
                with patch("main.gui.batch_controller.process_batch_parallel", side_effect=delayed):
                    window.applySelectedButton.invoke()
                    self.assertTrue(started.wait(2.0))
                    window._onClose()
                    release.set()
                    deadline = time.monotonic() + 5.0
                    while window._batchCoordinator._threads and time.monotonic() < deadline:
                        self.root.update()
                        threading.Event().wait(0.005)
                    self.assertFalse(window._batchCoordinator._threads)
            finally:
                release.set()

            self.assertIsNone(self.app.project.images[0].draft_mask)
            self.assertEqual(callback_calls, [])
            self.root.update()
            self.assertEqual(self.callback_errors, [])
            with patch.object(preprocessing.messagebox, "askyesnocancel", return_value=False):
                self.app._onCloseRequested()

    def test_standalone_processing_export_is_explicitly_labeled_draft(self):
        with tempfile.TemporaryDirectory() as temporary:
            image = np.zeros((16, 16), dtype=np.uint8)
            labels = np.zeros((16, 16), dtype=np.int32)
            labels[4:12, 4:12] = 1
            window = processing.ProcessingWindow(
                parent=self.root,
                images=[image],
                paths=["standalone.png"],
                labels=[labels],
                binaries=[(labels > 0).astype(np.uint8) * 255],
            )
            self.root.update()
            self.assertIn("draft", window.exportMeasurementsButton.cget("text").lower())
            output = Path(temporary) / "draft.csv"
            with patch.object(processing.filedialog, "asksaveasfilename", return_value=str(output)), patch.object(
                processing.messagebox, "askyesno", return_value=False
            ), patch.object(processing.messagebox, "showinfo"):
                window.exportMeasurementsButton.invoke()
            self.assertTrue(output.is_file())
            window._onClose()

    def test_draft_save_buttons_round_trip_and_report_failures(self):
        project = create_project("Draft Save")
        source = np.zeros((12, 12), dtype=np.uint8)
        records = [
            add_image(project, source, f"source-{index}.png", "duplicate.png")
            for index in range(3)
        ]
        accepted = np.zeros((12, 12), dtype=np.uint8)
        accepted[2:7, 2:7] = 255
        for record in records[:2]:
            update_draft(record, mask=accepted, labels=None, settings={})
            accept_draft(record)
            set_calibration(record, 0.01, "mm")
            set_analysis_included(record, True)
        project_snapshot = create_analysis_snapshot(project)
        accepted_before = [record.accepted_mask.copy() if record.accepted_mask is not None else None for record in records]
        inclusion_before = [record.analysis_included for record in records]
        analysis_revision_before = project.analysis_revision

        draft_masks = [np.zeros((12, 12), np.uint8), accepted.copy(), None]
        draft_labels = [np.zeros((12, 12), np.int32), np.where(accepted > 0, 7, 0).astype(np.int32), None]
        window = processing.ProcessingWindow(
            parent=self.root,
            images=[source.copy() for _ in records],
            paths=[record.display_name for record in records],
            binaries=draft_masks,
            labels=draft_labels,
            imageIds=[record.image_id for record in records],
        )
        self.root.update()

        with tempfile.TemporaryDirectory() as temporary:
            output_dir = Path(temporary)
            with patch.object(processing.filedialog, "askdirectory", return_value=str(output_dir)), patch.object(
                processing.messagebox, "showinfo"
            ) as show_info, patch.object(processing.messagebox, "showwarning") as show_warning:
                window.saveDraftMasksButton.invoke()
                show_info.assert_called_once()
                show_warning.assert_not_called()
            mask_paths = [output_dir / f"{records[index].image_id}_draft_mask.png" for index in (0, 1)]
            self.assertTrue(all(path.is_file() for path in mask_paths))
            for index, path in enumerate(mask_paths):
                saved_mask = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
                np.testing.assert_array_equal(saved_mask, draft_masks[index])
            self.assertFalse((output_dir / f"{records[2].image_id}_draft_mask.png").exists())

            with patch.object(processing.filedialog, "askdirectory", return_value=str(output_dir)), patch.object(
                processing.messagebox, "showinfo"
            ) as show_info, patch.object(processing.messagebox, "showwarning") as show_warning:
                window.saveDraftLabelsButton.invoke()
                show_info.assert_called_once()
                show_warning.assert_not_called()
            for index in (0, 1):
                raw_path = output_dir / f"{records[index].image_id}_draft_labels.npy"
                preview_path = output_dir / f"{records[index].image_id}_draft_labels_color.png"
                self.assertTrue(raw_path.is_file())
                self.assertTrue(preview_path.is_file())
                np.testing.assert_array_equal(np.load(raw_path, allow_pickle=False), draft_labels[index])
            self.assertEqual(len(list(output_dir.glob("*_draft_mask.png"))), 2)

            contents_before_cancel = set(output_dir.iterdir())
            with patch.object(processing.filedialog, "askdirectory", return_value="") as picker:
                window.saveDraftMasksButton.invoke()
                picker.assert_called_once()
            self.assertEqual(set(output_dir.iterdir()), contents_before_cancel)

            window.binaries = [None, None, None]
            with patch.object(processing.filedialog, "askdirectory") as picker, patch.object(
                processing.messagebox, "showwarning"
            ) as warning:
                window.saveDraftMasksButton.invoke()
                warning.assert_called_once()
                picker.assert_not_called()
            window.binaries = [draft_masks[0], None, None]

            window.labels = [None, None, None]
            with patch.object(processing.filedialog, "askdirectory") as picker, patch.object(
                processing.messagebox, "showwarning"
            ) as warning:
                window.saveDraftLabelsButton.invoke()
                warning.assert_called_once()
                picker.assert_not_called()
            window.labels = [draft_labels[0], None, None]
            contents_before_label_cancel = set(output_dir.iterdir())
            with patch.object(processing.filedialog, "askdirectory", return_value="") as picker:
                window.saveDraftLabelsButton.invoke()
                picker.assert_called_once()
            self.assertEqual(set(output_dir.iterdir()), contents_before_label_cancel)

            with patch.object(processing.filedialog, "askdirectory", return_value=str(output_dir)), patch.object(
                processing.cv2, "imwrite", return_value=False
            ), patch.object(processing.messagebox, "showwarning") as warning:
                window.saveDraftMasksButton.invoke()
                warning.assert_called_once()
                self.assertIn("Saved 0 of 1", warning.call_args.args[1])

            partial_dir = output_dir / "partial"
            partial_dir.mkdir()
            with patch.object(processing.filedialog, "askdirectory", return_value=str(partial_dir)), patch.object(
                processing.np, "save", side_effect=OSError("synthetic disk failure")
            ), patch.object(processing.messagebox, "showwarning") as warning:
                window.saveDraftLabelsButton.invoke()
                warning.assert_called_once()
                self.assertIn("Partial pairs: 1", warning.call_args.args[1])
                self.assertIn("raw label map failed", warning.call_args.args[1])
            self.assertTrue((partial_dir / f"{records[0].image_id}_draft_labels_color.png").is_file())
            self.assertFalse((partial_dir / f"{records[0].image_id}_draft_labels.npy").exists())

        self.assertEqual([record.analysis_included for record in records], inclusion_before)
        self.assertEqual(project.analysis_revision, analysis_revision_before)
        for record, prior in zip(records, accepted_before):
            if prior is not None:
                np.testing.assert_array_equal(record.accepted_mask, prior)
            else:
                self.assertIsNone(record.accepted_mask)
        after = create_analysis_snapshot(project)
        self.assertEqual(
            [image.accepted_checksum_sha256 for image in after.images],
            [image.accepted_checksum_sha256 for image in project_snapshot.images],
        )
        window._onClose()


if __name__ == "__main__":
    unittest.main()
