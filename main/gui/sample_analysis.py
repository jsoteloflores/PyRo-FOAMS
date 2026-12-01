from __future__ import annotations

import json
import math
import queue
import threading
import tkinter as tk
import tkinter.font as tkfont
import uuid
from dataclasses import asdict, replace
from pathlib import Path
from tkinter import filedialog, ttk
from typing import Callable, Optional

from matplotlib.backend_bases import NavigationToolbar2
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
from matplotlib.figure import Figure
from matplotlib.ticker import LogLocator, NullLocator

from ..core.analysis_plots import NA_PLOT, NV_PLOT, reconstruction_series, visible_points
from ..core.analysis_runs import append_run, create_run_projection, error_diagnostic, json_bytes
from ..core.distributions import geometric_diameter_bin_spec
from ..core.legacy_cutoffs import Foams105CutoffGroupInput, suggest_foams105_cutoffs
from ..core.legacy_perimeter import (
    FOAMS105_PERIMETER_PROFILE_CURRENT,
    FOAMS105_PERIMETER_PROFILE_OLD,
)
from ..core.reconstruction import UPPER_TAIL_ASSUMPTION
from ..core.run_exports import TABLE_PROJECTION_SCHEMA_VERSION, export_selected_run, run_tables
from ..core.sample_analysis import (
    CapturedAnalysisRequest,
    CompareRunResult,
    InverseRadiusConfig,
    LegacyPreparedContext,
    LegacyRunConfig,
    MethodResultEnvelope,
    ModernPreparedResult,
    ModernRunConfig,
    SampleAnalysisError,
    analyze_inverse_radius,
    analyze_legacy_prepared,
    analyze_modern_prepared,
    build_legacy_group_inputs,
    normalize_analysis_setup,
    prepare_legacy_analysis,
    prepare_modern_analysis,
    validate_analysis_setup,
)
from ..core.sample_project import (
    ProjectAnalysisSnapshot,
    SampleProject,
    calibration_mm_per_px,
    create_analysis_snapshot,
)
from .analysis_inputs import (
    LENGTH_UNITS,
    CommittedNumber,
    GroupRangeEditor,
    IntervalEditor,
    inherited_unit,
    normalized_unit,
    unit_scale,
)

_PERIMETER_LABEL_TO_ID = {
    "R2025b": FOAMS105_PERIMETER_PROFILE_CURRENT,
    "PerimeterOld": FOAMS105_PERIMETER_PROFILE_OLD,
}
_PERIMETER_ID_TO_LABEL = {
    FOAMS105_PERIMETER_PROFILE_CURRENT: "MATLAB Perimeter \u2014 verified against R2025b",
    FOAMS105_PERIMETER_PROFILE_OLD: "MATLAB PerimeterOld \u2014 verified against R2025b",
}
_PERIMETER_LABEL_TO_ID.update({label: profile for profile, label in _PERIMETER_ID_TO_LABEL.items()})

MODE_ORIGINAL = "Original FOAMS 1.0.5"
MODE_BINNED = "PyRo binned spherical analysis"
MODE_COMPARE = "Compare methods"
MODE_INVERSE_RADIUS = "Inverse Saltykov (Jeppsson et al.)"
MODE_LEGACY_BINNED = "Modern analysis"
RADIUS_3D_PLOT = "Inferred 3D pore sizes"
RADIUS_2D_PLOT = "Measured 2D pore sizes"
RADIUS_FIT_PLOT = "Check fit to 2D measurements"

_MODE_ALIASES = {
    MODE_ORIGINAL: MODE_ORIGINAL,
    MODE_BINNED: MODE_BINNED,
    MODE_COMPARE: MODE_COMPARE,
    MODE_INVERSE_RADIUS: MODE_INVERSE_RADIUS,
    MODE_LEGACY_BINNED: MODE_BINNED,
}

METHOD_LABELS = {
    "legacy": MODE_ORIGINAL,
    "modern": MODE_BINNED,
    "inverse_radius": MODE_INVERSE_RADIUS,
}


class SampleAnalysisWorkspace(tk.Toplevel):
    """Integrated sample-analysis workspace for Original, Modern, and Compare paths."""

    def __init__(
        self,
        parent: tk.Misc,
        project: SampleProject,
        snapshot: Optional[ProjectAnalysisSnapshot],
        mark_unsaved: Optional[Callable[[], None]] = None,
    ) -> None:
        super().__init__(parent)
        self.title("PyRo-FOAMS - Sample Analysis")
        self.transient(parent)
        self.project = project
        self.snapshot = snapshot
        self._mark_unsaved = mark_unsaved
        self._project_owner = getattr(mark_unsaved, "__self__", None)
        self._project_session = getattr(self._project_owner, "projectSessionId", None)
        self._workspace_session = uuid.uuid4().hex
        self._closed = False
        self._owned_after_ids = set()
        self._result_queue: "queue.Queue[tuple[int, object, Optional[BaseException], ProjectAnalysisSnapshot]]" = queue.Queue()
        self._job_generation = 0
        self._active_generation = 0
        self._worker: Optional[threading.Thread] = None
        self._last_completed_snapshot: Optional[ProjectAnalysisSnapshot] = None
        self._completed_signature = None
        self._active_request = None
        self._busy = False
        self._control_states = []
        self._source_keys = ()
        self._prepared_legacy = None
        self._prepared_modern = None
        self._setting_proposal = False

        self._legacy_prepare_cache: dict[tuple, object] = {}
        self._latest_legacy = None
        self._latest_modern = None
        self._latest_compare = None
        self._successful_results = {}
        self._current_view = None
        self._displayed_request = None
        self._displayed_envelopes = ()
        self._displayed_outcomes = ()
        self._diagnostic_inputs = None
        self._selected_saved_run = None
        self._saved_view_data = None
        self._saved_labels = {}
        self._history_queue = queue.Queue()
        self._view_generation = 0
        self._history_loading = False
        self._object_page = 0
        self._distribution_page = 0
        self._distribution_rows = []
        self._object_rows = []
        self._object_row_by_id = {}
        self._export_cancel = threading.Event()
        self._export_queue = queue.Queue()
        self._exporting = False
        self._projection_views = {}
        self._table_run_id = None
        self._history_previous = None
        self._history_request = None
        self._plotted_metadata = {}
        self._plot_data = None
        self._graph_refreshing = False
        self._syncing_output_intent = False
        self._input_table_signature = None
        self._applied_stage = None

        self.modeVar = tk.StringVar(value=MODE_ORIGINAL)
        self.minimumDiameterVar = tk.StringVar(value="2.0")
        self.perimeterProfileVar = tk.StringVar(value=_PERIMETER_ID_TO_LABEL[FOAMS105_PERIMETER_PROFILE_CURRENT])
        self.selectionModeVar = tk.StringVar(value="autosmart")
        self.manualRangesVar = tk.StringVar(value="")
        self.volumeModeVar = tk.StringVar(value="unnormalized")
        self.knownVesicularityVar = tk.StringVar(value="")
        self.sizeLowerCutoffVar = tk.StringVar(value="0.5")
        self.sizeUpperCutoffVar = tk.StringVar(value="1.0")
        self.shapeMinimumVar = tk.StringVar(value="")
        self.shapeModeVar = tk.StringVar(value="initial_analysis")

        self.modernMinDetectableVar = tk.StringVar(value="")
        self.modernMaxReliableVar = tk.StringVar(value="")
        self.modernTransitionBinsVar = tk.StringVar(value="")
        self.modernReconstructVar = tk.BooleanVar(value=False)
        self.modernUpperTailVar = tk.BooleanVar(value=False)
        self.modernEdgesVar = tk.StringVar(value="")
        self.modernSegmentsVar = tk.StringVar(value="")
        self.modernClassModeVar = tk.StringVar(value="Generated classes")
        self.modernGeometricStartVar = tk.StringVar(value="")
        self.modernGeometricCountVar = tk.StringVar(value="8")
        self.modernGeometricStepVar = tk.StringVar(value="0.1")
        self.inverseMinVar = tk.StringVar(value="")
        self.inverseMaxVar = tk.StringVar(value="")
        self.inverseBandwidthVar = tk.StringVar(value="")
        self.inverseIndependentVar = tk.BooleanVar(value=False)
        self.inverseExposureVar = tk.BooleanVar(value=False)
        self.inverseSpheresVar = tk.BooleanVar(value=False)
        setup = project.analysis_setup if isinstance(project.analysis_setup, dict) else {}
        presentation = setup.get("presentation", {})
        if not isinstance(presentation, dict):
            presentation = {}
        self._display_unit = normalized_unit(presentation.get("length_unit", inherited_unit(project)))
        self.displayUnitVar = tk.StringVar(value=self._display_unit)
        self._committed_fields = {}

        self.statusVar = tk.StringVar(value="Ready")
        self.stageVar = tk.StringVar(value="Inputs")
        self.outputIntentVar = tk.StringVar(value="2D measurements and size distribution")
        self.plotTypeVar = tk.StringVar(value=NA_PLOT)
        self.plotMethodVar = tk.StringVar(value="All methods")
        self.plotStageVar = tk.StringVar(value="All series")
        self.plotScaleVar = tk.StringVar(value="Log Y")
        self.plotXAxisVar = tk.StringVar(value="Log diameter")
        self.plotDensityUnitsVar = tk.StringVar(value=presentation.get("density_units", "Canonical mm"))

        self._build_ui()
        self._load_persisted_setup()
        self._set_results([f"Sample: {self.project.sample_name}", "Included accepted binary-mask inputs:"]
            + [f"{image.display_name}: {image.image_id} snapshot={image.snapshot_id} calibration={image.mm_per_px!r} mm/px"
                    for image in self.snapshot.images] if self.snapshot is not None else
                [f"Sample: {self.project.sample_name}", "History view; no current analysis snapshot captured"])
        self._variables = {
            name: value for name, value in vars(self).items() if isinstance(value, tk.Variable)
            and name not in ("statusVar", "resultViewVar", "resultProvenanceVar", "tableMethodVar", "tableGroupVar", "tableStageVar")
            and not name.startswith("plot")
            and name not in ("displayUnitVar", "stageVar", "outputIntentVar")
        }
        for variable in self._variables.values():
            variable.trace_add("write", self._settings_changed)
        self.manualRangesVar.trace_add("write", self._manual_changed)
        for variable in (self.modeVar, self.selectionModeVar, self.volumeModeVar, self.shapeModeVar, self.modernReconstructVar, self.modernClassModeVar):
            variable.trace_add("write", self._settings_visibility)
        self.stageVar.trace_add("write", self._stage_changed)
        self.outputIntentVar.trace_add("write", self._output_intent_changed)
        self.modernEdgesVar.trace_add("write", self._class_edges_changed)
        self._settings_visibility()
        self._refresh_input_stage_table()
        self._refresh_stage_controls()
        self._refresh_display_tables()
        self.protocol("WM_DELETE_WINDOW", self._on_close)
        self.geometry("1200x800")
        self.minsize(980, 640)
        self._refresh_summary_banner()
        self._schedule_after(200, self._watch_inputs)
        self._update_result_choices()
        if self._current_input_problem():
            self.statusVar.set("Current inputs unavailable; saved history remains accessible")
        if self.project.unavailable_history:
            self._append_details(["Unavailable historical runs:", json.dumps(self.project.unavailable_history, ensure_ascii=False, indent=2)])
            self.statusVar.set("Historical runs unavailable; see Details. Preparation remains usable")

    def _build_ui(self) -> None:
        root = ttk.Frame(self, padding=(10, 4))
        root.pack(fill="both", expand=True)
        self._layout_root = root
        self._layout_pending = False
        self._setup_visible = True
        self._plot_entered = False
        root.columnconfigure(0, weight=1)
        root.rowconfigure(6, weight=1)

        summary = ttk.Frame(root)
        summary.grid(row=0, column=0, sticky="ew")
        summary.columnconfigure(0, weight=1)
        self.snapshotSummary = ttk.Label(summary, justify="left")
        self.snapshotSummary.grid(row=0, column=0, sticky="w")
        self.includedSummary = ttk.Label(summary)
        self._method_header = ttk.Frame(summary)
        self._method_header.grid(row=0, column=1, padx=6)
        ttk.Label(self._method_header, text="Method").pack(side="left", padx=3)
        self.methodPresetSelector = ttk.Combobox(self._method_header, textvariable=self.modeVar,
            values=(MODE_ORIGINAL, MODE_BINNED, MODE_INVERSE_RADIUS, MODE_COMPARE), state="readonly", width=36)
        self.methodPresetSelector.pack(side="left")
        self._units_header = ttk.Frame(summary)
        self._units_header.grid(row=0, column=2)
        ttk.Label(self._units_header, text="Display units").pack(side="left", padx=3)
        self.displayUnitSelector = ttk.Combobox(self._units_header, textvariable=self.displayUnitVar, values=LENGTH_UNITS, state="readonly", width=5)
        self.displayUnitSelector.pack(side="left")
        self.displayUnitSelector.bind("<<ComboboxSelected>>", self._change_display_unit)
        self._summary_frame = summary

        stage = ttk.Frame(root)
        stage.grid(row=1, column=0, sticky="ew", pady=(4, 0))
        stage.columnconfigure(1, weight=1)
        self._stage_frame = stage
        selectors = ttk.Frame(stage)
        selectors.grid(row=0, column=0, sticky="w")
        for text in ("Inputs", "Analysis", "Results"):
            ttk.Radiobutton(selectors, text=text, value=text, variable=self.stageVar).pack(side="left", padx=2)
        stage_actions = ttk.Frame(stage)
        self._stage_actions = stage_actions
        self._stage_actions_wrapped = False
        stage_actions.grid(row=0, column=1, sticky="e")
        self.stagePrimaryButton = ttk.Button(stage_actions, width=14)
        self.stagePrimaryButton.pack(side="left", padx=(8, 0))
        self.stageBackButton = ttk.Button(stage_actions, width=15)
        self.stageBackButton.pack(side="left", padx=(6, 0))
        self.cancelButton = ttk.Button(stage_actions, text="Cancel", command=self._cancel_job, state="disabled", width=6)
        self.cancelButton.pack(side="left", padx=(6, 0))
        self.setupToggleButton = ttk.Button(stage_actions, text="Hide setup", command=self._toggle_setup, width=10)
        self.setupToggleButton.pack(side="left", padx=(6, 0))
        self.stageGuideLabel = ttk.Label(stage, justify="left", wraplength=900)
        self.stageGuideLabel.grid(row=2, column=0, columnspan=2, sticky="ew", pady=(2, 0))

        setup = ttk.Frame(root, padding=(0, 2))
        setup.grid(row=2, column=0, sticky="ew", pady=(4, 0))
        self.setupBody = setup
        setup_canvas = tk.Canvas(setup, height=230, highlightthickness=0)
        self._setup_canvas = setup_canvas
        setup_canvas.grid(row=0, column=0, sticky="nsew")
        setup.columnconfigure(0, weight=1)
        setup.rowconfigure(0, weight=1)
        self._setup_vertical = ttk.Scrollbar(setup, orient="vertical", command=setup_canvas.yview)
        self._setup_vertical.grid(row=0, column=1, sticky="ns")
        self._setup_horizontal = ttk.Scrollbar(setup, orient="horizontal", command=setup_canvas.xview)
        setup_canvas.configure(yscrollcommand=self._setup_vertical.set,
                       xscrollcommand=self._setup_horizontal.set)
        controls = ttk.Frame(setup_canvas, padding=(8, 4))
        self.setupControls = controls
        setup_canvas.create_window((0, 0), window=controls, anchor="nw")

        def sync_setup_scroll(_event=None):
            setup_canvas.configure(scrollregion=setup_canvas.bbox("all"))
            if controls.winfo_reqwidth() > setup_canvas.winfo_width() > 1:
                self._setup_horizontal.grid(row=1, column=0, sticky="ew")
            else:
                self._setup_horizontal.grid_remove()
        controls.bind("<Configure>", sync_setup_scroll)
        setup_canvas.bind("<Configure>", sync_setup_scroll, add="+")

        self._build_method_settings(controls)

        primary = ttk.Frame(root)
        self._primary_actions = primary
        self.runButton = ttk.Button(primary, text="Run analysis", command=self._run_analysis)
        self.backButton = ttk.Button(primary, text="Back to preparation", command=self._on_close)
        action_frame = ttk.Frame(root)
        action_frame.grid(row=4, column=0, sticky="ew")
        self._secondary_actions = action_frame
        action_canvas = tk.Canvas(action_frame, height=44, highlightthickness=0)
        action_canvas.pack(fill="x")
        action_scroll = ttk.Scrollbar(action_frame, orient="horizontal", command=action_canvas.xview)
        action_scroll.pack(fill="x")
        action_canvas.configure(xscrollcommand=action_scroll.set)
        actions = ttk.Frame(action_canvas)
        action_canvas.create_window((0, 0), window=actions, anchor="nw")
        actions.bind("<Configure>", lambda event: (action_canvas.configure(scrollregion=action_canvas.bbox("all")),
                              action_canvas.configure(height=actions.winfo_reqheight())))
        input_actions = ttk.LabelFrame(actions, text="Inputs", padding=2)
        input_actions.pack(side="left", padx=3)
        setup_actions = ttk.LabelFrame(actions, text="Setup", padding=2)
        setup_actions.pack(side="left", padx=3)
        self._saved_actions = ttk.LabelFrame(actions, text="Saved runs", padding=2)
        self._saved_actions.pack(side="left", padx=3)
        self.suggestButton = ttk.Button(input_actions, text="Suggest cutoffs", command=self._suggest_cutoffs)
        self.suggestButton.pack(side="left", padx=(8, 0))
        self.saveSetupButton = ttk.Button(setup_actions, text="Save setup", command=self._save_current_setup)
        self.saveSetupButton.pack(side="left", padx=8)
        self.prepareButton = ttk.Button(input_actions, text="Prepare / inspect", command=lambda: self._start_job("prepare"))
        self.prepareButton.pack(side="left", padx=8)
        self.previewButton = ttk.Button(input_actions, text="Review selection", command=lambda: self._start_job("preview"))
        self.previewButton.pack(side="left")
        self.shapeUpdateButton = ttk.Button(setup_actions, text="Update shape minimum", command=self._update_shape_minimum)
        self.shapeUpdateButton.pack(side="left", padx=8)
        self.useRunSettingsButton = ttk.Button(self._saved_actions, text="Use this run's settings", command=self._use_run_settings)
        self.useRunSettingsButton.pack(side="left", padx=8)
        self.exportRunButton = ttk.Button(self._saved_actions, text="Export selected run", command=self._export_run)
        self.exportRunButton.pack(side="left", padx=8)
        ttk.Button(input_actions, text="Measurements", command=self._open_measurements).pack(side="left", padx=8)
        status_frame = ttk.Frame(root)
        status_frame.grid(row=5, column=0, sticky="ew", pady=4)
        status_frame.columnconfigure(0, weight=1)
        self._status_frame = status_frame
        self._status_canvas = tk.Canvas(status_frame, height=24, highlightthickness=0)
        self._status_canvas.grid(row=0, column=0, sticky="ew")
        self.statusLabel = ttk.Label(self._status_canvas, textvariable=self.statusVar, justify="left")
        self._status_window = self._status_canvas.create_window((0, 0), window=self.statusLabel, anchor="nw")
        self._status_scroll = ttk.Scrollbar(status_frame, orient="vertical", command=self._status_canvas.yview)
        self._status_canvas.configure(yscrollcommand=self._status_scroll.set)
        self._status_canvas.configure(takefocus=True)
        self._status_canvas.bind("<Up>", lambda event: self._status_canvas.yview_scroll(-1, "units"))
        self._status_canvas.bind("<Down>", lambda event: self._status_canvas.yview_scroll(1, "units"))
        self.statusLabel.bind("<Configure>", self._queue_layout)

        results = ttk.Frame(root, padding=(0, 2))
        results.grid(row=6, column=0, sticky="nsew")
        results.columnconfigure(0, weight=1)
        results.rowconfigure(2, weight=1)
        self._results_frame = results
        self.resultViewVar = tk.StringVar(value="Current request")
        self.resultProvenanceVar = tk.StringVar(value="No completed result selected")
        self.resultViewSelector = ttk.Combobox(results, textvariable=self.resultViewVar,
            values=("Current request",), state="readonly", width=60)
        self.resultViewSelector.grid(row=0, column=0, sticky="ew")
        self.resultViewSelector.bind("<<ComboboxSelected>>", self._select_result_view)
        self.resultSaveGraphButton = ttk.Button(results, text="Save graph", command=self._save_graph)
        self.resultSaveGraphButton.grid(row=0, column=1, padx=(6, 0), sticky="e")
        self.resultProvenanceLabel = ttk.Label(results, textvariable=self.resultProvenanceVar, justify="left")
        self.resultProvenanceLabel.grid(row=1, column=0, columnspan=2, sticky="ew")
        views = ttk.Notebook(results)
        views.grid(row=2, column=0, columnspan=2, sticky="nsew")
        self.resultsNotebook = views
        table_frame = ttk.Frame(views)
        plot_frame = ttk.Frame(views)
        details_frame = ttk.Frame(views)
        views.add(table_frame, text="Distributions")
        views.add(plot_frame, text="Plot")
        views.add(details_frame, text="Details / raw identities")
        overview_frame = ttk.Frame(views)
        objects_frame = ttk.Frame(views)
        views.insert(0, overview_frame, text="Overview")
        views.tab(details_frame, text="Details")
        views.add(objects_frame, text="Objects / shape")
        self._plot_frame = plot_frame
        self._overview_frame = overview_frame
        self.overviewText = tk.Text(overview_frame, wrap="word", height=10)
        self.overviewText.pack(fill="both", expand=True)
        self.objectsTable = ttk.Treeview(objects_frame, columns=("method", "image", "object", "diameter", "area", "selected", "shape"), show="headings", height=10)
        for name, heading in zip(self.objectsTable.cget("columns"), ("Method", "Image ID", "Object ID", "Diameter mm", "Area mm^2", "Raw selected", "Shape population")):
            self.objectsTable.heading(name, text=heading)
            self.objectsTable.column(name, width=135, stretch=False)
        objects_frame.columnconfigure(0, weight=1)
        objects_frame.rowconfigure(0, weight=1)
        self.objectsTable.grid(row=0, column=0, sticky="nsew")
        object_scroll = ttk.Scrollbar(objects_frame, orient="vertical", command=self.objectsTable.yview)
        object_scroll.grid(row=0, column=1, sticky="ns")
        object_horizontal = ttk.Scrollbar(objects_frame, orient="horizontal", command=self.objectsTable.xview)
        object_horizontal.grid(row=1, column=0, sticky="ew")
        self.objectsTable.configure(yscrollcommand=object_scroll.set, xscrollcommand=object_horizontal.set)
        object_actions = ttk.Frame(objects_frame)
        object_actions.grid(row=2, column=0, sticky="ew")
        ttk.Button(object_actions, text="Previous page", command=lambda: self._page_objects(-1)).pack(side="left")
        ttk.Button(object_actions, text="Next page", command=lambda: self._page_objects(1)).pack(side="left", padx=8)
        self.objectPageLabel = ttk.Label(object_actions)
        self.objectPageLabel.pack(side="left")
        ttk.Button(object_actions, text="Shape statistics", command=self._inspect_shape_statistics).pack(side="left", padx=8)
        for column in self.objectsTable.cget("columns"):
            self.objectsTable.heading(column, command=lambda name=column: self._sort_object_page(name))
        self.objectsTable.bind("<<TreeviewSelect>>", self._inspect_object)
        views.bind("<<NotebookTabChanged>>", self._results_tab_changed)
        columns = ("method", "group", "bin", "lower", "upper", "count", "area", "na", "nv", "volume")
        self.distributionTable = ttk.Treeview(table_frame, columns=columns, show="headings", selectmode="extended")
        for column, label in zip(columns, ("Method", "Group", "Bin", "Lower mm", "Upper mm", "Count", "Area mm^2", "N_A mm^-2", "N_V mm^-3", "Volume fraction")):
            self.distributionTable.heading(column, text=label)
            self.distributionTable.column(column, width=110, stretch=False)
        self.distributionTable.grid(row=0, column=0, sticky="nsew")
        table_frame.rowconfigure(0, weight=1)
        table_frame.columnconfigure(0, weight=1)
        vertical = ttk.Scrollbar(table_frame, orient="vertical", command=self.distributionTable.yview)
        vertical.grid(row=0, column=1, sticky="ns")
        horizontal = ttk.Scrollbar(table_frame, orient="horizontal", command=self.distributionTable.xview)
        horizontal.grid(row=1, column=0, sticky="ew")
        self.distributionTable.configure(yscrollcommand=vertical.set, xscrollcommand=horizontal.set)
        self.distributionTable.bind("<<TreeviewSelect>>", self._select_bins)
        self.binGroupVar = tk.StringVar(value="")
        self.binGroupSelector = ttk.Combobox(table_frame, textvariable=self.binGroupVar, state="readonly")
        self.binGroupSelector.grid(row=2, column=0, sticky="w")
        self.applyBinsButton = ttk.Button(table_frame, text="Apply selected bins to group", command=self._apply_selected_bins)
        self.applyBinsButton.grid(row=3, column=0, sticky="w")
        table_filters = ttk.Frame(table_frame)
        table_filters.grid(row=4, column=0, sticky="ew")
        self.tableMethodVar = tk.StringVar(value="All")
        self.tableGroupVar = tk.StringVar(value="All")
        self.tableStageVar = tk.StringVar(value="All")
        self.tableFilters = []
        for variable, options in ((self.tableMethodVar, ("All", "legacy", "modern")),
                                  (self.tableGroupVar, ("All",)), (self.tableStageVar, ("All", "prepared", "selected"))):
            control = ttk.Combobox(table_filters, textvariable=variable, values=options, state="readonly", width=12)
            control.pack(side="left", padx=4)
            control.bind("<<ComboboxSelected>>", lambda event: self._filter_saved_tables())
            self.tableFilters.append(control)
        ttk.Button(table_filters, text="Previous", command=lambda: self._page_distributions(-1)).pack(side="left", padx=4)
        ttk.Button(table_filters, text="Next", command=lambda: self._page_distributions(1)).pack(side="left")
        self.figure = Figure(figsize=(6, 3), dpi=100, constrained_layout=True)
        self._build_plot_controls(plot_frame)
        self.plotAxes = self.figure.add_subplot(111)
        self.plotCanvas = FigureCanvasTkAgg(self.figure, master=plot_frame)
        self.plotCanvas.get_tk_widget().pack(fill="both", expand=True)
        self.plotNavigation = NavigationToolbar2(self.plotCanvas)
        self.resultsText = tk.Text(details_frame, wrap="word", height=14)
        self.resultsText.pack(fill="both", expand=True)
        for container, canvas in ((controls, setup_canvas), (actions, action_canvas)):
            pending = [container]
            while pending:
                widget = pending.pop()
                pending.extend(widget.winfo_children())
                widget.bind("<FocusIn>", lambda event, target=widget, viewport=canvas, content=container:
                            self._reveal_control(target, viewport, content), add="+")
        root.bind("<Configure>", self._queue_layout)
        self.resultProvenanceLabel.bind("<Configure>", self._queue_layout)

    def _build_method_settings(self, controls):
        self._stageHost = ttk.Frame(controls)
        self._stageHost.pack(fill="x")
        self.inputsStage = ttk.LabelFrame(self._stageHost, text="Inputs - confirm accepted snapshots", padding=(6, 4))
        self.inputsStage.pack(fill="x", pady=(0, 6))
        self.inputsTable = ttk.Treeview(self.inputsStage, columns=("name", "included", "accepted", "calibration", "status"),
            show="headings", height=5)
        for key, title, width in (("name", "Image", 210), ("included", "Included", 80),
                                  ("accepted", "Accepted", 80), ("calibration", "Calibration", 130), ("status", "Status", 340)):
            self.inputsTable.heading(key, text=title)
            self.inputsTable.column(key, width=width, stretch=False)
        self.inputsTable.grid(row=0, column=0, sticky="ew")
        self.inputsTable.bind("<<TreeviewSelect>>", self._select_input_stage_row)
        self.inputsStage.columnconfigure(0, weight=1)
        self.inputsSelectionLabel = ttk.Label(self.inputsStage, justify="left", wraplength=760)
        self.inputsSelectionLabel.grid(row=1, column=0, sticky="ew", pady=(4, 0))

        self.readinessLabel = ttk.Label(controls, text="Accepted masks; choose method inputs, then Run analysis", wraplength=680)
        self.readinessLabel.pack(fill="x", pady=(0, 4))
        self.analysisStage = ttk.LabelFrame(self._stageHost, text="Analysis - method and outputs", padding=(6, 4))
        self.analysisStage.pack(fill="x", pady=(0, 6))
        intent = ttk.Frame(self.analysisStage)
        self._output_intent_frame = intent
        intent.pack(fill="x")
        ttk.Radiobutton(intent, text="2D measurements and size distribution", value="2D measurements and size distribution",
            variable=self.outputIntentVar).pack(anchor="w")
        ttk.Radiobutton(intent, text="Include 3D size distribution", value="Include 3D size distribution",
            variable=self.outputIntentVar).pack(anchor="w")
        self.outputIntentHelp = ttk.Label(self.analysisStage, justify="left", wraplength=760)
        self.outputIntentHelp.pack(fill="x", pady=(4, 0))
        self.originalSettingsToggle = ttk.Button(controls, text=MODE_ORIGINAL + " settings", command=lambda: self._toggle_method_section("legacy"))
        self.originalSettingsToggle.pack(anchor="w")
        self.originalSettings = ttk.Frame(controls, padding=(0, 4))
        self.originalSettings.pack(fill="x")
        self.modernSettingsToggle = ttk.Button(controls, text=MODE_BINNED + " settings", command=lambda: self._toggle_method_section("modern"))
        self.modernSettingsToggle.pack(anchor="w")
        self.modernSettings = ttk.Frame(controls, padding=(0, 4))
        self.modernSettings.pack(fill="x")
        self.inverseSettings = ttk.Frame(controls, padding=(0, 4))
        self.inverseSettings.pack(fill="x")
        self.inverseAdvanced = ttk.Frame(self.inverseSettings)
        for key, label, variable in (("inverse_min", "Smallest reliably detectable pore diameter", self.inverseMinVar),
                                     ("inverse_max", "Largest reliable pore diameter (optional)", self.inverseMaxVar),
                                     ("inverse_bandwidth", "Radius bandwidth (optional)", self.inverseBandwidthVar)):
            row = ttk.Frame(self.inverseAdvanced if key == "inverse_bandwidth" else self.inverseSettings)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label).pack(anchor="w")
            number = CommittedNumber(row, variable, self.displayUnitVar, physical=True)
            number.pack(anchor="w")
            self._committed_fields[key] = ("inverse_radius", number)
        self.inverseAdvancedButton = ttk.Button(self.inverseSettings, text="Advanced", command=self._toggle_inverse_advanced)
        self.inverseAdvancedButton.pack(anchor="w", pady=3)
        self.inverseConfirmations = []
        for text, variable in (("Fields are distinct and non-overlapping", self.inverseIndependentVar),
                               ("Each full field has complete exposure over the trusted size range", self.inverseExposureVar),
                               ("Parents are spherical and sections are random and thin", self.inverseSpheresVar)):
            check = ttk.Checkbutton(self.inverseSettings, text=text, variable=variable)
            check.pack(anchor="w")
            self.inverseConfirmations.append(check)
        ttk.Label(self.inverseSettings, justify="left", wraplength=660,
            text="All accepted pore sections are counted, including boundary-touching sections. Gaussian smoothing is uncorrected near zero; the default grid assumes no parents beyond 1.5 times the largest retained radius.").pack(fill="x", pady=4)
        self._method_expanded = {"legacy": True, "modern": True}
        self._advanced_original_open = False
        self._advanced_modern_open = False
        self.advancedOriginalSettings = ttk.Frame(self.originalSettings)
        self.advancedModernSettings = ttk.Frame(self.modernSettings)
        self.settingRows = {}
        self.settingInputs = {}
        self._modern_feedback = {}
        self._method_rows = {"legacy": [], "modern": []}

        def field(parent, key, label, variable, values=None, method="legacy"):
            if key in ("normalization", "vesicularity", "category_lower", "category_upper", "shape_mode", "shape_minimum"):
                parent = self.advancedOriginalSettings
            if key == "reliability":
                parent = self.advancedModernSettings
            row = ttk.Frame(parent)
            row.pack(fill="x", pady=3)
            ttk.Label(row, text=label).pack(anchor="w")
            if key == "manual":
                widget = self.originalRangeEditor = GroupRangeEditor(row, variable, self.displayUnitVar, self._group_choices)
            elif key == "edges":
                widget = ttk.Frame(row)
                self.classModeSelector = ttk.Combobox(widget, textvariable=self.modernClassModeVar,
                    values=("Generated classes", "Custom classes"), state="readonly", width=24)
                self.classModeSelector.pack(anchor="w")
                self.classEditor = IntervalEditor(widget, variable, self.displayUnitVar)
                self.generatedClasses = ttk.Frame(widget)
                for name, title, source, physical, suffix in (
                    ("start", "Starting diameter (optional; automatic if blank)", self.modernGeometricStartVar, True, ""),
                    ("count", "Minimum number of classes", self.modernGeometricCountVar, False, "classes"),
                    ("step", "Geometric log10 step", self.modernGeometricStepVar, False, "decades")):
                    ttk.Label(self.generatedClasses, text=title).pack(anchor="w")
                    number = CommittedNumber(self.generatedClasses, source, self.displayUnitVar, physical=physical, suffix=suffix, changed=self._preview_classes)
                    number.pack(anchor="w")
                    self._committed_fields["geometric_" + name] = ("modern", number)
                self.classPreview = ttk.Label(widget, wraplength=620, justify="left")
                self.classPreview.pack(fill="x")
            elif key == "segments":
                widget = self.modernRangeEditor = GroupRangeEditor(row, variable, self.displayUnitVar, self._group_choices, self._interval_choices)
            elif values is not None:
                widget = ttk.Combobox(row, textvariable=variable, values=values, state="readonly", width=46)
            else:
                physical = key in ("category_lower", "category_upper", "detection", "reliability")
                widget = CommittedNumber(row, variable, self.displayUnitVar, physical=physical,
                    suffix="%" if key == "vesicularity" else "px" if key in ("minimum", "shape_minimum") else "")
                self._committed_fields[key] = (method, widget)
            widget.pack(anchor="w", fill="none" if isinstance(widget, CommittedNumber) else "x")
            if method == "modern":
                self._modern_feedback[key] = ttk.Label(row, foreground="#a32929", wraplength=660, justify="left")
            self.settingRows[key] = row
            self.settingInputs[key] = widget.entry if isinstance(widget, CommittedNumber) else widget
            self._method_rows[method].append((key, row))
            return row

        field(self.originalSettings, "minimum", "Minimum diameter (px)", self.minimumDiameterVar)
        field(self.originalSettings, "selection", "Selection", self.selectionModeVar, ("autosmart", "manual"))
        field(self.originalSettings, "manual", "Manual source ranges", self.manualRangesVar)
        field(self.originalSettings, "normalization", "Normalization mode", self.volumeModeVar, ("unnormalized", "integrated_2d", "known_vesicularity"))
        field(self.originalSettings, "vesicularity", "Known vesicularity (%)", self.knownVesicularityVar)
        field(self.originalSettings, "category_lower", "Lower size-category boundary", self.sizeLowerCutoffVar)
        field(self.originalSettings, "category_upper", "Upper size-category boundary", self.sizeUpperCutoffVar)
        field(self.originalSettings, "shape_mode", "Shape mode", self.shapeModeVar, ("initial_analysis", "updated_minimum"))
        field(self.originalSettings, "shape_minimum", "Updated shape minimum (pixels)", self.shapeMinimumVar)
        self.advancedOriginalButton = ttk.Button(self.originalSettings, text="Advanced Original settings", command=self._toggle_advanced_original)
        self.advancedOriginalButton.pack(anchor="w", pady=4)
        advanced = self.advancedOriginalSettings
        advanced.pack(fill="x")
        self.advancedOriginalSettings = advanced
        field(advanced, "perimeter", "Perimeter calculation", self.perimeterProfileVar, tuple(_PERIMETER_ID_TO_LABEL.values()))
        self.perimeterHelp = ttk.Label(advanced, justify="left", wraplength=660,
            text="R2025b is the MATLAB release used to verify both perimeter estimators, not image resolution. No MATLAB installation is required. Estimates affect perimeter-dependent shape measures; PerimeterOld is not a separate old-runtime capture.")
        self.perimeterHelp.pack(fill="x", pady=4)
        field(self.modernSettings, "detection", "Smallest reliably detectable diameter", self.modernMinDetectableVar, method="modern")
        self.detectionHelp = ttk.Label(self.modernSettings, text="Minimum pore diameter reliably detectable at this image resolution. This is not the segmentation area cutoff (px\u00b2) or Original's diameter cutoff (px).", wraplength=660, justify="left")
        self.detectionHelp.pack(fill="x")
        self.modernValidationLabel = self._modern_feedback["detection"]
        field(self.modernSettings, "reliability", "Largest reliable diameter (optional)", self.modernMaxReliableVar, method="modern")
        field(self.modernSettings, "edges", "Size classes", self.modernEdgesVar, method="modern")
        field(self.modernSettings, "segments", "Source-group class ranges", self.modernSegmentsVar, method="modern")
        self.singleGroupHelp = ttk.Label(self.modernSettings, text="Single resolution group: all bins use that group's automatic ownership.", wraplength=660)
        self.singleGroupHelp.pack(fill="x")
        self.advancedModernButton = ttk.Button(self.modernSettings, text="Advanced Modern settings", command=self._toggle_advanced_modern)
        self.advancedModernButton.pack(anchor="w")
        self.advancedModernSettings.pack(fill="x")
        self.modernReconstructionCheck = ttk.Checkbutton(self.advancedModernSettings, text="Enable spherical 3D reconstruction", variable=self.modernReconstructVar)
        self.modernReconstructionCheck.pack(anchor="w", pady=4)
        self.modernUpperTailCheck = ttk.Checkbutton(self.advancedModernSettings, text="Assume no larger 3D pores above the selected upper edge", variable=self.modernUpperTailVar)
        self.modernUpperTailCheck.pack(anchor="w")
        self._modern_feedback["reconstruction"] = ttk.Label(self.advancedModernSettings, foreground="#a32929", wraplength=660, justify="left")

    def _toggle_method_section(self, method):
        self._method_expanded[method] = not self._method_expanded[method]
        self._settings_visibility()

    def _group_choices(self):
        groups = {}
        for image in self.project.images:
            scale = calibration_mm_per_px(image)
            if image.analysis_included and scale is not None:
                groups.setdefault(scale, []).append(image.display_name)
        return {f"group-{index + 1}": f"Group {index + 1}: {', '.join(names)[:65]}"
                for index, (_scale, names) in enumerate(sorted(groups.items(), reverse=True))}

    def _class_edges_changed(self, *_args):
        if self.modernEdgesVar.get().strip():
            self.modernClassModeVar.set("Custom classes")
        self._preview_classes()

    def _preview_classes(self):
        self._preview_edges = ()
        try:
            if self.modernClassModeVar.get() == "Custom classes":
                self._preview_edges = tuple(float(part) for part in self.modernEdgesVar.get().split(",") if part.strip())
            elif self.modernGeometricStartVar.get().strip():
                self._preview_edges = geometric_diameter_bin_spec(float(self.modernGeometricStartVar.get()),
                    int(float(self.modernGeometricCountVar.get())), float(self.modernGeometricStepVar.get())).edges_mm
            elif self._prepared_modern is not None and self._displayed_request is not None:
                config = self._displayed_request.modern_config
                if (config is not None and config.bin_edges_mm is None
                        and config.geometric_start_mm is None and self._displayed_request.input_signature == self._input_signature()
                        and config.geometric_bin_count == int(float(self.modernGeometricCountVar.get()))
                        and config.geometric_log10_step == float(self.modernGeometricStepVar.get())):
                    self._preview_edges = self._prepared_modern.bin_edges_mm
            choices = self._interval_choices()
            message = " | ".join(choices[:12])
            if len(choices) > 12:
                message += f" | {len(choices)} classes total"
            if not choices:
                message = "Automatic class grid: use Prepare / inspect to preview accepted-object coverage. No detection limit is inferred."
            elif self.modernClassModeVar.get() == "Generated classes":
                message += " | Preparation extends upper coverage using the existing generation rule."
            self.classPreview.configure(text=message)
        except (ValueError, OverflowError) as exc:
            self.classPreview.configure(text="Generated classes: " + str(exc))
        if hasattr(self, "modernRangeEditor"):
            self.modernRangeEditor.render()

    def _interval_choices(self):
        edges = getattr(self, "_preview_edges", ())
        scale = unit_scale(self.displayUnitVar.get())
        return tuple(f"{index + 1}: [{lower / scale:.8g}, {upper / scale:.8g}{']' if index == len(edges) - 2 else ')'} {self.displayUnitVar.get()}"
                     for index, (lower, upper) in enumerate(zip(edges, edges[1:])))

    def _field_applicable(self, key):
        return not ((key == "vesicularity" and self.volumeModeVar.get() != "known_vesicularity")
                    or (key == "shape_minimum" and self.shapeModeVar.get() != "updated_minimum")
                    or (key.startswith("geometric_") and self.modernClassModeVar.get() != "Generated classes"))

    def _commit_method_inputs(self, method):
        valid = all([number.commit() for key, (owner, number) in self._committed_fields.items()
                     if owner == method and self._field_applicable(key)])
        if method == "legacy" and self.selectionModeVar.get() == "manual":
            if not self.originalRangeEditor.commit():
                raise SampleAnalysisError("Correct the highlighted Original source range")
        if method == "modern":
            if self.modernClassModeVar.get() == "Custom classes":
                if not self.classEditor.commit():
                    raise SampleAnalysisError("Bin edges: correct the highlighted size-class boundary")
            if len(self._group_choices()) > 1:
                if not self.modernRangeEditor.commit():
                    raise SampleAnalysisError("Source-group plan: select both class endpoints")
        if not valid:
            raise SampleAnalysisError("Correct the highlighted input before running")

    def _save_presentation(self):
        previous = normalize_analysis_setup(self.project.analysis_setup)
        if not previous:
            previous = {"schema": 2, "mode": self._mode_storage_value(self.modeVar.get()), "legacy": {}, "modern": {}}
        previous["presentation"] = {"length_unit": self._display_unit, "density_units": self.plotDensityUnitsVar.get()}
        self.project.analysis_setup = previous
        if self._mark_unsaved is not None:
            self._mark_unsaved()

    def _change_display_unit(self, _event=None):
        requested = normalized_unit(self.displayUnitVar.get())
        self._invalidate_pending_graph_history()
        self.displayUnitVar.set(self._display_unit)
        mode = self._mode_label(self.modeVar.get())
        active = ("legacy", "modern") if mode == MODE_COMPARE else ("inverse_radius" if mode == MODE_INVERSE_RADIUS else "modern" if mode == MODE_BINNED else "legacy",)
        numbers = [number for key, (method, number) in self._committed_fields.items() if method in active and self._field_applicable(key)]
        if "legacy" in active and self.selectionModeVar.get() == "manual":
            numbers += self.originalRangeEditor.numbers
        if "modern" in active and self.modernClassModeVar.get() == "Custom classes":
            numbers += self.classEditor.numbers
        if not all([number.commit() for number in numbers]):
            self.statusVar.set("Commit or correct the highlighted value before changing units")
            return
        pending = {}
        for number in ([item for _method, item in self._committed_fields.values()]
                       + self.classEditor.numbers + self.originalRangeEditor.numbers):
            if number.text.get() != number._rendered:
                raw = number.text.get()
                try:
                    value = float(raw)
                    if number.physical:
                        raw = format(value * unit_scale(self._display_unit) / unit_scale(requested), ".17g")
                except ValueError:
                    pass
                pending[str(number.canonical)] = raw
        self._display_unit = requested
        self.displayUnitVar.set(requested)
        for _method, number in self._committed_fields.values():
            number.render()
        self.classEditor.render()
        self.originalRangeEditor.render()
        self._preview_classes()
        for number in ([item for _method, item in self._committed_fields.values()]
                   + self.classEditor.numbers + self.originalRangeEditor.numbers):
            if str(number.canonical) in pending:
                number.text.set(pending[str(number.canonical)])
        self._save_presentation()
        self._refresh_display_tables()
        self._refresh_input_stage_table()
        self._refresh_graph()

    def _refresh_display_tables(self):
        unit = self.displayUnitVar.get()
        for column, title in (("lower", f"Lower ({unit})"), ("upper", f"Upper ({unit})"), ("area", f"Area ({unit}^2)")):
            if column in self.distributionTable["columns"]:
                self.distributionTable.heading(column, text=title)
            self.objectsTable.heading("diameter", text=f"Diameter ({unit})")
            self.objectsTable.heading("area", text=f"Area ({unit}^2)")
            self.distributionTable.heading("na", text=f"N_A ({self._density_unit()}^-2)")
            self.distributionTable.heading("nv", text=f"N_V ({self._density_unit()}^-3)")
        if self._distribution_rows:
            self._filter_saved_tables()
        if self._object_rows:
            self._page_objects(0)

    def _density_unit(self):
        return self.displayUnitVar.get() if self.plotDensityUnitsVar.get() == "Match display units" else "mm"

    def _display_units(self):
        return {"length": self.displayUnitVar.get(), "area": self.displayUnitVar.get() + "^2",
                "N_A": self._density_unit() + "^-2", "N_V": self._density_unit() + "^-3"}

    def _scaled_cell(self, value, factor):
        return value * factor if isinstance(value, (int, float)) else value

    def _toggle_advanced_original(self):
        self._advanced_original_open = not self._advanced_original_open
        self._settings_visibility()

    def _toggle_advanced_modern(self):
        self._advanced_modern_open = not self._advanced_modern_open
        self._settings_visibility()

    def _toggle_inverse_advanced(self):
        if self.inverseAdvanced.winfo_manager():
            self.inverseAdvanced.pack_forget()
        else:
            self.inverseAdvanced.pack(fill="x")

    def _settings_visibility(self, *_args):
        mode = self._mode_label(self.modeVar.get())
        original = mode in (MODE_ORIGINAL, MODE_COMPARE)
        modern = mode in (MODE_BINNED, MODE_COMPARE)
        inverse_radius = mode == MODE_INVERSE_RADIUS
        self._output_intent_frame.pack_forget()
        if not inverse_radius:
            self._output_intent_frame.pack(fill="x", before=self.outputIntentHelp)
        self._syncing_output_intent = True
        try:
            if modern:
                self.outputIntentVar.set("Include 3D size distribution" if self.modernReconstructVar.get() else "2D measurements and size distribution")
            else:
                self.outputIntentVar.set("Include 3D size distribution" if self.outputIntentVar.get() == "Include 3D size distribution" else "2D measurements and size distribution")
        finally:
            self._syncing_output_intent = False
        if mode == MODE_ORIGINAL:
            self.outputIntentHelp.configure(text="Original FOAMS includes its built-in 3D conversion path and also provides 2D outputs.")
        elif mode == MODE_COMPARE:
            self.outputIntentHelp.configure(text=("Compare runs both methods independently. If Modern 3D is not requested, "
                "Original FOAMS 3D conversion remains available but is not shown as a two-method 3D comparison."))
        elif inverse_radius:
            self.outputIntentHelp.configure(text="Independent adaptive 2D measurement and inferred 3D distribution with a 2D forward-fit check.")
        else:
            self.outputIntentHelp.configure(text=("3D maps to the existing PyRo binned spherical reconstruction setting and requires explicit upper-tail assumption consent. "
                "No reconstruction runs until the required settings are valid."))
        for widget in (self.originalSettings, self.modernSettings, self.inverseSettings, self.originalSettingsToggle, self.modernSettingsToggle):
            widget.pack_forget()
        if inverse_radius:
            self.inverseSettings.pack(fill="x")
        if original:
            if mode == MODE_COMPARE:
                self.originalSettingsToggle.pack(fill="x")
            if mode != MODE_COMPARE or self._method_expanded["legacy"]:
                self.originalSettings.pack(fill="x")
        if modern:
            if mode == MODE_COMPARE:
                self.modernSettingsToggle.pack(fill="x")
            if mode != MODE_COMPARE or self._method_expanded["modern"]:
                self.modernSettings.pack(fill="x")
        for method, rows in self._method_rows.items():
            for _key, row in rows:
                row.pack_forget()
            for key, row in rows:
                show = key != "manual" or self.selectionModeVar.get() == "manual"
                show = show and (key != "vesicularity" or self.volumeModeVar.get() == "known_vesicularity")
                show = show and (key != "shape_minimum" or self.shapeModeVar.get() == "updated_minimum")
                scales = {calibration_mm_per_px(image) for image in self.project.images if image.analysis_included and calibration_mm_per_px(image) is not None}
                show = show and (key != "segments" or len(scales) > 1)
                if show:
                    row.pack(fill="x", pady=3)
        self.advancedOriginalSettings.pack_forget()
        if self._advanced_original_open:
            self.advancedOriginalSettings.pack(fill="x")
        self.advancedOriginalButton.pack_forget()
        self.advancedOriginalButton.pack(anchor="w", pady=4)
        for widget in (self.detectionHelp, self.modernReconstructionCheck):
            widget.pack_forget()
        self.detectionHelp.pack(fill="x")
        self.modernReconstructionCheck.pack(anchor="w", pady=4)
        self.modernUpperTailCheck.pack_forget()
        if self.modernReconstructVar.get():
            self.modernUpperTailCheck.pack(anchor="w")
        feedback = self._modern_feedback["reconstruction"]
        feedback.pack_forget()
        if self.modernReconstructVar.get() and feedback.cget("text"):
            feedback.pack(fill="x")
        self.singleGroupHelp.pack_forget()
        if len({calibration_mm_per_px(image) for image in self.project.images if image.analysis_included}) == 1:
            self.singleGroupHelp.pack(fill="x")
        self.suggestButton.pack_forget()
        self.shapeUpdateButton.pack_forget()
        self.prepareButton.pack_forget()
        self.previewButton.pack_forget()
        if not inverse_radius:
            self.prepareButton.pack(side="left", padx=8)
            self.previewButton.pack(side="left")
        if original:
            self.suggestButton.pack(side="left", padx=8)
            self.shapeUpdateButton.pack(side="left", padx=8)
        scales = {calibration_mm_per_px(image) for image in self.project.images if image.analysis_included and calibration_mm_per_px(image) is not None}
        self.previewButton.configure(text="Review image ranges" if modern and len(scales) > 1 else "Review selection")
        self.advancedModernSettings.pack_forget()
        self.advancedModernButton.pack_forget()
        self.advancedModernButton.pack(anchor="w", pady=4)
        if self._advanced_modern_open:
            self.advancedModernSettings.pack(fill="x")
        self.classEditor.pack_forget()
        self.generatedClasses.pack_forget()
        if self.modernClassModeVar.get() == "Custom classes":
            self.classEditor.pack(fill="x", before=self.classPreview)
        else:
            self.generatedClasses.pack(fill="x", before=self.classPreview)
        self._preview_classes()
        self._refresh_stage_controls()
        self._queue_layout()

    def _build_plot_controls(self, parent):
        viewport = ttk.Frame(parent)
        viewport.pack(fill="x")
        self.plotToolbar = viewport
        canvas = tk.Canvas(viewport, height=60, highlightthickness=0)
        canvas.pack(fill="x")
        horizontal = ttk.Scrollbar(viewport, orient="horizontal", command=canvas.xview)
        horizontal.pack(fill="x")
        canvas.configure(xscrollcommand=horizontal.set)
        toolbar = ttk.Frame(canvas)
        canvas.create_window((0, 0), window=toolbar, anchor="nw")
        self._plot_toolbar_canvas = canvas
        self._plot_toolbar_content = toolbar
        self._plot_controls = []
        for label, variable, values, width in (
            ("Plot type", self.plotTypeVar, (NA_PLOT, NV_PLOT, RADIUS_3D_PLOT, RADIUS_2D_PLOT, RADIUS_FIT_PLOT), 52),
            ("Method", self.plotMethodVar, ("All methods", METHOD_LABELS["legacy"], METHOD_LABELS["modern"]), 30),
            ("Series", self.plotStageVar, ("All series", "Prepared", "Selected"), 12),
            ("Y axis", self.plotScaleVar, ("Linear Y", "Log Y"), 10),
            ("Coordinate", self.plotXAxisVar, ("Log diameter", "Linear diameter", "Radius", "Diameter"), 16),
            ("Density units", self.plotDensityUnitsVar, ("Canonical mm", "Match display units"), 20)):
            group = ttk.Frame(toolbar)
            ttk.Label(group, text=label).pack(anchor="w")
            selector = ttk.Combobox(group, textvariable=variable, values=values, state="readonly", width=width)
            selector.pack(fill="x")
            selector.bind("<<ComboboxSelected>>", lambda event, field=label: self._graph_option_changed(field))
            self._plot_controls.append(group)
            if label == "Plot type":
                self.plotTypeSelector = selector
            elif label == "Method":
                self.plotMethodSelector = selector
            elif label == "Series":
                self.plotSeriesSelector = selector
            elif label == "Coordinate":
                self.plotCoordinateSelector = selector
        actions = ttk.Frame(toolbar)
        self._plot_controls.append(actions)
        self.panGraphButton = ttk.Button(actions, text="Pan", command=lambda: self.plotNavigation.pan())
        self.panGraphButton.pack(side="left")
        self.zoomGraphButton = ttk.Button(actions, text="Zoom", command=lambda: self.plotNavigation.zoom())
        self.zoomGraphButton.pack(side="left")
        self.resetGraphButton = ttk.Button(actions, text="Reset view", command=self._refresh_graph)
        self.resetGraphButton.pack(side="left")
        self.saveGraphButton = ttk.Button(actions, text="Save graph", command=self._save_graph)
        self.saveGraphButton.pack(side="left")
        self.signedGraphButton = ttk.Button(actions, text="Show signed values", command=self._show_signed_graph)
        self.signedGraphButton.pack(side="left")
        self.graphSettingsButton = ttk.Button(actions, text="Draft reconstruction settings", command=self._show_graph_settings)
        self.graphSettingsButton.pack(side="left")
        self.graphSettingsButton.pack_forget()
        self.signedGraphButton.pack_forget()
        self.graphInfoLabel = ttk.Label(toolbar, justify="left")
        self.graphInfoLabel.grid(row=1, column=0, columnspan=7, sticky="w")
        for column, group in enumerate(self._plot_controls):
            group.grid(row=0, column=column, sticky="sw", padx=3)
            pending = [group]
            while pending:
                widget = pending.pop()
                pending.extend(widget.winfo_children())
                widget.bind("<FocusIn>", lambda event, target=widget: self._reveal_control(target, canvas, toolbar), add="+")
        toolbar.bind("<Configure>", lambda event: (canvas.configure(scrollregion=canvas.bbox("all"), height=toolbar.winfo_reqheight()), self._queue_layout()))
        self.inverseGraphButton = ttk.Button(self._saved_actions,
            text="View 3D results", command=self._open_inverse_graph)
        self.inverseGraphButton.pack(side="left", padx=8)

    def _graph_option_changed(self, field):
        self._invalidate_pending_graph_history()
        if field == "Plot type":
            self.plotScaleVar.set("Linear Y" if self.plotTypeVar.get() == NV_PLOT else "Log Y")
        if field == "Density units":
            self._save_presentation()
            self._refresh_display_tables()
        self._refresh_graph()

    def _show_signed_graph(self):
        self.plotScaleVar.set("Linear Y")
        self._invalidate_pending_graph_history()
        self._refresh_graph()

    def _open_inverse_graph(self):
        self.plotTypeVar.set(NV_PLOT)
        self.plotScaleVar.set("Linear Y")
        self._invalidate_pending_graph_history()
        self.stageVar.set("Results")
        self.resultsNotebook.select(self._plot_frame)
        self._refresh_graph()

    def _invalidate_pending_graph_history(self):
        if self._history_loading:
            variables = (self.plotTypeVar, self.plotMethodVar, self.plotStageVar, self.plotScaleVar, self.plotXAxisVar, self.plotDensityUnitsVar)
            values = tuple(variable.get() for variable in variables)
            self._invalidate_history()
            if self._history_previous is not None:
                self._restore_view(self._history_previous)
            for variable, value in zip(variables, values):
                variable.set(value)

    def _show_graph_settings(self):
        self._set_setup_visible(True)
        self.modeVar.set(MODE_BINNED if self._mode_label(self.modeVar.get()) != MODE_COMPARE else MODE_COMPARE)
        self._method_expanded["modern"] = True
        self._advanced_modern_open = True
        self._settings_visibility()
        self._reveal_control(self.modernReconstructionCheck, self._setup_canvas, self.setupControls)

    def _graph_source(self):
        if self._selected_saved_run is not None:
            return self._saved_view_data
        if self._displayed_request is not None:
            return self._projection_views.get(self._displayed_request.request_id)
        return None

    def _refresh_graph(self):
        if self._graph_refreshing:
            return
        self._graph_refreshing = True
        try:
            data = self._graph_source()
            self._plot_data = data
            inverse_method = next((method for method in data["methods"] if method["method_id"] == "inverse_radius"), None) if data else None
            if inverse_method is not None:
                if self.plotTypeVar.get() not in (RADIUS_3D_PLOT, RADIUS_2D_PLOT, RADIUS_FIT_PLOT):
                    native = inverse_method["native"]
                    self.plotTypeVar.set(RADIUS_3D_PLOT if native and native["reconstruction"] else RADIUS_2D_PLOT)
                    self.plotXAxisVar.set("Radius")
                    self.plotScaleVar.set("Linear Y")
                self._render_radius_graph(data, inverse_method)
            elif self.plotTypeVar.get() == NV_PLOT:
                self._render_inverse_graph(data)
            elif data is not None:
                if self.plotTypeVar.get() in (RADIUS_3D_PLOT, RADIUS_2D_PLOT, RADIUS_FIT_PLOT):
                    self.plotTypeVar.set(NA_PLOT)
                self._plot_saved_rows(data=data)
            else:
                self._plotted_metadata = {}
                self._sync_graph_controls()
                if (self._current_view is not None and self._current_view[0] == "prepared"
                        and self._displayed_request is self._current_view[2]):
                    self._render_prepared(*self._current_view[1])
                    self._append_request_details(self._displayed_request)
                self.graphInfoLabel.configure(text="Prepare or select a completed run to inspect its distribution")
        finally:
            self._graph_refreshing = False

    def _render_radius_graph(self, data, method):
        self.plotAxes.clear()
        native = method["native"]
        self.plotMethodSelector.configure(state="disabled")
        self.plotCoordinateSelector.configure(values=("Radius", "Diameter"))
        self.plotSeriesSelector.configure(state="disabled")
        self.graphSettingsButton.pack_forget()
        self.signedGraphButton.pack_forget()
        if native is None:
            self._plotted_metadata = {}
            self.graphInfoLabel.configure(text="No measured 2D result is available for this run")
            self.plotCanvas.draw_idle()
            return
        kde = native["kde"]
        reconstruction = native["reconstruction"]
        graph = self.plotTypeVar.get()
        diameter = self.plotXAxisVar.get() in ("Diameter", "Linear diameter", "Log diameter")
        coordinate_factor = 2 if diameter else 1
        unit = self.displayUnitVar.get()
        axis_scale = unit_scale(unit)
        denominator_unit = self._density_unit()
        dimension = 3 if graph == RADIUS_3D_PLOT else 2
        density_factor = axis_scale / coordinate_factor * unit_scale(denominator_unit) ** dimension
        series = []
        if graph == RADIUS_2D_PLOT:
            series.append(("Measured 2D KDE", kde["grid_mm"], kde["intensity_per_mm2_per_mm"], "inverse_kde.csv"))
        elif reconstruction is not None and graph == RADIUS_FIT_PLOT:
            series.extend((("Measured 2D KDE on inverse grid", reconstruction["centers_mm"], reconstruction["observed_2d"], "inverse_grid.csv"),
                           ("Predicted 2D sections", reconstruction["centers_mm"], reconstruction["predicted_2d"], "inverse_grid.csv")))
        elif reconstruction is not None and graph == RADIUS_3D_PLOT:
            series.append(("Inferred 3D", reconstruction["centers_mm"], reconstruction["final_3d"], "inverse_grid.csv"))
        plotted = []
        log_y = self.plotScaleVar.get() == "Log Y"
        for label, coordinates, values, source in series:
            points = [{"row_ordinal": index, "coordinate": radius * coordinate_factor / axis_scale,
                       "density": value * density_factor if value is not None else None}
                      for index, (radius, value) in enumerate(zip(coordinates, values))]
            self.plotAxes.plot([point["coordinate"] for point in points],
                [float("nan") if point["density"] is None or (log_y and point["density"] <= 0) else point["density"] for point in points], label=label)
            plotted.append({"label": label, "source_table": source, "displayed_points": points})
        if series:
            maximum = max(series[0][1]) * coordinate_factor / axis_scale
            lower = kde["reliable_lower_mm"] * coordinate_factor / axis_scale
            upper = kde["reliable_upper_mm"]
            self.plotAxes.axvspan(0, lower, color="#888888", alpha=0.15)
            if upper is not None and upper * coordinate_factor / axis_scale < maximum:
                self.plotAxes.axvspan(upper * coordinate_factor / axis_scale, maximum, color="#888888", alpha=0.15)
        self.plotAxes.set_xscale("linear")
        self.plotAxes.set_yscale("log" if log_y and series else "linear")
        self.plotAxes.set_xlabel(f"{'Diameter' if diameter else 'Radius'} ({unit})")
        self.plotAxes.set_ylabel(f"Pores per {denominator_unit}^{dimension} per {unit} of {'diameter' if diameter else 'radius'}")
        self.plotAxes.set_title(graph, fontsize=10)
        if series:
            self.plotAxes.legend(fontsize=8)
        message = "Shaded: outside trusted range. 3D is an inference; small sections near detection limits affect abundance."
        if not series:
            message = "3D reconstruction unavailable; measured 2D remains available."
        self.graphInfoLabel.configure(text=message)
        self._plotted_metadata = {"run_id": data["run_id"], "project_id": data["project_id"], "sample_name": data["sample_name"],
            "plot_type": graph, "coordinate_convention": "diameter" if diameter else "radius", "display_units": self._display_units(),
            "series": plotted, "messages": [message], "caption": f"{data['sample_name'][:70]} | run {data['run_id'][:12]} | {graph}"}
        self.plotCanvas.draw_idle()

    def _sync_graph_controls(self, messages=()):
        inverse = self.plotTypeVar.get() == NV_PLOT
        self.plotMethodSelector.configure(state="readonly")
        self.plotCoordinateSelector.configure(values=("Log diameter", "Linear diameter"))
        self.plotSeriesSelector.configure(state="disabled" if inverse else "readonly")
        self.graphSettingsButton.pack_forget()
        self.signedGraphButton.pack_forget()
        if inverse and any("was not calculated" in message for message in messages):
            self.graphSettingsButton.pack(side="left")
        if inverse and self.plotScaleVar.get() == "Log Y":
            self.signedGraphButton.pack(side="left")

    def _render_inverse_graph(self, data):
        self.plotAxes.clear()
        self._nonpositive_plot_count = 0
        if data is None:
            self._sync_graph_controls()
            self.graphInfoLabel.configure(text="No computed reconstruction is selected")
            self._plotted_metadata = {}
            self.plotCanvas.draw_idle()
            return
        tables = data.get("tables")
        if self._selected_saved_run is not None:
            tables = {"distributions": self._distribution_rows}
        series, messages = reconstruction_series(data, tables)
        log_y = self.plotScaleVar.get() == "Log Y"
        log_x = self.plotXAxisVar.get() == "Log diameter"
        length_factor = 1 / unit_scale(self.displayUnitVar.get())
        density_factor = unit_scale(self._density_unit()) ** 3
        self._sync_graph_controls(messages)
        plotted = []
        all_omitted = {"invalid_diameter": 0, "unavailable": 0, "zero": 0, "negative": 0}
        for item in series:
            filter_method = self._plot_method_filter_to_id(self.plotMethodVar.get())
            if filter_method is not None and item["method_id"] != filter_method:
                continue
            points, omitted = visible_points(item["points"], log_x=log_x, log_y=log_y)
            for key, count in omitted.items():
                all_omitted[key] += count
            self.plotAxes.plot([point["diameter_mm"] * length_factor for point in points], [point["signed_nv_per_mm3"] * density_factor for point in points],
                               linestyle="none", marker="o" if item["method_id"] == "legacy" else "s", markersize=4,
                               label=item["title"])
            negatives = [point for point in points if point["signed_nv_per_mm3"] < 0]
            if negatives:
                self.plotAxes.plot([point["diameter_mm"] * length_factor for point in negatives], [point["signed_nv_per_mm3"] * density_factor for point in negatives],
                                   color="#bb2638", marker="x", linestyle="none", label=METHOD_LABELS[item["method_id"]] + " signed negative values")
            plotted.append({**item, "omitted": omitted, "displayed_points": [
                {"row_ordinal": point["row_ordinal"], "diameter": point["diameter_mm"] * length_factor,
                 "number_density": point["signed_nv_per_mm3"] * density_factor} for point in points]})
        if not log_y:
            self.plotAxes.axhline(0, color="#555555", linewidth=0.8, label="Zero")
        self.plotAxes.set_xscale("log" if log_x else "linear")
        if log_y:
            self.plotAxes.set_yscale("log")
            if not any(len(line.get_ydata()) for line in self.plotAxes.lines):
                self.plotAxes.set_ylim(1, 10)
        else:
            self.plotAxes.set_yscale("linear")
        coordinates = plotted[0]["coordinates"] if len(plotted) == 1 else "Diameter (mm): Original labels / Modern native upper-edge class representatives"
        self.plotAxes.set_xlabel(coordinates.replace("(mm)", f"({self.displayUnitVar.get()})"))
        self.plotAxes.set_ylabel(f"N_V ({self._density_unit()}^-3 per native class)")
        title = plotted[0]["title"] if len(plotted) == 1 else "Separate native inverse reconstructions"
        self.plotAxes.set_title(title, fontsize=10)
        if self.plotAxes.lines:
            self.plotAxes.legend(fontsize=8)
        info = messages + [f"Omitted: zero={all_omitted['zero']}, negative={all_omitted['negative']}, unavailable={all_omitted['unavailable']}, invalid diameter={all_omitted['invalid_diameter']}"]
        self.graphInfoLabel.configure(text=" | ".join(info))
        self._plotted_metadata = {"run_id": data["run_id"], "project_id": data["project_id"], "sample_name": data["sample_name"],
            "plot_type": NV_PLOT, "x_scale": self.plotAxes.get_xscale(), "y_scale": self.plotAxes.get_yscale(),
            "omitted": all_omitted, "series": plotted, "messages": messages,
            "display_units": self._display_units(), "native_coordinates": "diameter_mm; signed_nv_per_mm3",
            "caption": f"{data['sample_name'][:70]} | run {data['run_id'][:12]} | {title}"}
        self.plotCanvas.draw_idle()

    def _save_graph(self):
        if self._busy or self._history_loading:
            self.statusVar.set("Wait for the selected run to finish loading before saving its graph")
            return
        if not self._plotted_metadata.get("run_id"):
            self.statusVar.set("Select a completed run before saving a graph")
            return
        path = filedialog.asksaveasfilename(parent=self, title=f"Save graph for run {self._plotted_metadata['run_id'][:8]}",
            defaultextension=".png", filetypes=(("PNG", "*.png"), ("SVG", "*.svg")))
        if not path:
            return
        path = Path(path)
        try:
            if path.suffix.lower() not in (".png", ".svg"):
                raise ValueError("Graph output must be PNG or SVG")
            self._plotted_metadata["x_limits"] = list(self.plotAxes.get_xlim())
            self._plotted_metadata["y_limits"] = list(self.plotAxes.get_ylim())
            caption = self.figure.text(0.01, -0.025, self._plotted_metadata["caption"], fontsize=7)
            try:
                self.figure.savefig(path, dpi=180, bbox_inches="tight")
            finally:
                caption.remove()
            path.with_suffix(path.suffix + ".json").write_bytes(json_bytes(self._plotted_metadata))
            self.statusVar.set(f"Graph saved for run {self._plotted_metadata['run_id'][:8]}: {path.name}")
        except Exception as exc:
            self._show_failure("Save graph", exc)

    def _queue_layout(self, _event=None) -> None:
        if not self._closed and not self._layout_pending:
            self._layout_pending = True
            self._schedule_after(0, self._reflow_analysis_layout)

    def _toggle_setup(self) -> None:
        self._set_setup_visible(not self._setup_visible)

    def _set_setup_visible(self, visible: bool) -> None:
        self._setup_visible = visible
        if visible:
            self.setupBody.grid()
        else:
            self.setupBody.grid_remove()
        if visible and self.stageVar.get() != "Results":
            self._secondary_actions.grid()
        else:
            self._secondary_actions.grid_remove()
        self.setupToggleButton.configure(text="Hide setup" if visible else "Show setup")
        self._queue_layout()

    def _results_tab_changed(self, _event=None) -> None:
        if self.resultsNotebook.select() == str(self._plot_frame) and not self._plot_entered:
            self._plot_entered = True
            self._set_setup_visible(False)
        self._queue_layout()

    def _reflow_analysis_layout(self) -> None:
        self._layout_pending = False
        width = max(1, self._layout_root.winfo_width() - 24)
        for label in (self.statusLabel, self.resultProvenanceLabel, self.inputsSelectionLabel, self.outputIntentHelp):
            if int(label.cget("wraplength") or 0) != width:
                label.configure(wraplength=width)
        if int(self.stageGuideLabel.cget("wraplength") or 0) != width:
            self.stageGuideLabel.configure(wraplength=width)
        self._status_canvas.itemconfigure(self._status_window, width=width)
        line_height = tkfont.nametofont("TkDefaultFont").metrics("linespace")
        status_lines = 1 if self.stageVar.get() == "Results" else 2
        status_height = min(self.statusLabel.winfo_reqheight(), line_height * status_lines + 2)
        if int(self._status_canvas.cget("height")) != status_height:
            self._status_canvas.configure(height=status_height)
        self._status_canvas.configure(scrollregion=self._status_canvas.bbox("all"))
        if self.statusLabel.winfo_reqheight() > status_height and self._status_scroll.winfo_reqheight() <= status_height:
            self._status_scroll.grid(row=0, column=1, sticky="ns")
        else:
            self._status_scroll.grid_remove()
        selectors_width = self._stage_frame.grid_slaves(row=0, column=0)[0].winfo_reqwidth() if self._stage_frame.grid_slaves(row=0, column=0) else 0
        wrap = selectors_width + self._stage_actions.winfo_reqwidth() + 16 > width
        if wrap != self._stage_actions_wrapped:
            self._stage_actions_wrapped = wrap
            if wrap:
                self._stage_actions.grid_configure(row=1, column=0, columnspan=2, sticky="w")
            else:
                self._stage_actions.grid_configure(row=0, column=1, columnspan=1, sticky="e")
        selector_height = max(self.resultViewSelector.winfo_reqheight(), self.resultSaveGraphButton.winfo_reqheight())
        reserve = 240 + selector_height + self.resultProvenanceLabel.winfo_reqheight() + line_height + 15 + self.plotToolbar.winfo_reqheight()
        self._layout_root.rowconfigure(6, minsize=reserve)
        if self._setup_visible:
            fixed = (self._summary_frame.winfo_reqheight() + self._stage_frame.winfo_reqheight() + self._status_frame.winfo_reqheight()
                     + (self._secondary_actions.winfo_reqheight() if self._secondary_actions.winfo_ismapped() else 0) + 40)
            setup_overhead = max(0, self.setupBody.winfo_reqheight() - self._setup_canvas.winfo_reqheight())
            minimum = 4 if self.stageVar.get() == "Results" else 40
            height = max(minimum, min(230, self._layout_root.winfo_height() - reserve - fixed - setup_overhead))
            if height < self._setup_vertical.winfo_reqheight():
                self._setup_vertical.grid_remove()
            else:
                self._setup_vertical.grid()
            if int(self._setup_canvas.cget("height")) != height:
                self._setup_canvas.configure(height=height)
        self._refresh_summary_banner()
        for label in (self.perimeterHelp, self.detectionHelp, self.singleGroupHelp, *self._modern_feedback.values()):
            if int(label.cget("wraplength") or 0) != width:
                label.configure(wraplength=width)

    def _reveal_control(self, widget, canvas, content) -> None:
        left = widget.winfo_rootx() - content.winfo_rootx()
        top = widget.winfo_rooty() - content.winfo_rooty()
        if left < canvas.canvasx(0) or left + widget.winfo_width() > canvas.canvasx(canvas.winfo_width()):
            canvas.xview_moveto(max(0, left - 8) / max(1, content.winfo_width()))
        if top < canvas.canvasy(0) or top + widget.winfo_height() > canvas.canvasy(canvas.winfo_height()):
            canvas.yview_moveto(max(0, top - 8) / max(1, content.winfo_height()))

    def _save_current_setup(self) -> None:
        try:
            for key, (method, number) in self._committed_fields.items():
                mode = self._mode_label(self.modeVar.get())
                if self._field_applicable(key) and (mode == MODE_COMPARE or
                    method == ("inverse_radius" if mode == MODE_INVERSE_RADIUS else "modern" if mode == MODE_BINNED else "legacy")):
                    number.commit()
            if not self._mode_has_original(self.modeVar.get()) and self.modernClassModeVar.get() == "Custom classes":
                self.classEditor.commit()
            if not self._mode_has_binned(self.modeVar.get()) and self.selectionModeVar.get() == "manual":
                self.originalRangeEditor.commit()
            self._save_setup(self.modeVar.get(), None, None)
            self.statusVar.set("Setup saved; no calculation performed")
        except SampleAnalysisError as exc:
            self._show_failure("Save setup", exc)

    def _load_persisted_setup(self) -> None:
        try:
            setup = normalize_analysis_setup(self.project.analysis_setup)
        except SampleAnalysisError as exc:
            self.statusVar.set(f"{exc}; defaults displayed, saved setup retained")
            return
        if not setup:
            return
        mode = setup.get("mode")
        mode = self._mode_label(str(mode))
        if mode in (MODE_ORIGINAL, MODE_BINNED, MODE_INVERSE_RADIUS, MODE_COMPARE):
            self.modeVar.set(mode)
        legacy = setup.get("legacy", {}) if isinstance(setup.get("legacy"), dict) else {}
        modern = setup.get("modern", {}) if isinstance(setup.get("modern"), dict) else {}
        for key, variable in (("geometric_start_mm", self.modernGeometricStartVar),
                      ("geometric_bin_count", self.modernGeometricCountVar),
                      ("geometric_log10_step", self.modernGeometricStepVar)):
            if modern.get(key) is not None:
                variable.set(str(modern[key]))
        legacy = {key: value for key, value in legacy.items() if value is not None}
        if "minimum_diameter_px" in legacy:
            self.minimumDiameterVar.set(str(legacy["minimum_diameter_px"]))
        if "perimeter_profile" in legacy:
            self.perimeterProfileVar.set(_PERIMETER_ID_TO_LABEL.get(str(legacy["perimeter_profile"]), "R2025b"))
        if "selection_mode" in legacy:
            self.selectionModeVar.set(str(legacy["selection_mode"]))
        if "manual_ranges" in legacy and isinstance(legacy["manual_ranges"], (list, tuple)):
            pieces = []
            for item in legacy["manual_ranges"]:
                if isinstance(item, (list, tuple)) and len(item) == 3:
                    pieces.append(f"{item[0]}:{item[1]}:{item[2]}")
            self.manualRangesVar.set(";".join(pieces))
        if "volume_normalization_mode" in legacy:
            self.volumeModeVar.set(str(legacy["volume_normalization_mode"]))
        if "known_vesicularity_percent" in legacy and legacy["known_vesicularity_percent"] is not None:
            self.knownVesicularityVar.set(str(legacy["known_vesicularity_percent"]))
        if "shape_minimum_diameter_px" in legacy and legacy["shape_minimum_diameter_px"] is not None:
            self.shapeMinimumVar.set(str(legacy["shape_minimum_diameter_px"]))
        if "shape_statistics_mode" in legacy:
            self.shapeModeVar.set(str(legacy["shape_statistics_mode"]))
        if "size_lower_cutoff_mm" in legacy:
            self.sizeLowerCutoffVar.set(str(legacy["size_lower_cutoff_mm"]))
        if "size_upper_cutoff_mm" in legacy:
            self.sizeUpperCutoffVar.set(str(legacy["size_upper_cutoff_mm"]))

        if "min_detectable_mm" in modern and modern["min_detectable_mm"] is not None:
            self.modernMinDetectableVar.set(str(modern["min_detectable_mm"]))
        if "max_reliable_mm" in modern and modern["max_reliable_mm"] is not None:
            self.modernMaxReliableVar.set(str(modern["max_reliable_mm"]))
        if "transition_bins" in modern and isinstance(modern["transition_bins"], list):
            self.modernTransitionBinsVar.set(",".join(str(item) for item in modern["transition_bins"]))
        self.modernReconstructVar.set(bool(modern.get("enable_reconstruction", False)))
        self.modernUpperTailVar.set(modern.get("upper_tail_assumption") == UPPER_TAIL_ASSUMPTION)
        if modern.get("bin_edges_mm"):
            self.modernEdgesVar.set(",".join(str(value) for value in modern["bin_edges_mm"]))
        if modern.get("nesting_segments"):
            self.modernSegmentsVar.set(";".join(f"{group}:{start}:{stop}" for group, start, stop in modern["nesting_segments"]))
        self._source_keys = tuple(tuple(pair) for pair in setup.get("source_keys", legacy.get("source_keys", ())))
        drafts = setup.get("drafts", {})
        if isinstance(drafts, dict):
            for name, value in drafts.items():
                variable = getattr(self, name, None)
                if isinstance(variable, tk.Variable) and name != "statusVar" and isinstance(value, (str, bool)):
                    variable.set(value)
                profile = _PERIMETER_LABEL_TO_ID.get(self.perimeterProfileVar.get())
                if profile is not None:
                    self.perimeterProfileVar.set(_PERIMETER_ID_TO_LABEL[profile])
        if "modernClassModeVar" not in drafts:
            self.modernClassModeVar.set("Custom classes" if self.modernEdgesVar.get().strip() else "Generated classes")
        editor_drafts = setup.get("editor_drafts", {})
        if isinstance(editor_drafts, dict):
            for key, (_method, number) in self._committed_fields.items():
                raw = editor_drafts.get("numbers", {}).get(key)
                if isinstance(raw, str):
                    number.text.set(raw)
            for name, editor, target in (("classes", self.classEditor, "boundaries"),
                                         ("original", self.originalRangeEditor, "items"),
                                         ("modern", self.modernRangeEditor, "items")):
                values = editor_drafts.get(name)
                if isinstance(values, list):
                    if name == "classes" and all(isinstance(value, str) for value in values):
                        editor.boundaries = [tk.StringVar(editor, value=value) for value in values]
                    elif name != "classes" and all(isinstance(row, list) and len(row) == 3 and all(isinstance(value, str) for value in row) for row in values):
                        setattr(editor, target, [tuple(tk.StringVar(editor, value=value) for value in row) for row in values])
                    editor._draw()
        self.modeVar.set(self._mode_label(self.modeVar.get()))
        self.statusVar.set("Saved setup restored; no completed calculation restored")
        missing = set(setup.get("referenced_images", ())) - {image.image_id for image in self.project.images}
        if missing:
            self.statusVar.set("Saved input references changed; refresh/revalidate required")

    def _refresh_summary_banner(self) -> None:
        included_count = sum(image.analysis_included for image in self.project.images)
        self.includedSummary.configure(text=f"{included_count} included images | Binary masks")
        available = max(40, self._summary_frame.winfo_width() - self._method_header.winfo_reqwidth() - self._units_header.winfo_reqwidth() - 24)
        font = tkfont.nametofont("TkDefaultFont")
        name = self.project.sample_name
        while len(name) > 1 and font.measure("Sample: " + name) > available:
            name = name[:-2] + "." if name.endswith(".") else name[:-1] + "."
        text = "Sample: " + name
        if self.snapshotSummary.cget("text") != text:
            self.snapshotSummary.configure(text=text)

    @staticmethod
    def _mode_label(value: str) -> str:
        return _MODE_ALIASES.get(value, value)

    @classmethod
    def _mode_storage_value(cls, value: str) -> str:
        mode = cls._mode_label(value)
        return MODE_LEGACY_BINNED if mode == MODE_BINNED else mode

    @classmethod
    def _mode_has_original(cls, value: str) -> bool:
        return cls._mode_label(value) in (MODE_ORIGINAL, MODE_COMPARE)

    @classmethod
    def _mode_has_binned(cls, value: str) -> bool:
        return cls._mode_label(value) in (MODE_BINNED, MODE_COMPARE)

    @staticmethod
    def _plot_method_filter_to_id(value: str) -> Optional[str]:
        if value == "All methods":
            return None
        if value == METHOD_LABELS["legacy"]:
            return "legacy"
        if value == METHOD_LABELS["modern"]:
            return "modern"
        return None

    def _current_input_problem(self):
        included = [image for image in self.project.images if image.analysis_included]
        if not included:
            return "No accepted images are included for current analysis"
        for image in included:
            if image.accepted_snapshot is None:
                return f"{image.display_name}: accepted segmentation unavailable"
            if calibration_mm_per_px(image) is None:
                return f"{image.display_name}: current calibration unavailable"
        if self._mode_label(self.modeVar.get()) == MODE_INVERSE_RADIUS:
            groups = self._group_choices()
            if len(groups) > 1:
                return "Inverse Saltykov requires one resolution; return to preparation to choose one: " + "; ".join(groups.values())
        return None

    def _stage_changed(self, *_args) -> None:
        self._refresh_stage_controls()

    def _refresh_stage_controls(self) -> None:
        stage = self.stageVar.get()
        if stage not in ("Inputs", "Analysis", "Results"):
            stage = "Inputs"
            self.stageVar.set(stage)
        if stage != self._applied_stage:
            self.inputsStage.pack_forget()
            self.analysisStage.pack_forget()
            if stage == "Inputs":
                self.inputsStage.pack(fill="x", pady=(0, 6))
                self._set_setup_visible(True)
            elif stage == "Analysis":
                self.analysisStage.pack(fill="x", pady=(0, 6))
                self._set_setup_visible(True)
            else:
                self._set_setup_visible(False)
            self._applied_stage = stage

        problem = self._current_input_problem()
        locked = self._busy or self._history_loading or self._exporting
        if stage == "Inputs":
            self.stageGuideLabel.configure(text="Inputs: confirm included accepted snapshots, calibration, and readiness before analysis.")
            self.stagePrimaryButton.configure(text="Continue to analysis", width=21, command=lambda: self.stageVar.set("Analysis"),
                state="disabled" if problem or locked else "normal")
            self.stageBackButton.configure(text="Back to preparation", width=20, command=self._on_close)
            if problem and self.statusVar.get() in ("Ready", "Current inputs unavailable; saved history remains accessible"):
                self.statusVar.set(problem)
        elif stage == "Analysis":
            self.stageGuideLabel.configure(text="Analysis: choose method and output intent, then run once when ready.")
            self.stagePrimaryButton.configure(text="Run analysis", width=14, command=self._run_analysis,
                state="disabled" if locked else "normal")
            self.stageBackButton.configure(text="Back to inputs", width=15, command=lambda: self.stageVar.set("Inputs"))
        else:
            self.stageGuideLabel.configure(text="Results: inspect the selected run, then export results or adjust analysis.")
            self.stagePrimaryButton.configure(text="Export results", width=14, command=self._export_run,
                state="disabled" if locked else "normal")
            self.stageBackButton.configure(text="Adjust analysis", width=15, command=self._adjust_analysis)
        if stage == "Results":
            self.stageGuideLabel.grid_remove()
        else:
            self.stageGuideLabel.grid()
        self.stageBackButton.configure(state="disabled" if locked else "normal")
        self._refresh_input_stage_table()

    def _refresh_input_stage_table(self) -> None:
        if not hasattr(self, "inputsTable"):
            return
        unit = self.displayUnitVar.get()
        signature = (unit,) + tuple((image.image_id, image.display_name, image.analysis_included,
                           image.accepted_snapshot.snapshot_id if image.accepted_snapshot is not None else None,
                           image.draft_revision, calibration_mm_per_px(image)) for image in self.project.images)
        if signature == self._input_table_signature:
            return
        self._input_table_signature = signature
        previous_id = next((self._input_row_image_ids.get(row) for row in self.inputsTable.selection()), None) \
            if getattr(self, "_input_row_image_ids", None) else None
        self._input_row_image_ids = {}
        self.inputsTable.delete(*self.inputsTable.get_children())
        selected = None
        first_included = None
        for image in self.project.images:
            mm = calibration_mm_per_px(image)
            included = "Yes" if image.analysis_included else "No"
            accepted = "Yes" if image.accepted_snapshot is not None else "No"
            newer = image.accepted_snapshot is not None and image.draft_revision > image.accepted_snapshot.draft_revision
            calibration = f"{mm / unit_scale(unit):.8g} {unit}/px" if mm is not None else "missing"
            problems = []
            if image.analysis_included and image.accepted_snapshot is None:
                problems.append("accept mask")
            if image.analysis_included and mm is None:
                problems.append("set calibration")
            if newer:
                problems.append("newer unaccepted draft")
            status = ", ".join(problems) if problems else "ready"
            row_id = self.inputsTable.insert("", "end", values=(image.display_name, included, accepted, calibration, status))
            self._input_row_image_ids[row_id] = image.image_id
            if image.image_id == previous_id:
                selected = row_id
            if first_included is None and image.analysis_included:
                first_included = row_id
        selected = selected or first_included
        if selected is None and self.inputsTable.get_children():
            selected = self.inputsTable.get_children()[0]
        if selected is not None:
            self.inputsTable.selection_set(selected)
            self.inputsTable.focus(selected)
            self._select_input_stage_row()

    def _select_input_stage_row(self, _event=None) -> None:
        selected = self.inputsTable.selection()
        if not selected:
            self.inputsSelectionLabel.configure(text="Select an image to inspect readiness details.")
            return
        image_id = self._input_row_image_ids.get(selected[0])
        image = next((item for item in self.project.images if item.image_id == image_id), None)
        if image is None:
            self.inputsSelectionLabel.configure(text="Select an image to inspect readiness details.")
            return
        newer = image.accepted_snapshot is not None and image.draft_revision > image.accepted_snapshot.draft_revision
        accepted_id = image.accepted_snapshot.snapshot_id[:12] if image.accepted_snapshot is not None else "none"
        message = (
            f"{image.display_name}: included={'yes' if image.analysis_included else 'no'}, "
            f"accepted snapshot={accepted_id}, draft revision={image.draft_revision}. "
            + ("A newer unaccepted draft exists; analysis still uses the accepted snapshot until you accept replacement. " if newer else "")
            + "Use Back to preparation to inspect/accept masks or update calibration; no input is changed automatically."
        )
        self.inputsSelectionLabel.configure(text=message)

    def _output_intent_changed(self, *_args) -> None:
        if self._syncing_output_intent:
            return
        include_3d = self.outputIntentVar.get() == "Include 3D size distribution"
        if self._mode_has_binned(self.modeVar.get()):
            self.modernReconstructVar.set(include_3d)
        self._settings_visibility()

    def _parse_manual_ranges(self) -> tuple[tuple[str, float, float], ...]:
        raw = self.manualRangesVar.get().strip()
        if not raw:
            return ()
        result = []
        for token in raw.split(";"):
            part = token.strip()
            if not part:
                continue
            pieces = [value.strip() for value in part.split(":")]
            if len(pieces) != 3:
                raise SampleAnalysisError("manual ranges must be group:lower:upper entries separated by ';'")
            group_id, lower_text, upper_text = pieces
            result.append((group_id, float(lower_text), float(upper_text)))
        return tuple(result)

    def _parse_legacy_config(self) -> LegacyRunConfig:
        self._commit_method_inputs("legacy")
        minimum = float(self.minimumDiameterVar.get())
        known_text = self.knownVesicularityVar.get().strip()
        known = float(known_text) if known_text and self.volumeModeVar.get() == "known_vesicularity" else None
        shape_text = self.shapeMinimumVar.get().strip()
        shape_minimum = float(shape_text) if shape_text and self.shapeModeVar.get() == "updated_minimum" else minimum
        perimeter_label = self.perimeterProfileVar.get()
        perimeter_profile = _PERIMETER_LABEL_TO_ID.get(perimeter_label)
        if perimeter_profile is None:
            raise SampleAnalysisError(f"unsupported perimeter profile label: {perimeter_label}")

        lower_cutoff = float(self.sizeLowerCutoffVar.get())
        upper_cutoff = float(self.sizeUpperCutoffVar.get())

        return LegacyRunConfig(
            minimum_diameter_px=minimum,
            perimeter_profile=perimeter_profile,
            selection_mode=self.selectionModeVar.get(),
            manual_ranges=self._parse_manual_ranges() if self.selectionModeVar.get() == "manual" else (),
            volume_normalization_mode=self.volumeModeVar.get(),
            known_vesicularity_percent=known,
            size_lower_cutoff_mm=lower_cutoff,
            size_upper_cutoff_mm=upper_cutoff,
            shape_minimum_diameter_px=shape_minimum,
            shape_statistics_mode=self.shapeModeVar.get(),
            source_keys=self._source_keys,
        )

    def _parse_inverse_config(self) -> InverseRadiusConfig:
        self._commit_method_inputs("inverse_radius")
        minimum = self.inverseMinVar.get().strip()
        maximum = self.inverseMaxVar.get().strip()
        bandwidth = self.inverseBandwidthVar.get().strip()
        if not minimum:
            raise SampleAnalysisError("Enter the smallest reliably detectable pore diameter; zero must be explicit")
        if not self.inverseIndependentVar.get() or not self.inverseExposureVar.get() or not self.inverseSpheresVar.get():
            raise SampleAnalysisError("Confirm distinct fields, complete exposure, and spherical random thin sections")
        return InverseRadiusConfig(float(minimum), float(maximum) if maximum else None, "mm",
            self.inverseIndependentVar.get(), self.inverseExposureVar.get(), self.inverseSpheresVar.get(),
            float(bandwidth) if bandwidth else None)

    def _parse_modern_config(self) -> ModernRunConfig:
        self._commit_method_inputs("modern")
        if self.modernClassModeVar.get() == "Generated classes":
            count = float(self.modernGeometricCountVar.get())
            if not math.isfinite(count) or not count.is_integer() or count < 1:
                raise SampleAnalysisError("Generated class count must be a positive whole number")
        def parse(text, converter, field):
            try:
                return converter(text)
            except (ValueError, IndexError) as exc:
                raise SampleAnalysisError(f"{field}: {exc}") from exc

        min_text = self.modernMinDetectableVar.get().strip()
        max_text = self.modernMaxReliableVar.get().strip()
        transition_text = self.modernTransitionBinsVar.get().strip()
        if transition_text:
            transitions = tuple(int(part.strip()) for part in transition_text.split(",") if part.strip())
        else:
            transitions = ()
        groups = {calibration_mm_per_px(image) for image in self.project.images if image.analysis_included}
        return ModernRunConfig(
            bin_edges_mm=parse(self.modernEdgesVar.get(), lambda text: tuple(float(part) for part in text.split(",")), "Bin edges") if self.modernClassModeVar.get() == "Custom classes" else None,
            geometric_start_mm=float(self.modernGeometricStartVar.get()) if self.modernClassModeVar.get() == "Generated classes" and self.modernGeometricStartVar.get().strip() else None,
            geometric_bin_count=int(float(self.modernGeometricCountVar.get())) if self.modernClassModeVar.get() == "Generated classes" else 8,
            geometric_log10_step=float(self.modernGeometricStepVar.get()) if self.modernClassModeVar.get() == "Generated classes" else 0.1,
            min_detectable_mm=parse(min_text, float, "Minimum detectable diameter") if min_text else None,
            max_reliable_mm=parse(max_text, float, "Maximum reliable diameter") if max_text else None,
            transition_bins=transitions,
            enable_reconstruction=bool(self.modernReconstructVar.get()),
            nesting_segments=parse(self.modernSegmentsVar.get(), lambda text: tuple(
                (parts[0].strip(), int(parts[1]), int(parts[2]))
                for parts in (token.split(":") for token in text.split(";"))
            ), "Source-group segment plan") if len(groups) > 1 and self.modernSegmentsVar.get().strip() else (),
            upper_tail_assumption=UPPER_TAIL_ASSUMPTION if self.modernUpperTailVar.get() else None,
        )

    def _legacy_prepare_key(self, snapshot: ProjectAnalysisSnapshot, config: LegacyRunConfig) -> tuple:
        return (
            snapshot.project_id,
            tuple(sorted((item.image_id, item.snapshot_id, item.mm_per_px, item.processing_roi) for item in snapshot.images)),
            config.source_keys,
            float(config.minimum_diameter_px),
            str(config.perimeter_profile),
        )

    def _parse_and_snapshot(self):
        mode = self.modeVar.get()
        mode = self._mode_label(mode)
        if mode not in (MODE_ORIGINAL, MODE_BINNED, MODE_COMPARE):
            raise SampleAnalysisError("unsupported method preset")
        legacy_cfg = self._parse_legacy_config() if mode in (MODE_ORIGINAL, MODE_COMPARE) else None
        modern_cfg = self._parse_modern_config() if mode in (MODE_BINNED, MODE_COMPARE) else None
        snapshot = create_analysis_snapshot(self.project)
        self.snapshot = snapshot
        self._refresh_summary_banner()
        return mode, snapshot, legacy_cfg, modern_cfg

    def _save_setup(self, mode: str, legacy_cfg: Optional[LegacyRunConfig], modern_cfg: Optional[ModernRunConfig]) -> None:
        mode = SampleAnalysisWorkspace._mode_storage_value(mode)
        previous = normalize_analysis_setup(self.project.analysis_setup)
        payload = {
            "schema": 2,
            "mode": mode,
            "legacy": asdict(legacy_cfg) if legacy_cfg is not None else previous.get("legacy", {}),
            "modern": asdict(modern_cfg) if modern_cfg is not None else previous.get("modern", {}),
            "source_keys": list(getattr(self, "_source_keys", ())),
            "drafts": {name: variable.get() for name, variable in getattr(self, "_variables", {}).items()},
            "referenced_images": [image.image_id for image in self.snapshot.images] if getattr(self, "snapshot", None) is not None else previous.get("referenced_images", []),
        }
        for key in ("presentation", "editor_drafts"):
            if key in previous:
                payload[key] = previous[key]
        if hasattr(self, "_display_unit"):
            payload["presentation"] = {"length_unit": self._display_unit, "density_units": self.plotDensityUnitsVar.get()}
            payload["editor_drafts"] = {"numbers": {key: number.text.get() for key, (_method, number) in self._committed_fields.items()
                                                   if number.text.get() != number._rendered},
                                       "classes": [variable.get() for variable in self.classEditor.boundaries],
                                       "original": [[variable.get() for variable in row] for row in self.originalRangeEditor.items],
                                       "modern": [[variable.get() for variable in row] for row in self.modernRangeEditor.items]}
        validate_analysis_setup(payload)
        self.project.analysis_setup = payload
        if self._mark_unsaved is not None:
            self._mark_unsaved()

    def _schedule_after(self, delay_ms: int, callback) -> None:
        holder = {}

        def invoke() -> None:
            after_id = holder.get("id")
            if after_id is not None:
                self._owned_after_ids.discard(after_id)
            if not self._closed:
                callback()

        after_id = self.after(delay_ms, invoke)
        holder["id"] = after_id
        self._owned_after_ids.add(after_id)

    def _run_analysis(self) -> None:
        self._start_job("run")

    def _input_signature(self) -> tuple:
        owner_current = self._project_owner is None or (
            getattr(self._project_owner, "project", None) is self.project
            and getattr(self._project_owner, "projectSessionId", None) == self._project_session)
        return (self.project.project_id, self._project_session, owner_current, tuple(sorted(
            (image.image_id, image.accepted_snapshot.snapshot_id if image.accepted_snapshot else None,
             calibration_mm_per_px(image),
             image.source_revision, image.processing_roi)
            for image in self.project.images if image.analysis_included
        )))

    def _settings_signature(self) -> tuple:
        return tuple((name, variable.get()) for name, variable in self._variables.items() if name != "binGroupVar")

    def _settings_changed(self, *_args) -> None:
        if self._displayed_request is not None and self._view_settings_stale():
            self.statusVar.set("Settings changed - rerun required; previous result retained")
        self._refresh_result_provenance()
        if hasattr(self, "readinessLabel"):
            modern = self._mode_has_binned(self.modeVar.get())
            text = self._current_input_problem() or ("Enter the smallest reliably detectable diameter" if modern and not self.modernMinDetectableVar.get().strip()
                else "Enter the smallest reliably detectable pore diameter and confirm the sampling conditions" if self._mode_label(self.modeVar.get()) == MODE_INVERSE_RADIUS
                else "Ready for explicit Run analysis; class edits change scientific inputs, display units do not")
            self.readinessLabel.configure(text=text)

    def _manual_changed(self, *_args) -> None:
        if not self._setting_proposal:
            self.selectionModeVar.set("manual")

    def _watch_inputs(self) -> None:
        current_inputs = self._input_signature()
        operation_diagnostic = self.statusVar.get().startswith(("Discarded stale", "Cancelled", "Rendering failed",
            "legacy failed", "modern failed", "Validation failed", "Save setup failed")) and self._diagnostic_inputs == current_inputs
        if (not self._busy and not operation_diagnostic and self._displayed_request is not None
                and self._displayed_request.input_signature != current_inputs):
            self.statusVar.set("Inputs changed - rerun required; previous result retained")
        self._refresh_result_provenance()
        self._refresh_input_stage_table()
        if self.stageVar.get() == "Inputs":
            self._refresh_stage_controls()
        self._schedule_after(200, self._watch_inputs)

    def _method_settings_signature(self, method: str) -> tuple:
        return tuple((name, variable.get()) for name, variable in self._variables.items()
            if name not in ("modeVar", "binGroupVar") and (
                name.startswith("inverse") if method == "inverse_radius" else
                name.startswith("modern") if method == "modern" else not name.startswith(("modern", "inverse"))))

    def _view_settings_stale(self) -> bool:
        saved = dict(self._displayed_request.method_settings)
        methods = tuple(envelope.method for envelope in self._displayed_envelopes)
        if not methods:
            mode = self._mode_label(self._displayed_request.mode)
            methods = ("legacy", "modern") if mode == MODE_COMPARE else (
                "inverse_radius" if mode == MODE_INVERSE_RADIUS else "modern" if mode == MODE_BINNED else "legacy",)
        return any(saved[method] != self._method_settings_signature(method) for method in methods)

    def _refresh_result_provenance(self) -> None:
        if self._selected_saved_run is not None and self._saved_view_data is not None:
            data = self._saved_view_data
            captured = {(image["image_id"], image["snapshot_id"], image["mm_per_px"], tuple(image["processing_roi"])) for image in data["images"]}
            current = {(image.image_id, image.accepted_snapshot.snapshot_id if image.accepted_snapshot else None,
                        calibration_mm_per_px(image), image.processing_roi) for image in self.project.images if image.analysis_included}
            prefix = "Saved run" if self.project.analysis_runs and self._selected_saved_run.run_id == self.project.analysis_runs[-1].run_id else "Previous saved run"
            stale = " | Inputs changed - rerun required" if captured != current else ""
            if self._current_input_problem():
                stale += " | Current inputs unavailable"
            draft_changed = any(getattr(self, name).get() != value for name, value in data["draft_settings"].items()
                                if name in self._variables and name != "binGroupVar")
            if draft_changed:
                stale += " | Settings changed"
            self.resultProvenanceVar.set(prefix + stale + " | " + self._selected_saved_run.run_id[:8] + " | "
                + "; ".join(f"{METHOD_LABELS.get(method['method_id'], method['method_id'])}: {method['outcome']}" for method in data["methods"]))
            return
        request = self._displayed_request
        if request is None:
            return
        previous = self.resultViewVar.get() != "Current request"
        state = "Previous successful result" if previous else "Current request"
        if self._current_input_problem():
            state += " | Current inputs unavailable"
        if request.input_signature != self._input_signature():
            state += " | Inputs changed - rerun required"
        elif self._view_settings_stale():
            state += " | Settings changed - rerun required"
        self.resultProvenanceVar.set(f"{state} | {request.request_id[:8]} | "
            + "; ".join(f"{METHOD_LABELS.get(method, method)}: {status}" for method, status in self._displayed_outcomes))

    def _append_request_details(self, request: CapturedAnalysisRequest) -> None:
        saved = self._projection_views.get(request.request_id)
        self._append_details([f"Request ID: {request.request_id}", f"Session ID: {request.session_id}",
            f"Sample: {saved['sample_name'] if saved else self.project.sample_name}",
            f"Captured request: {request.mode} / {request.action}",
            "Methods: Original FOAMS 3D conversion uses the retained FOAMS 1.0.5 histogram/conversion pipeline. "
            "PyRo binned spherical analysis uses spherical_upper_edge_triangular_v1 with native upper-edge sphere representatives. "
            "Inverse Saltykov uses the adaptive radius KDE and spherical section operator as a separate method.",
            f"Legacy settings: {request.legacy_config!r}", f"Modern settings: {request.modern_config!r}",
            f"Captured editable settings: {request.draft_settings!r}", f"Project: {request.snapshot.project_id}"]
            + [f"{item.image_id} snapshot={item.snapshot_id} calibration={item.mm_per_px!r} mm/px "
               f"accepted_checksum={item.accepted_checksum_sha256}" for item in request.snapshot.images])

    def _update_result_choices(self) -> None:
        current_id = self._current_view[2].request_id if self._current_view is not None else None
        options = ["Current request"] + [label for label, envelope in self._successful_results.items()
                                         if envelope.request.request_id != current_id]
        self._saved_labels = {f"Saved #{index + 1} {run.completed_at_utc[:19]} | {self._mode_label(run.preset)} | "
            f"{','.join(run.outcomes)} | {run.run_id[:8]}": run for index, run in enumerate(self.project.analysis_runs)}
        options.extend(self._saved_labels)
        self.resultViewSelector.configure(values=options)

    def _present_result(self, kind, result, request, envelopes, previous=False) -> None:
        self._clear_supplement()
        self._selected_saved_run = None
        self._saved_view_data = None
        if not previous:
            self.resultViewVar.set("Current request")
        if kind == "compare":
            self._render_compare(result)
        elif kind == "legacy":
            self._render_legacy(result)
        elif kind == "modern":
            self._render_modern(result)
        elif kind == "inverse_radius":
            self._clear_distribution()
            self._set_results([MODE_INVERSE_RADIUS, "Inferred 3D sizes are model-based estimates."])
        elif kind == "failed":
            self._clear_distribution()
            self._set_results([request.mode, "Analysis failed; no numerical result for this request"])
            self._finish_plot()
        else:
            self._render_prepared(*result)
        if previous:
            self._append_details(["Previous successful result; not part of the current comparison"])
        self._append_request_details(request)
        self._displayed_request = request
        self._displayed_envelopes = envelopes
        self._displayed_outcomes = tuple((method, "success" if getattr(result, f"{method}_result") is not None else "failed")
                        for method in ("legacy", "modern")) if kind == "compare" else (
                        (("inverse_radius" if self._mode_label(request.mode) == MODE_INVERSE_RADIUS else "modern" if self._mode_label(request.mode) == MODE_BINNED else "legacy"), "failed") if kind == "failed" else
                        (kind, "prepared" if kind == "prepared" else "partial" if kind == "inverse_radius" and result.reconstruction is None else "success"),)
        self._selected_view_label = self.resultViewVar.get()
        self._refresh_result_provenance()
        self._preview_classes()
        data = self._projection_views.get(request.request_id)
        if data is not None:
            self._populate_saved_supplement(data, data["tables"])
        self._refresh_graph()

    def _select_result_view(self, _event=None) -> None:
        view = self._capture_view()
        selected_label = self.resultViewVar.get()
        self._invalidate_history()
        if self._busy or self._exporting:
            self.resultViewVar.set(getattr(self, "_selected_view_label", "Current request"))
            return
        try:
            if selected_label in self._saved_labels:
                self._load_saved_run(self._saved_labels[selected_label])
                self.stageVar.set("Results")
            elif selected_label == "Current request":
                if self._current_view is None:
                    self._clear_supplement()
                    self._clear_distribution()
                    self._set_results(["No completed current request"])
                    self._finish_plot()
                    self._selected_saved_run = self._saved_view_data = self._displayed_request = None
                    self._displayed_envelopes = ()
                    self._selected_view_label = selected_label
                    self.resultProvenanceVar.set("No completed current request")
                    return
                self._present_result(*self._current_view)
                self.statusVar.set("Showing current request " + self._current_view[2].request_id[:8])
                self.stageVar.set("Results")
            else:
                envelope = self._successful_results[selected_label]
                self._present_result(envelope.method, envelope.result, envelope.request, (envelope,), previous=True)
                self.statusVar.set("Showing previous result " + envelope.request.request_id[:8])
                self.stageVar.set("Results")
        except Exception as exc:
            self._restore_view(view)
            self._show_failure("Rendering", exc)
        finally:
            self._sync_operation_controls()

    def _invalidate_history(self):
        self._view_generation += 1
        self._history_loading = False
        self._history_request = None
        self._sync_operation_controls()

    def _sync_operation_controls(self):
        self.cancelButton.configure(state="normal" if self._busy or self._history_loading or self._exporting else "disabled")
        self.resultViewSelector.configure(state="disabled" if self._busy or self._exporting else "readonly")
        self._refresh_stage_controls()

    def _clear_supplement(self):
        self._table_run_id = None
        self._distribution_rows = []
        self._object_rows = []
        self._object_row_by_id = {}
        self._object_page = self._distribution_page = 0
        self.overviewText.configure(state="normal")
        self.overviewText.delete("1.0", "end")
        self.overviewText.configure(state="disabled")
        self.objectsTable.delete(*self.objectsTable.get_children())
        self.objectPageLabel.configure(text="No completed run population selected")
        self.tableGroupVar.set("All")
        self.tableFilters[1].configure(values=("All",))

    def _set_busy(self, busy: bool) -> None:
        self._busy = busy
        if busy:
            self._control_states = []
            pending = [self.setupControls, self.methodPresetSelector, self.displayUnitSelector,
                       self._stage_frame,
                       self.binGroupSelector, self.applyBinsButton, self.resultViewSelector]
            while pending:
                widget = pending.pop()
                pending.extend(widget.winfo_children())
                if isinstance(widget, (ttk.Entry, ttk.Combobox, ttk.Checkbutton, ttk.Button)):
                    self._control_states.append((widget, str(widget.cget("state"))))
                    widget.configure(state="disabled")
        else:
            for widget, state in self._control_states:
                widget.configure(state=state)
            self._control_states = []
        for button in (self.runButton, self.suggestButton, self.prepareButton, self.previewButton, self.shapeUpdateButton,
                   self.saveSetupButton, self.useRunSettingsButton, self.exportRunButton, self.stagePrimaryButton, self.stageBackButton):
            button.configure(state="disabled" if busy else "normal")
        self._sync_operation_controls()
        self._refresh_stage_controls()

    def _cancel_job(self) -> None:
        if self._history_loading and self._history_previous is not None:
            self._restore_view(self._history_previous)
        self._invalidate_history()
        self._export_cancel.set()
        self._active_generation += 1
        self._active_request = None
        self._set_busy(False)
        self.statusVar.set("Cancelled; previous result retained")
        self._diagnostic_inputs = self._input_signature()

    def _open_measurements(self) -> None:
        from .stereology import StereologyWindow
        try:
            snapshot = create_analysis_snapshot(self.project)
        except ValueError as exc:
            self._show_failure("Measurements", exc)
            return
        StereologyWindow(self, images=snapshot.working_images, labels=snapshot.labels, scales=snapshot.scales)

    def _update_shape_minimum(self) -> None:
        if not self._busy:
            if not self._mode_has_original(self.modeVar.get()):
                self._show_failure("Shape update", ValueError("Shape minimum updates require the Original method"))
                return
            self.shapeModeVar.set("updated_minimum")
            self._start_job("run")

    def _start_job(self, action: str) -> None:
        if self._busy or self._exporting:
            return
        if self._history_loading:
            if self._history_previous is not None:
                self._restore_view(self._history_previous)
        self._invalidate_history()
        try:
            if not self._input_signature()[2]:
                raise SampleAnalysisError("Project session changed; reopen analysis from the current project")
            mode = self._mode_storage_value(self.modeVar.get())
            if action == "suggest" and not self._mode_has_original(mode):
                raise ValueError("Suggest cutoffs requires the Original method")
            snapshot = create_analysis_snapshot(self.project)
            self.snapshot = snapshot
            legacy_cfg = modern_cfg = inverse_cfg = None
            legacy_error = modern_error = None
            if mode == MODE_INVERSE_RADIUS:
                problem = self._current_input_problem()
                if problem:
                    raise SampleAnalysisError(problem)
                if action != "run":
                    raise SampleAnalysisError("Use Run analysis for inverse Saltykov")
                inverse_cfg = self._parse_inverse_config()
            if self._mode_has_original(mode):
                try:
                    if action in ("prepare", "suggest"):
                        legacy_cfg = LegacyRunConfig(minimum_diameter_px=float(self.minimumDiameterVar.get()),
                            perimeter_profile=_PERIMETER_LABEL_TO_ID[self.perimeterProfileVar.get()], source_keys=self._source_keys)
                    else:
                        legacy_cfg = self._parse_legacy_config()
                    _, _, assignments = build_legacy_group_inputs(snapshot, self._source_keys)
                    mapping = dict(self._source_keys)
                    mapping.update((item.image_id, item.source_key) for item in assignments)
                    self._source_keys = tuple(sorted(mapping.items()))
                    legacy_cfg = replace(legacy_cfg, source_keys=self._source_keys)
                except Exception as exc:
                    legacy_error = exc
            if self._mode_has_binned(mode) and action != "suggest":
                self._modern_validation()
                try:
                    if action == "run":
                        scales = {calibration_mm_per_px(image) for image in self.project.images if image.analysis_included and calibration_mm_per_px(image) is not None}
                        if len(scales) > 1 and not self.modernSegmentsVar.get().strip():
                            raise SampleAnalysisError("Source-group plan: Review image ranges before running PyRo binned spherical analysis")
                    modern_cfg = self._parse_modern_config()
                except Exception as exc:
                    modern_error = exc
                    self._modern_validation(exc)
            if action != "run" and self._mode_label(mode) != MODE_COMPARE and (legacy_error or modern_error):
                raise legacy_error or modern_error
            if action == "suggest" and legacy_cfg is None:
                raise SampleAnalysisError("Select Original or Compare before suggesting legacy cutoffs")
            self._save_setup(mode, legacy_cfg if action not in ("prepare", "suggest") else None, modern_cfg)
        except Exception as exc:
            self._show_failure("Validation", exc)
            return

        self._job_generation = max(self._job_generation, self._active_generation) + 1
        generation = self._job_generation
        self._active_generation = generation
        request = dict(action=action, mode=mode, inputs=self._input_signature(), settings=self._settings_signature(),
                       snapshot=snapshot, legacy=legacy_cfg, modern=modern_cfg)
        request["captured"] = CapturedAnalysisRequest(uuid.uuid4().hex, self._project_session or self._workspace_session,
            mode, action, snapshot, request["inputs"], request["settings"],
            tuple((method, self._method_settings_signature(method)) for method in ("legacy", "modern", "inverse_radius")),
            legacy_cfg, modern_cfg, inverse_cfg)
        self._active_request = request
        self._set_busy(True)
        self.statusVar.set(f"{action.capitalize()}: {self._mode_label(mode)}...")
        key = self._legacy_prepare_key(snapshot, legacy_cfg) if legacy_cfg is not None else None
        cached = self._legacy_prepare_cache.get(key)
        sample_name = self.project.sample_name
        source_arrays = tuple((image.image_id, image.source_image) for image in self.project.images)

        def worker() -> None:
            payload = dict(legacy=None, modern=None, inverse_radius=None, inverse_radius_error=None, legacy_error=legacy_error, modern_error=modern_error,
                           legacy_prepared=None, modern_prepared=None, suggestion=None, key=key)
            try:
                if legacy_cfg is not None:
                    try:
                        context = cached or prepare_legacy_analysis(snapshot, legacy_cfg)
                        payload["legacy_prepared"] = context
                        if action == "suggest":
                            groups = tuple(Foams105CutoffGroupInput(group.group_id, group.scale_px_per_mm,
                                group.normalization_result.na_per_mm2) for group in context.prepared.groups
                                if group.normalization_result is not None)
                            payload["suggestion"] = suggest_foams105_cutoffs(
                                context.prepared.label_preparation_result.bin_labels_mm, groups)
                        elif action != "prepare":
                            payload["legacy"] = analyze_legacy_prepared(context, legacy_cfg)
                    except Exception as exc:
                        payload["legacy_error"] = exc
                if modern_cfg is not None:
                    try:
                        prepared = prepare_modern_analysis(snapshot, modern_cfg)
                        payload["modern_prepared"] = prepared
                        if action != "prepare":
                            payload["modern"] = analyze_modern_prepared(snapshot, prepared, modern_cfg)
                    except Exception as exc:
                        payload["modern_error"] = exc
                if inverse_cfg is not None:
                    try:
                        payload["inverse_radius"] = analyze_inverse_radius(snapshot, inverse_cfg)
                    except Exception as exc:
                        payload["inverse_radius_error"] = exc
                if action == "run":
                    try:
                        payload["run_projection"] = create_run_projection(request["captured"], payload, sample_name, source_arrays)
                        payload["run_data"] = payload["run_projection"].record.data()
                    except Exception as exc:
                        payload["projection_error"] = exc
                self._result_queue.put((generation, payload, None, snapshot))
            except Exception as exc:
                self._result_queue.put((generation, None, exc, snapshot))

        self._worker = threading.Thread(target=worker, daemon=True)
        self._worker.start()
        self._schedule_after(30, self._poll_results)

    def _poll_results(self) -> None:
        if self._closed or not self._busy:
            return
        try:
            generation, result, error, snapshot = self._result_queue.get_nowait()
        except queue.Empty:
            self._schedule_after(30, self._poll_results)
            return

        if generation != self._active_generation:
            if self._busy:
                self._schedule_after(30, self._poll_results)
            return

        request = self._active_request
        self._set_busy(False)
        if request is None or request["inputs"] != self._input_signature() or request["settings"] != self._settings_signature():
            self.statusVar.set("Discarded stale completion; refresh and rerun required")
            self._diagnostic_inputs = self._input_signature()
            return
        if error is not None:
            self._show_failure(request["mode"], error)
            return

        projection = result.get("run_projection")
        if projection is not None:
            append_run(self.project, projection)
            self._projection_views[projection.record.run_id] = result["run_data"]
            self._update_result_choices()
            if self._mark_unsaved is not None:
                self._mark_unsaved()
        if result.get("projection_error") is not None:
            self._show_failure("Run projection", result["projection_error"])

        previous_view = self._capture_view()
        try:
            captured = request["captured"]
            envelopes = tuple(MethodResultEnvelope(method, captured, result[method])
                              for method in ("legacy", "modern", "inverse_radius") if result[method] is not None)
            new_view = None
            context = result["legacy_prepared"]
            if context is not None:
                self._legacy_prepare_cache[result["key"]] = context
                self._prepared_legacy = context
            self._prepared_modern = result["modern_prepared"]
            if request["action"] in ("prepare", "suggest"):
                new_view = ("prepared", (context, self._prepared_modern), captured, ())
                self._present_result(*new_view)
                suggestion = result["suggestion"]
                if suggestion is not None:
                    self._setting_proposal = True
                    self.manualRangesVar.set(";".join(f"{item.group_id}:{item.lower_label_mm!r}:{item.upper_label_mm!r}"
                        for item in suggestion.suggested_ranges))
                    self._setting_proposal = False
                    self.selectionModeVar.set("manual")
                self.stageVar.set("Analysis")
                self.statusVar.set("Prepared distributions ready; review image ranges before Run analysis"
                    if suggestion is None else "Suggested ranges ready for review (Manual)")
            elif self._mode_label(request["mode"]) == MODE_COMPARE:
                comparison = CompareRunResult(result["legacy"], result["legacy_error"], result["modern"], result["modern_error"])
                new_view = ("compare", comparison, captured, envelopes)
                self._present_result(*new_view)
                self.statusVar.set("Compare partial failure" if result["legacy_error"] or result["modern_error"] else "Compare run complete")
            elif result["legacy"] is not None:
                new_view = ("legacy", result["legacy"], captured, envelopes)
                self._present_result(*new_view)
                self.statusVar.set("Original run complete")
            elif result["modern"] is not None:
                new_view = ("modern", result["modern"], captured, envelopes)
                self._present_result(*new_view)
                self.statusVar.set("Modern run complete")
            elif result["inverse_radius"] is not None:
                new_view = ("inverse_radius", result["inverse_radius"], captured, envelopes)
                self._present_result(*new_view)
                self.statusVar.set("Inverse Saltykov complete" if result["inverse_radius"].reconstruction is not None
                                   else f"Inverse reconstruction failed; measured 2D result retained: {result['inverse_radius'].reconstruction_error}")
            elif result["modern_prepared"] is not None or context is not None:
                if self._last_completed_snapshot is None:
                    new_view = ("prepared", (context, result["modern_prepared"]), captured, ())
                    self._present_result(*new_view)
            if new_view is None and projection is not None:
                new_view = ("failed", None, captured, ())
                self._present_result(*new_view)
            if new_view is not None:
                self._current_view = new_view
                self.resultViewVar.set("Current request")
                for envelope in envelopes:
                    if envelope.method == "inverse_radius" and envelope.result.reconstruction is None:
                        continue
                    label = f"Previous successful result: {envelope.method} / {captured.request_id[:12]}"
                    self._successful_results[label] = envelope
                self._update_result_choices()
                self._refresh_result_provenance()
                if projection is not None:
                    data = result["run_data"]
                    self._populate_saved_supplement(data, data["tables"])
                if projection is not None and result["inverse_radius"] is not None:
                    self.plotTypeVar.set(RADIUS_3D_PLOT if result["inverse_radius"].reconstruction is not None else RADIUS_2D_PLOT)
                    self.plotXAxisVar.set("Radius")
                    self.plotScaleVar.set("Linear Y")
                    self.resultsNotebook.select(self._plot_frame)
                    self.stageVar.set("Results")
                    self._refresh_graph()
                elif projection is not None and (result["legacy"] is not None or result["modern"] is not None):
                    modern_reconstruction = result["modern"] is not None and result["modern"].reconstruction_result is not None
                    include_3d = self.outputIntentVar.get() == "Include 3D size distribution"
                    open_inverse = include_3d and (result["legacy"] is not None or modern_reconstruction)
                    self.plotTypeVar.set(NV_PLOT if open_inverse else NA_PLOT)
                    self.plotScaleVar.set("Linear Y" if open_inverse else "Log Y")
                    self.resultsNotebook.select(self._plot_frame)
                    self.stageVar.set("Results")
                    self._refresh_graph()
                    if include_3d and not open_inverse:
                        self.statusVar.set(self.statusVar.get() + " | Requested 3D unavailable; showing 2D")
                if self._mode_label(request["mode"]) == MODE_COMPARE and request["action"] not in ("prepare", "suggest"):
                    self._latest_compare = comparison
                if result["legacy"] is not None:
                    self._latest_legacy = result["legacy"]
                if result["modern"] is not None:
                    self._latest_modern = result["modern"]
            if result["legacy"] is not None or result["modern"] is not None or result["inverse_radius"] is not None:
                self._last_completed_snapshot = snapshot
                self._completed_inputs = request["inputs"]
                self._completed_signature = request["settings"]
                self._completed_request = request
            for method in ("legacy", "modern", "inverse_radius"):
                if result[f"{method}_error"] is not None:
                    self._show_failure(method, result[f"{method}_error"])
            if result.get("projection_error") is not None:
                self._show_failure("Run projection", result["projection_error"])
            self._refresh_summary_banner()
        except Exception as exc:
            self._restore_view(previous_view)
            if projection is not None:
                self.project.analysis_presentation_errors.setdefault(projection.record.run_id, []).append(
                    error_diagnostic("presentation", exc, "rendering"))
            self._show_failure("Rendering", exc)

    def _suggest_cutoffs(self) -> None:
        self._start_job("suggest")

    def _load_saved_run(self, record):
        self._history_previous = self._capture_view()
        generation = self._view_generation
        if not self._input_signature()[2]:
            raise ValueError("Project session changed; reopen Results / history from the current project")
        request = (generation, self.resultViewVar.get(), record.run_id, self.project, self.project.project_id, self._project_session)
        self._history_request = request
        self._history_loading = True
        self._sync_operation_controls()
        self.statusVar.set(f"Loading saved run {record.run_id[:8]}")

        def worker():
            try:
                self._history_queue.put((request, record, record.data(), run_tables(record), None))
            except Exception as exc:
                self._history_queue.put((request, record, None, None, exc))
        threading.Thread(target=worker, daemon=True).start()
        self._schedule_after(20, self._poll_history)

    def _poll_history(self):
        if not self._history_loading:
            return
        try:
            request, record, data, tables, error = self._history_queue.get_nowait()
        except queue.Empty:
            self._schedule_after(20, self._poll_history)
            return
        generation, label, run_id, project, project_id, session = request
        if (generation != self._view_generation or request is not self._history_request
                or label != self.resultViewVar.get() or run_id != record.run_id
                or project is not self.project or project_id != self.project.project_id
                or session != self._project_session or not self._input_signature()[2]):
            if request is self._history_request:
                self._invalidate_history()
                if self._history_previous is not None:
                    self._restore_view(self._history_previous)
                self.statusVar.set("Discarded incompatible history completion")
                return
            self._schedule_after(20, self._poll_history)
            return
        self._history_loading = False
        self._history_request = None
        self._sync_operation_controls()
        if error is not None:
            self._restore_view(self._history_previous)
            self._show_failure("History load", error)
            return
        previous = self._history_previous
        try:
            self._clear_distribution()
            details = {key: value for key, value in data.items() if key not in ("tables", "methods")}
            details["display_table_projection"] = {"schema": TABLE_PROJECTION_SCHEMA_VERSION, "source_run_schema": record.schema,
                "basis": "retained native projections; no scientific recomputation"}
            details["methods"] = [{key: value for key, value in method.items() if key != "native"} for method in data["methods"]]
            self._set_results([json.dumps(details, ensure_ascii=False, indent=2)])
            self._populate_saved_supplement(data, tables)
            self._selected_saved_run = record
            self._saved_view_data = data
            self._displayed_request = None
            self._displayed_envelopes = ()
            self.resultViewVar.set(label)
            self._selected_view_label = label
            self._filter_saved_tables()
            self._refresh_graph()
            self._refresh_result_provenance()
            self.statusVar.set(f"Saved run {record.run_id[:8]} loaded; no science rerun")
        except Exception as exc:
            self._restore_view(previous)
            self._show_failure("History rendering", exc)

    def _populate_saved_supplement(self, data, tables):
        self._table_run_id = data["run_id"]
        self.overviewText.configure(state="normal")
        self.overviewText.delete("1.0", "end")
        lines = [data["sample_name"], data["completed_at_utc"], f"{len(data['images'])} captured images",
             f"Table projection {TABLE_PROJECTION_SCHEMA_VERSION}; captured record schema {data['schema']}", ""]
        for method in data["methods"]:
            lines.append(f"{method['method_id']}: {method['outcome']}")
            if method["native"] is not None:
                native = method["native"]
                if method["method_id"] == "inverse_radius":
                    kde = native["kde"]
                    lines.extend([f"Sampled area: {kde['sampled_area_mm2']} mm^2; observed: {kde['observed_count']}; retained: {kde['retained_count']}",
                        f"Trusted radius: {kde['reliable_lower_mm']} to {kde['reliable_upper_mm']} mm; radius bandwidth: {kde['base_bandwidth_mm']} mm",
                        f"Calibration: {data['images'][0]['mm_per_px']} mm/px", *kde["diagnostics"]])
                    reconstruction = native["reconstruction"]
                    if reconstruction is not None:
                        lines.extend([f"Supported parent radius: {reconstruction['supported_first_center_mm']} to {reconstruction['supported_last_center_mm']} mm",
                            f"Solve: {reconstruction['solve']['branch']}; forward relative RMS: {reconstruction['solve']['rms_relative_residual']}",
                            f"Supported 3D abundance: {reconstruction['integrated_3d_abundance_per_mm3']} pores/mm^3", *reconstruction["diagnostics"]])
                else:
                    lines.append(f"Groups: {len(native['groups'])}; measured objects: {len(native['objects'])}")
                if method["method_id"] == "legacy":
                    lines.append(f"Raw selected objects: {native['raw_selection']['selected_count']}")
                elif method["method_id"] == "modern":
                    lines.append(f"Selected bin counts: {native['selected']['counts']}")
            lines.extend(f"{diagnostic['stage']}: {diagnostic['message']}" for diagnostic in method["diagnostics"])
        lines.extend(["", "Native summaries:"])
        for diagnostic in self.project.analysis_presentation_errors.get(data["run_id"], ()):
            lines.append(f"Presentation error: {diagnostic['message']}")
        for row in tables["summary_metrics"][:100]:
            value = row["value"] if row["availability"] == "available" else "unavailable: " + row["reason"]
            lines.append(f"{row['method_id']} {row['metric_id']}: {value} {row['unit']}")
        self.overviewText.insert("1.0", "\n".join(lines))
        self.overviewText.configure(state="disabled")
        self._distribution_rows = tables["distributions"]
        self._object_rows = tables["objects"]
        self._object_page = self._distribution_page = 0
        self.tableFilters[1].configure(values=("All", *sorted({row["group_id"] for row in tables["groups"]})))
        self._page_objects(0)

    @staticmethod
    def _display_cell(value):
        if value is None:
            return ""
        if isinstance(value, dict):
            return "unavailable: " + value.get("reason", "")
        return value

    def _filter_saved_tables(self):
        if self._table_run_id is None:
            return
        self._clear_distribution()
        filtered = [row for row in self._distribution_rows if
                    (self.tableMethodVar.get() == "All" or row["method_id"] == self.tableMethodVar.get()) and
                    (self.tableGroupVar.get() == "All" or row["group_id"] == self.tableGroupVar.get()) and
                    (self.tableStageVar.get() == "All" or row["stage"] == self.tableStageVar.get())]
        start = self._distribution_page * 250
        for row in filtered[start:start + 250]:
            method = METHOD_LABELS.get(row["method_id"], row["method_id"])
            lower = row["label_mm"] if row["label_mm"] is not None else row["lower_mm"]
            upper = row["label_mm"] if row["label_mm"] is not None else row["upper_mm"]
            self._add_row(method + " " + row["stage"], row["group_id"], row["bin_index"], lower, upper,
                self._display_cell(row["count"]), self._display_cell(row["area_mm2"]), self._display_cell(row["na_per_mm2"]),
                self._display_cell(row["signed_nv_per_mm3"]), self._display_cell(row["volume_fraction"]),
                kind=row["method_id"] if row["stage"] == "prepared" else "selected")
        self._plot_saved_rows()

    def _plot_saved_rows(self, data=None):
        data = data or self._graph_source()
        if self.plotTypeVar.get() == NV_PLOT:
            self._render_inverse_graph(data)
            return
        self.plotSeriesSelector.configure(state="readonly")
        self.plotMethodSelector.configure(state="readonly")
        self.plotCoordinateSelector.configure(values=("Log diameter", "Linear diameter"))
        self.graphSettingsButton.pack_forget()
        self.signedGraphButton.pack_forget()
        self.plotAxes.clear()
        self._nonpositive_plot_count = 0
        series = {}
        source_rows = self._distribution_rows if self._selected_saved_run is not None or data is None else data["tables"]["distributions"]
        plotted_rows = []
        for row in source_rows:
            filter_method = self._plot_method_filter_to_id(self.plotMethodVar.get())
            if filter_method is not None and row["method_id"] != filter_method:
                continue
            if self.plotStageVar.get() != "All series" and row["stage"] != self.plotStageVar.get().lower():
                continue
            plotted_rows.append(row)
            key = (row["method_id"], row["group_id"], row["stage"])
            diameter = row["plot_diameter_mm"]
            value = row["na_per_mm2"]
            if isinstance(value, (int, float)):
                series.setdefault(key, []).append((diameter, value))
            else:
                self._nonpositive_plot_count += 1
        for key, pairs in series.items():
            name = METHOD_LABELS[key[0]] + " " + " ".join(key[1:])
            self._plot_values(name, tuple(pair[0] for pair in pairs), tuple(pair[1] for pair in pairs))
        self._finish_plot()
        messages = []
        if data is not None:
            messages = [f"{METHOD_LABELS.get(method['method_id'], method['method_id'])} failed: {item['message']}"
                        for method in data["methods"] if method["outcome"] == "failed" for item in method["diagnostics"]]
            methods = "/".join(METHOD_LABELS[method] for method in sorted({row["method_id"] for row in plotted_rows}))
            self._plotted_metadata = {"run_id": data["run_id"], "project_id": data["project_id"], "sample_name": data["sample_name"],
                "plot_type": NA_PLOT, "x_scale": self.plotAxes.get_xscale(), "y_scale": self.plotAxes.get_yscale(),
                "display_units": self._display_units(), "native_coordinates": "rows retain explicitly named canonical mm columns",
                "omitted_nonpositive_or_unavailable": self._nonpositive_plot_count, "rows": plotted_rows,
                "messages": messages, "caption": f"{data['sample_name'][:70]} | run {data['run_id'][:12]} | {methods} native 2D number density"}
        self.graphInfoLabel.configure(text=" | ".join(messages + [f"Selected-scale omissions: {self._nonpositive_plot_count}; N_A in {self._density_unit()}^-2"]))

    def _page_distributions(self, offset):
        self._distribution_page = max(0, min(max(0, (len(self._distribution_rows) - 1) // 250), self._distribution_page + offset))
        self._filter_saved_tables()

    def _page_objects(self, offset):
        self._object_page = max(0, min(max(0, (len(self._object_rows) - 1) // 250), self._object_page + offset))
        self.objectsTable.delete(*self.objectsTable.get_children())
        self._object_row_by_id = {}
        for row in self._object_rows[self._object_page * 250:(self._object_page + 1) * 250]:
            row_id = self.objectsTable.insert("", "end", values=tuple(self._display_cell(value) for value in (
                row["method_id"], row["image_id"], row["object_id"], self._scaled_cell(row.get("equivalent_diameter_mm", row.get("eq_diam_units")), 1 / unit_scale(self.displayUnitVar.get())),
                self._scaled_cell(row.get("area_mm2", row.get("area_units2")), 1 / unit_scale(self.displayUnitVar.get()) ** 2), row.get("selected"), row.get("shape_population"))))
            self._object_row_by_id[row_id] = row
        self.objectPageLabel.configure(text=f"Page {self._object_page + 1} | {len(self._object_rows)} native objects")

    def _inspect_object(self, _event=None):
        selected = self.objectsTable.selection()
        if selected:
            row = self._object_row_by_id.get(selected[0])
            if row is not None:
                self._append_details([json.dumps(row, ensure_ascii=False, indent=2)])

    def _inspect_shape_statistics(self):
        data = self._saved_view_data or self._projection_views.get(self._table_run_id)
        if data is not None:
            values = {method["method_id"]: method["native"].get("shape_statistics", {"availability": "unavailable", "reason": "not supplied by this method"})
                      for method in data["methods"] if method["native"] is not None}
            self._append_details([json.dumps(values, ensure_ascii=False, indent=2)])
            self.resultsNotebook.select(self.resultsText.master)

    def _sort_object_page(self, column):
        rows = list(self.objectsTable.get_children())
        def key(row_id):
            value = self.objectsTable.set(row_id, column)
            try:
                return (0, float(value))
            except ValueError:
                return (1, value)
        for index, row_id in enumerate(sorted(rows, key=key)):
            self.objectsTable.move(row_id, "", index)

    def _adjust_analysis(self):
        if self._busy or self._history_loading or self._exporting:
            return
        if self._selected_saved_run is not None or self.resultViewVar.get() != "Current request":
            if not self._use_run_settings():
                return
        else:
            self.statusVar.set("Adjusting current request; editable draft retained")
        self.stageVar.set("Analysis")

    def _use_run_settings(self):
        data = self._saved_view_data
        if data is None and self._displayed_request is not None:
            data = self._projection_views.get(self._displayed_request.request_id)
        if data is None:
            self.statusVar.set("No completed run settings are available to restore")
            return False
        for name, value in data["draft_settings"].items():
            if name in self._variables:
                self._variables[name].set(value)
        self.modeVar.set(self._mode_label(self.modeVar.get()))
        if "modernClassModeVar" not in data["draft_settings"]:
            self.modernClassModeVar.set("Custom classes" if self.modernEdgesVar.get().strip() else "Generated classes")
        modern = next((method for method in data["methods"] if method["method_id"] == "modern"), None)
        if modern is not None and modern["settings"] is not None:
            for name, key, default in (("modernGeometricStartVar", "geometric_start_mm", None),
                                       ("modernGeometricCountVar", "geometric_bin_count", 8),
                                       ("modernGeometricStepVar", "geometric_log10_step", 0.1)):
                if name not in data["draft_settings"]:
                    value = modern["settings"].get(key, default)
                    getattr(self, name).set("" if value is None else str(value))
        legacy = next((method for method in data["methods"] if method["method_id"] == "legacy"), None)
        if legacy is not None and legacy["settings"] is not None:
            self._source_keys = tuple(tuple(item) for item in legacy["settings"].get("source_keys", ()))
        captured = {(image["image_id"], image["snapshot_id"], image["mm_per_px"]) for image in data["images"]}
        current = {(image.image_id, image.accepted_snapshot.snapshot_id if image.accepted_snapshot else None,
                    calibration_mm_per_px(image)) for image in self.project.images if image.analysis_included}
        message = f"Settings of run {data['run_id'][:8]} restored; accepted inputs unchanged"
        if captured != current:
            message += (f" | Current inputs differ from this run: {len(captured - current)} captured input(s) not current, "
                        f"{len(current - captured)} current input(s) not in the run")
        self.statusVar.set(message)
        return True

    def _export_run(self):
        if self._exporting or self._busy or self._history_loading:
            return
        record = self._selected_saved_run
        if record is None and self._displayed_request is not None:
            record = next((run for run in self.project.analysis_runs if run.run_id == self._displayed_request.request_id), None)
        if record is None:
            self._show_failure("Export", ValueError("Select a completed saved run"))
            return
        parent = filedialog.askdirectory(parent=self, title=f"Export run {record.run_id[:8]} into a fresh directory")
        if not parent:
            return
        self._export_cancel = threading.Event()
        cancellation = self._export_cancel
        self._exporting = True
        self.exportRunButton.configure(state="disabled")
        self._sync_operation_controls()
        self.statusVar.set(f"Exporting selected run {record.run_id[:8]}")
        errors = tuple(self.project.analysis_presentation_errors.get(record.run_id, ()))

        def worker():
            try:
                destination = export_selected_run(record, self.project.analysis_assets,
                    Path(parent) / ("run-" + record.run_id), cancellation, errors)
                self._export_queue.put((record, destination, None))
            except Exception as exc:
                self._export_queue.put((record, None, exc))
        threading.Thread(target=worker, daemon=True).start()
        self._schedule_after(20, self._poll_export)

    def _poll_export(self):
        try:
            record, destination, error = self._export_queue.get_nowait()
        except queue.Empty:
            self._schedule_after(20, self._poll_export)
            return
        self._exporting = False
        self.exportRunButton.configure(state="disabled" if self._busy else "normal")
        self._sync_operation_controls()
        if error is not None:
            self._show_failure("Export", error)
        else:
            self.statusVar.set(f"Export complete: selected run {record.run_id[:8]} | {destination}")

    def _append_details(self, lines) -> None:
        self.resultsText.configure(state="normal")
        self.resultsText.insert("end", "\n" + "\n".join(lines))
        self.resultsText.configure(state="disabled")

    def _show_failure(self, method, error) -> None:
        detail = f": {error}" if self._mode_label(self.modeVar.get()) == MODE_INVERSE_RADIUS else ""
        self.statusVar.set(f"{method} failed; previous results retained{detail}")
        self._diagnostic_inputs = self._input_signature()
        self._append_details([f"{method}: Analysis run failed", str(error),
            f"stage={getattr(error, 'stage', method)} context={getattr(error, 'context', {})}"])
        if method == "modern":
            self._modern_validation(error)

    def _modern_validation(self, error=None):
        for label in self._modern_feedback.values():
            label.configure(text="")
            label.pack_forget()
        if error is None:
            return
        message = str(error)
        key = "detection"
        for field, tokens in (("reconstruction", ("upper_tail", "upper tail", "3d", "reconstruct")),
                              ("reliability", ("max_reliable", "maximum reliable")),
                              ("segments", ("segment", "plan", "group")), ("edges", ("bin", "edge"))):
            if any(token in message.lower() for token in tokens):
                key = field
                break
        included = [image for image in self.project.images if image.analysis_included]
        for image in included:
            message = message.replace(image.image_id, image.display_name)
        label = self._modern_feedback[key]
        label.configure(text=", ".join(image.display_name for image in included) + ": " + message)
        label.pack(fill="x")
        if key in ("reliability", "reconstruction"):
            self._advanced_modern_open = True
            self._settings_visibility()

    def _clear_distribution(self) -> None:
        self.distributionTable.delete(*self.distributionTable.get_children())
        self._table_rows = {}
        self.plotAxes.clear()
        self._nonpositive_plot_count = 0
        self._plotted_metadata = {}
        self._plot_data = None

    def _capture_view(self):
        return (self.resultsText.get("1.0", "end-1c"),
                [(self.distributionTable.item(row_id, "values"), self._table_rows.get(row_id))
                 for row_id in self.distributionTable.get_children()],
                                [(line.get_xdata(), line.get_ydata(), line.get_label(),
                                    {"marker": line.get_marker(), "linestyle": line.get_linestyle(), "color": line.get_color()}) for line in self.plotAxes.lines],
                self._displayed_request, self._displayed_envelopes,
                self.resultProvenanceVar.get(), getattr(self, "_selected_view_label", "Current request"), self._displayed_outcomes,
                (self._selected_saved_run, self._saved_view_data, self._distribution_rows, self._object_rows, self._table_run_id,
                 self.overviewText.get("1.0", "end-1c"), self._object_page, self._distribution_page),
                (self._plotted_metadata, self._plot_data, self.graphInfoLabel.cget("text"),
                 tuple(variable.get() for variable in (self.plotTypeVar, self.plotMethodVar, self.plotStageVar, self.plotScaleVar, self.plotXAxisVar, self.plotDensityUnitsVar)),
                 self.plotAxes.get_xscale(), self.plotAxes.get_yscale(), self.plotAxes.get_xlim(), self.plotAxes.get_ylim(),
                 self.plotAxes.get_xlabel(), self.plotAxes.get_ylabel(), self.plotAxes.get_title()))

    def _restore_view(self, view) -> None:
        text, rows, curves, request, envelopes, provenance, label, outcomes, saved, graph = view
        self._clear_distribution()
        self._set_results([text])
        for values, metadata in rows:
            row_id = self.distributionTable.insert("", "end", values=values)
            self._table_rows[row_id] = metadata
        for diameters, values, name, style in curves:
            if name == "Zero":
                self.plotAxes.axhline(0, color=style["color"], linewidth=0.8, label="Zero")
            else:
                self.plotAxes.plot(diameters, values, label=name, **style)
        self._displayed_request = request
        self._displayed_envelopes = envelopes
        self.resultProvenanceVar.set(provenance)
        self.resultViewVar.set(label)
        self._selected_view_label = label
        self._displayed_outcomes = outcomes
        (self._selected_saved_run, self._saved_view_data, self._distribution_rows, self._object_rows,
         self._table_run_id, overview, self._object_page, self._distribution_page) = saved
        self.overviewText.configure(state="normal")
        self.overviewText.delete("1.0", "end")
        self.overviewText.insert("1.0", overview)
        self.overviewText.configure(state="disabled")
        self._page_objects(0)
        (self._plotted_metadata, self._plot_data, notice, options, xscale, yscale, xlim, ylim, xlabel, ylabel, title) = graph
        normalized = []
        for variable, value in zip((self.plotTypeVar, self.plotMethodVar, self.plotStageVar, self.plotScaleVar, self.plotXAxisVar, self.plotDensityUnitsVar), options):
            if variable is self.plotMethodVar:
                if value == "Original":
                    value = METHOD_LABELS["legacy"]
                elif value == "Modern":
                    value = METHOD_LABELS["modern"]
            normalized.append((variable, value))
        for variable, value in normalized:
            variable.set(value)
        self.graphInfoLabel.configure(text=notice)
        self._sync_graph_controls(self._plotted_metadata.get("messages", ()))
        self.plotAxes.set_xscale(xscale)
        self.plotAxes.set_yscale(yscale)
        self.plotAxes.set_xlim(xlim)
        self.plotAxes.set_ylim(ylim)
        self.plotAxes.set_xlabel(xlabel)
        self.plotAxes.set_ylabel(ylabel)
        self.plotAxes.set_title(title, fontsize=10)
        if curves:
            self.plotAxes.legend(fontsize=8)
        self.plotCanvas.draw_idle()

    def _add_row(self, method, group, index, lower, upper, count, area, na, nv="", volume="", kind="selected") -> None:
        length = 1 / unit_scale(self.displayUnitVar.get())
        density = unit_scale(self._density_unit())
        row_id = self.distributionTable.insert("", "end", values=(method, group, index,
            self._scaled_cell(lower, length), self._scaled_cell(upper, length), count, self._scaled_cell(area, length ** 2),
            self._scaled_cell(na, density ** 2), self._scaled_cell(nv, density ** 3), volume))
        self._table_rows[row_id] = (kind, group, index, lower, upper)

    def _plot_values(self, name, diameters, values) -> None:
        pairs = [(diameter, value) for diameter, value in zip(diameters, values)
                 if math.isfinite(diameter) and math.isfinite(value)
                 and (self.plotXAxisVar.get() != "Log diameter" or diameter > 0)
                 and (self.plotScaleVar.get() != "Log Y" or value > 0)]
        self._nonpositive_plot_count += len(values) - len(pairs)
        if pairs:
            self.plotAxes.plot([pair[0] / unit_scale(self.displayUnitVar.get()) for pair in pairs],
                               [pair[1] * unit_scale(self._density_unit()) ** 2 for pair in pairs], marker=".", label=name)

    def _finish_plot(self) -> None:
        self.plotAxes.set_xlabel(f"Diameter / label ({self.displayUnitVar.get()})")
        self.plotAxes.set_ylabel(f"N_A ({self._density_unit()}^-2)")
        if self.plotAxes.lines:
            self.plotAxes.set_xscale("log" if self.plotXAxisVar.get() == "Log diameter" else "linear")
            self.plotAxes.set_yscale("log" if self.plotScaleVar.get() == "Log Y" else "linear")
            for axis, scale in ((self.plotAxes.xaxis, self.plotAxes.get_xscale()), (self.plotAxes.yaxis, self.plotAxes.get_yscale())):
                if scale == "log":
                    axis.set_major_locator(LogLocator(numticks=3))
                    axis.set_minor_locator(NullLocator())
            self.plotAxes.legend(fontsize=8)
        self.plotAxes.set_title(f"Rows omitted for selected scales: {self._nonpositive_plot_count}", fontsize=9)
        self.plotCanvas.draw_idle()

    def _render_prepared(self, legacy, modern, clear=True) -> None:
        if clear:
            self._clear_distribution()
            self._set_results(["Prepared distributions (not a completed analysis)"])
        group_ids = []
        if legacy is not None:
            for group in legacy.prepared.groups:
                group_ids.append(group.group_id)
                histogram = group.histogram_result
                normalization = group.normalization_result
                self._append_details([f"Original {group.group_id}: area1={group.group_area_result.phase_corrected_area_mm2!r} "
                    f"area2={group.group_area_result.border_corrected_area_mm2!r}; scale={group.scale_px_per_mm!r} px/mm; images={len(group.images)}",
                    f"Diagnostics: {group.diagnostics!r}"])
                for index, (label, count) in enumerate(zip(histogram.bin_labels_mm, histogram.counts)):
                    na = normalization.na_per_mm2[index] if normalization is not None else "unavailable"
                    self._add_row(METHOD_LABELS["legacy"] + " prepared", group.group_id, index, label, label, count,
                                  group.group_area_result.phase_corrected_area_mm2, na, kind="legacy")
                if normalization is not None:
                    self._plot_values(f"{METHOD_LABELS['legacy']} {group.group_id}", histogram.bin_labels_mm, normalization.na_per_mm2)
        if modern is not None:
            group_ids.extend(modern.group_ids)
            distribution = modern.distribution_result
            self._append_details([f"Modern measured objects: {len(modern.measurements)}",
                                  f"Density availability: {modern.distribution_error or 'available'}"])
            if distribution is None:
                for pore in modern.measurements:
                    self._append_details([f"Modern image_index={pore.image_index} label={pore.label} diameter_mm={pore.eq_diam_units!r}"])
            else:
                for (_, group_id), group in distribution.groups.items():
                    for index, bin_ in enumerate(distribution.bin_spec.bins):
                        self._add_row(METHOD_LABELS["modern"] + " prepared", group_id, index, bin_.lower_mm, bin_.upper_mm,
                            group.counts[index], group.eligible_areas_mm2[index], group.number_densities_per_mm2[index], kind="modern")
                    self._plot_values(f"{METHOD_LABELS['modern']} {group_id}",
                        tuple(bin_.geometric_midpoint_mm for bin_ in distribution.bin_spec.bins), group.number_densities_per_mm2)
                    self._append_details([f"Modern {group_id} supported bins: {group.supported!r}"])
                self._append_details([f"Modern distribution diagnostics: {distribution.diagnostics!r}"])
        self.binGroupSelector.configure(values=tuple(dict.fromkeys(group_ids)))
        self._finish_plot()

    def _select_bins(self, _event=None) -> None:
        selected = [self._table_rows[row_id] for row_id in self.distributionTable.selection()]
        if selected:
            self.binGroupVar.set(selected[0][1])

    def _apply_selected_bins(self) -> None:
        if self._busy:
            return
        selected = [self._table_rows[row_id] for row_id in self.distributionTable.selection()]
        try:
            if not selected or len({row[0] for row in selected}) != 1:
                raise SampleAnalysisError("Select prepared bins from one method")
            group_id = self.binGroupVar.get()
            if not group_id:
                raise SampleAnalysisError("Select a source group")
            indices = sorted({row[2] for row in selected})
            if indices != list(range(indices[0], indices[-1] + 1)):
                raise SampleAnalysisError("Select contiguous bins")
            if selected[0][0] == "legacy":
                ranges = [item for item in self._parse_manual_ranges() if item[0] != group_id]
                ranges.append((group_id, min(row[3] for row in selected), max(row[4] for row in selected)))
                self.manualRangesVar.set(";".join(f"{group}:{lower!r}:{upper!r}" for group, lower, upper in ranges))
            elif selected[0][0] == "modern":
                config = self._parse_modern_config()
                segments = [segment for segment in config.nesting_segments if segment[0] != group_id]
                segments.append((group_id, indices[0], indices[-1] + 1))
                segments.sort(key=lambda segment: segment[1])
                self.modernSegmentsVar.set(";".join(f"{group}:{start}:{stop}" for group, start, stop in segments))
            else:
                raise SampleAnalysisError("Select prepared distribution rows, not composite rows")
        except Exception as exc:
            self._show_failure("Bin selection", exc)

    def _render_legacy(self, result) -> None:
        analysis = result.analysis
        lines = [
            "Original FOAMS 1.0.5",
            f"Method: {analysis.method}",
            f"Image count: {analysis.image_count}",
            f"Prepared groups: {len(analysis.prepared_result.groups)}",
            f"Selected rows: {analysis.binned_selection_result.output_row_count}",
            f"Raw selected objects: {analysis.raw_selection_result.selected_count}",
            f"Volume mode: {analysis.analysis_settings.volume_normalization_mode}",
            f"Diagnostics: {len(analysis.diagnostics)}",
            "",
            "Pre-nesting group distributions:",
        ]
        for group in analysis.prepared_result.groups:
            normalization = group.normalization_result
            status = "available" if normalization is not None else "unavailable"
            lines.append(
                f" - {group.group_id} slot={group.source_slot} scale_px_per_mm={group.scale_px_per_mm:.8g} "
                + f"images={len(group.images)} count_rows={len(group.histogram_result.counts)} "
                + f"area1={group.group_area_result.phase_corrected_area_mm2:.8g} "
                + f"area2={group.group_area_result.border_corrected_area_mm2:.8g} normalization={status}"
            )
        lines.extend([
            "",
            "Applied selected rows (label_mm -> N_A):",
        ])
        for row in analysis.binned_selection_result.rows:
            lines.append(f" - slot={row.source_slot} group={row.group_id} label={row.label_mm:.8g} na={row.na_per_mm2:.8g}")
        if not getattr(self, "_render_append", False):
            self._clear_distribution()
            self._set_results(lines)
        else:
            self._append_details(lines)
        self._render_prepared(LegacyPreparedContext(result.prepared, result.source_assignments, ()), None, clear=False)
        for index, row in enumerate(analysis.binned_selection_result.rows):
            self._add_row(METHOD_LABELS["legacy"] + " selected", row.group_id, index, row.label_mm, row.label_mm, "",
                "", row.na_per_mm2, analysis.conversion_result.signed_nv_per_mm3[index],
                analysis.volume_result.adjusted_volume_fractions[index])
        self._append_details([f"Raw selected identities: {analysis.raw_selection_result.selected_identities!r}",
            f"Shape settings: {analysis.analysis_settings.shape_statistics_mode}; threshold={analysis.analysis_settings.shape_minimum_diameter_px!r}",
            f"Shape statistics: {analysis.shape_statistics_result!r}",
            f"Volume summary: {analysis.volume_result!r}", f"Diagnostics: {analysis.diagnostics!r}"])
        self._plot_values(METHOD_LABELS["legacy"] + " selected", tuple(row.label_mm for row in analysis.binned_selection_result.rows),
                      tuple(row.na_per_mm2 for row in analysis.binned_selection_result.rows))
        self._finish_plot()

    def _render_modern(self, result) -> None:
        distribution = result.distribution_result
        nested = result.nesting_result
        lines = [
            MODE_BINNED,
            f"Group count: {len(result.group_ids)}",
            f"Bin count: {len(result.bin_edges_mm) - 1}",
            f"Selected bins: {len(nested.selected_bin_indices)}",
            f"Nested rows: {len(nested.counts)}",
            f"Reconstruction: {'enabled' if result.reconstruction_result is not None else 'disabled'}",
            "",
            "Group N_A summary:",
        ]
        for key, group in distribution.groups.items():
            lines.append(
                f" - {key[1]}: bins={len(group.counts)}, total_count={sum(group.counts)}, "
                + f"supported_bins={sum(1 for flag in group.supported if flag)}"
            )
        lines.append("")
        lines.append("Nesting source rows:")
        for index, group_id in enumerate(nested.source_group_ids):
            lines.append(
                f" - bin_index={nested.selected_bin_indices[index]} group={group_id} count={nested.counts[index]} "
                + f"area={nested.eligible_areas_mm2[index]:.8g} na={nested.number_densities_per_mm2[index]:.8g}"
            )
        if not getattr(self, "_render_append", False):
            self._clear_distribution()
            self._set_results(lines)
        else:
            self._append_details(lines)
        self._render_prepared(None, ModernPreparedResult(distribution, None, (), distribution.source_images,
                      result.bin_edges_mm, result.group_ids), clear=False)
        for index, group_id in enumerate(nested.source_group_ids):
            self._add_row(METHOD_LABELS["modern"] + " selected", group_id, nested.selected_bin_indices[index], nested.lower_edges_mm[index],
                nested.upper_edges_mm[index], nested.counts[index], nested.eligible_areas_mm2[index],
                nested.number_densities_per_mm2[index],
                result.reconstruction_result.signed_nv_per_mm3[index] if result.reconstruction_result is not None else "")
        self._append_details([f"Overlap diagnostics: {nested.overlap_diagnostics!r}",
            f"Reconstruction (signed): {result.reconstruction_result!r}"])
        self._plot_values(METHOD_LABELS["modern"] + " selected", tuple(distribution.bin_spec.bins[index].geometric_midpoint_mm for index in nested.selected_bin_indices),
                          nested.number_densities_per_mm2)
        self._finish_plot()

    def _render_compare(self, result: CompareRunResult) -> None:
        self._clear_distribution()
        lines = [MODE_COMPARE, f"Participants: {MODE_ORIGINAL} | {MODE_BINNED}", ""]
        if result.legacy_result is not None:
            lines.append(MODE_ORIGINAL + " path: success")
            lines.append(
                f" - selected_rows={result.legacy_result.analysis.binned_selection_result.output_row_count}, "
                + f"raw_selected={result.legacy_result.analysis.raw_selection_result.selected_count}"
            )
        else:
            lines.append(MODE_ORIGINAL + " path: failed")
            lines.append(f" - error={result.legacy_error}")

        lines.append("")
        if result.modern_result is not None:
            lines.append(MODE_BINNED + " path: success")
            lines.append(
                f" - selected_bins={len(result.modern_result.nesting_result.selected_bin_indices)}, "
                + f"nested_rows={len(result.modern_result.nesting_result.counts)}"
            )
        else:
            lines.append(MODE_BINNED + " path: failed")
            lines.append(f" - error={result.modern_error}")

        self._set_results(lines)
        self._render_append = True
        try:
            if result.legacy_result is not None:
                self._render_legacy(result.legacy_result)
            if result.modern_result is not None:
                self._render_modern(result.modern_result)
        finally:
            self._render_append = False
        self._finish_plot()

    def _set_results(self, lines) -> None:
        self.resultsText.configure(state="normal")
        self.resultsText.delete("1.0", "end")
        self.resultsText.insert("1.0", "\n".join(lines))
        self.resultsText.configure(state="disabled")

    def _on_close(self) -> None:
        self._view_generation += 1
        self._export_cancel.set()
        self._closed = True
        for after_id in tuple(self._owned_after_ids):
            try:
                self.after_cancel(after_id)
            except Exception:
                pass
            self._owned_after_ids.discard(after_id)
        try:
            self.grab_release()
        except Exception:
            pass
        self.destroy()
