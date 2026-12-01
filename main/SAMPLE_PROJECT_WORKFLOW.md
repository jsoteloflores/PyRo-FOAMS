# Sample Project Workspace

## Create and save a sample

Launch the application with `python -m main`. The top bar names one physical sample. Use **Load Images** to add images to that sample; duplicate filenames are allowed because each image receives a stable project ID. Use **Rename Image** to change the display name without changing identity.

Use **Save Project** to choose a project folder. Project schema 3 retains schema 2's exact uint8/uint16 grayscale, BGR, or BGRA source pixels in non-executable `.npy` assets and adds immutable analysis-run history. Working images, masks, and labels use separate lossless assets. Schema-1 projects remain readable as `legacy_derived_unknown`; their stored pixels are retained as the only available source representation, without claiming lost precision was recovered. Old schemas 1/2 migrate to empty history; editable setup schema 2 remains distinct from project schema 3. Migration occurs only on explicit save. Reopen the folder or copy it elsewhere; load validates checksums, dimensions, schema, and portable asset paths. Unsaved changes prompt for Save, Discard, or Cancel when opening a project or closing the app.

## Prepare and accept segmentations

The active image is outlined in blue. Batch targets are outlined in green. Click a thumbnail to change the active image; Ctrl-click or right-click toggles its batch-target membership. **Process…** opens the existing threshold/separation controls. **Apply to selected** runs in a background coordinator, leaves the UI responsive, and creates drafts only for green-selected images; it does not accept or include them. Cancel or close invalidates pending results. A result commits only if the project session, stable image ID, source/draft revisions, and processing settings still match.

**Edit Masks…** edits the draft. **Import Mask…** accepts dimension-matched binary grayscale raster masks (0/1/255) or numeric integer `.npy` label maps; label maps are explicitly converted with `labels > 0`. Ambiguous color/phase rasters and non-binary grayscale rasters are rejected. Imported masks remain drafts and are recorded as imports.

In a standalone processing window, **Save Draft Masks…** saves every available mask, including all-zero masks; **Save Draft Labels…** writes both the raw `.npy` label map and color preview. Filenames use stable image IDs, not display names. Failed/partial writes are reported per output. Canceling the folder picker writes nothing.

**Accept Draft** creates/replaces the accepted full-resolution snapshot. Draft edits do not change the accepted snapshot. **Include** and **Exclude** are independent and inclusion requires acceptance. An included image can have a newer draft; analysis and measurement export continue to use the accepted snapshot until it is accepted again.

Cropping preserves the owned original source pixels. The cropped working image and its source-coordinate ROI are saved separately. Changing the working ROI clears acceptance and inclusion because the prior segmentation no longer matches the processing image.

## Calibration and analysis

Use **Set Calibration…** for the active image or selected batch images. The value is spatial units per pixel; supported units are m, cm, mm, um, and nm. The image grid shows valid resolutions normalized to mm/px. Processing and acceptance do not require calibration.

**Analyze Included** now opens an integrated sample-analysis workspace that uses a validated, owned snapshot of included accepted labels, masks, working images, calibrations, stable IDs, accepted snapshot IDs, and revisions. The workspace supports three run presets: **Original FOAMS 1.0.5**, **Modern analysis**, and **Compare methods**. The processing window's **Export accepted measurements (N)…** uses the same snapshot adapter; it never falls back to transient drafts. Physical analysis and export are blocked with image-specific errors until every included input has a valid calibration. Calibration units are normalized to mm/px before measurements, preserving the existing CSV columns. Optional accepted-label previews use stable image IDs in filenames. Standalone processing windows expose a separately labeled draft export.

## Inverse Graphs And Method Settings (Brief 24)

Open **Plot**, then choose **3D number density - N_V (inverse reconstruction)**, or use **View 3D results**. Original results show **Original FOAMS 3D conversion**; enabled Modern reconstruction shows **Modern spherical 3D reconstruction**. The Modern operator is not claimed to be the historical FOAMS formula. **2D number density - N_A** remains available with separate prepared/selected series and method filters.

N_V uses selected composite classes only: Original source-order label positions, including distinct duplicate labels, and Modern's native upper-edge representative sphere diameters. Values are signed number densities per native class in mm^-3, not densities divided by bin width. Linear Y and a visible zero line are the default; red crosses identify negative values. Explicit log Y omits nonpositive/unavailable points with visible counts. **Show signed values** returns to linear Y. Compare curves remain separate native series without alignment or pooling; a failed side shows its own diagnostic, never an earlier curve.

**Pan**, **Zoom** and **Reset view** operate on the displayed graph. **Save graph** writes PNG/SVG plus a companion `.png.json`/`.svg.json` containing the captured sample/run, methods, scales/view limits, omission counts, assumptions/diagnostics and native row keys. Join points to selected `distributions.csv` rows by project/run/method/row ordinal, not diameter. Graph changes and saving do not run scientific processing. Saved-history graphs remain available with excluded or invalid current inputs; older records use retained native geometry only. Missing geometry is reported, not invented. A run without Modern reconstruction offers **Draft reconstruction settings**, without enabling reconstruction or upper-tail consent.

The setup uses persistent, method-specific sections; switching presets preserves drafts and does not process images. Original shows pixel minimum, selection (manual ranges only in Manual), normalization (known vesicularity only when applicable), size categories and shape mode (separate minimum only for updated-minimum operation). **Advanced Original settings** contains the collapsed perimeter choice. Its expanded labels identify MATLAB Perimeter/PerimeterOld as verified against R2025b: this is the validation release, not calibration or an installed-MATLAB requirement. Both affect perimeter-dependent shape measures; PerimeterOld does not certify a separate historical runtime.

Modern shows the smallest reliably detectable diameter and Size classes. **Advanced Modern settings** contains the optional reliability limit and spherical reconstruction controls. Multiple resolutions require explicit source-group class ranges; a single resolution uses automatic ownership. Detection is scientific metadata, not the smallest surviving object. Validation appears beside the relevant field with image display names; full IDs remain in Details. Enabling spherical reconstruction reveals the separate **Assume no larger 3D pores above the selected upper edge** consent. Compare exposes independently collapsible Original/Modern sections and independent outcomes. Original-only Suggest/shape-update actions are hidden and rejected internally in Modern mode.

## Display Units And Structured Inputs (Brief 24a)

The sample header keeps **Method** and **Display units** visible while setup is collapsed. A new preference inherits a uniform included-image calibration unit; `um`, micro-sign and Greek-mu spellings display as micrometres. Mixed calibrations default explicitly to mm. No calibration or saved scientific number is reinterpreted. Preferences persist with the sample's editable setup and project save.

Physical entries and range endpoints show the selected length unit beside the number. Commit with Enter or focus loss; valid committed inputs convert once to canonical mm. Changing units redraws from retained canonical values, not rounded display text: 10 micrometres becomes 0.01 mm and back to 10. Pixel thresholds remain px, segmentation area remains px^2, and vesicularity remains percent. Preset changes, unit changes and plot selection do not invoke measurement, nesting or reconstruction. **Save setup** preserves separate method drafts, including unfinished structured rows. **Use this run's settings** restores canonical settings into the currently chosen display unit without changing accepted inputs.

**Density units** on the plot toolbar defaults to **Canonical mm** independently of the length unit. **Match display units** explicitly converts density magnitudes: when one display unit is s mm, lengths divide by s, areas divide by s^2, N_A multiplies by s^2 and N_V by s^3. Thus 1,000,000,000 mm^-3 is 1 micrometre^-3. Axis/table headings identify units. PNG/SVG metadata records displayed units, displayed N_V coordinates and unchanged canonical native points/row keys. Canonical CSV names, values, precision and schemas remain unchanged.

Choose **Generated classes** for the existing geometric start, minimum class count and log10-step parameters. A blank start retains the public algorithm's automatic start; **Prepare / inspect** exposes the prepared automatic grid. Explicit starts preview the public geometric generator; preparation still extends upper coverage by its established rule. No detection/reliability limit is inferred from a surviving object. Choose **Custom classes** to add/remove numeric intervals. Shared endpoints have one underlying value, so editing an endpoint updates its neighbor. Boundaries must be finite, positive and strictly increasing. Removing an internal interval removes its shared boundary, merging with the following interval. Classes are [lower, upper), except the final upper edge is included.

Original Manual selection uses group/image selectors with lower/upper numeric entries, including a supported single-label range. Modern source ranges choose first/last contiguous classes from the preview; the GUI retains exact group identifiers and maps to the existing half-open index plan. No comma/colon input language is required. Editing scientific classes requires an explicit new Run analysis; these are not histogram-only display controls. Secondary actions are grouped under Inputs, Setup and Saved runs.

The application exposes the existing Original FOAMS 1.0.5 histogram/conversion pipeline and Modern `spherical_upper_edge_triangular_v1`. Modern uses each class's upper edge as a representative sphere diameter, so class choices affect its reconstruction. Neither is presented as Jeppsson et al.'s KDE estimator plus iterative optimizer (DOI 10.1016/j.actamat.2010.09.046). No separate implementation of that paper was found or added in this UI increment. Canonical scientific algorithms and export schemas are unchanged; Brief 23 MATLAB validation and the separately tracked Pick-threshold smoothing issue remain outstanding.

This increment changes presentation, not measurement, inversion, normalization, canonical Original artifacts, run schemas or CSV contracts. Brief 23 identical-input MATLAB validation remains outstanding. The separate hidden Pick-threshold median-smoothing preparation issue remains tracked; its scientific default is unchanged.

## Guided workflow (Brief 25)

The analysis workspace now keeps one visible route with three stages:

- **Inputs**: verify what will be analyzed from included accepted snapshots, calibration and readiness notes.
- **Analysis**: choose method and output intent, then run explicitly.
- **Results**: inspect/export the selected run and return to adjust settings.

The stage selector is presentation state only. Switching stages does not run preparation or analysis, does not append run history, and does not alter accepted inputs.

### Inputs stage

The Inputs table reports each image's included status, accepted status, calibration and actionable issues. Calibration is shown per pixel in the selected display unit (for example 0.001 mm/px appears as 1 µm/px) and updates when the unit changes, keeping the selected image. If an image has a newer unaccepted draft, the stage explains that analysis still uses the accepted snapshot until replacement is explicitly accepted in preparation. No silent include/exclude/accept/calibration edits are made.

Primary action is **Continue to analysis** and is disabled when required current inputs are invalid. Saved-run history remains available even when current inputs are invalid.

The workflow bar at the top holds the stage selector, the stage's primary and back actions, **Cancel** and **Show/Hide setup**. It wraps onto a second line only when the window is too narrow. In Results the guidance text and the secondary Inputs/Setup/Saved-run action strip are hidden so the graph keeps its space; their Results equivalents are **Export results**, **Adjust analysis** and the plot toolbar.

### Analysis stage

Method choices remain explicit: **Original FOAMS 1.0.5**, **PyRo binned spherical analysis**, and **Compare methods**. Output intent is explicit:

- **2D measurements and size distribution**
- **Include 3D size distribution**

For PyRo binned spherical analysis (and the binned side of Compare), 3D intent maps to the existing reconstruction setting and still requires explicit upper-tail assumption consent. Original keeps its existing built-in 3D conversion path and 2D outputs; no new kernel switch is introduced.

When multiple resolutions are included for the binned method, **Review selection** is relabeled **Review image ranges**, and run validation reports explicit guidance when assignments are missing.

Legacy saved setups and historical runs that used the prior **Modern analysis** label still resolve to the same binned algorithm and scientific outputs.

### Results stage

After a successful explicit run, the plot opens automatically:

- 3D inverse graph when 3D was requested and available for the selected method outcome.
- Otherwise 2D distribution graph.

Results stage keeps run identity/provenance behavior from Briefs 22-24a, including saved-run selection, immutable history, and graph/export metadata identity.

## Stable navigation and method identity (Brief 26)

Stage transitions are owned by three explicit events only: the stage buttons/selector, a successful run completion, and saved-run selection. Switching result tabs, the 200 ms input watcher, graph option changes and idle callbacks never change the stage, tab, selected run or zoom. Inputs readiness refreshes only while the Inputs stage is shown. Both stage panels live in one fixed container, so method changes, cancellation and history loads no longer pack relative to hidden method-specific controls.

After a successful run the requested graph opens and stays selected: 3D when requested and available, otherwise 2D with the status note **Requested 3D unavailable; showing 2D**. A run in which every method failed stays on Analysis with field-level feedback and never displays another run's curve. Multi-resolution binned runs without source-group assignments report **Review image ranges** beside the source-range field.

Display names are centralized in `main/gui/sample_analysis.py` (`METHOD_LABELS`, mode aliases):

| Method key | Selector / legend | 3D result |
| --- | --- | --- |
| `legacy` | Original FOAMS 1.0.5 | Original FOAMS 3D conversion |
| `modern` | PyRo binned spherical analysis | PyRo binned spherical reconstruction (`spherical_upper_edge_triangular_v1`) |

Compare names both participants in its summary and per-method provenance. "Inverse Saltykov (Jeppsson et al.)" is reserved for the future implemented estimator and is not used. Saved setups and run records keep the stored preset token `Modern analysis`, so older projects, run payloads, scientific identifiers and canonical CSV headers are unchanged; the UI maps that token to the new display name.

**Export results** exports the selected completed record, even when current settings or inputs differ. **Adjust analysis** on a saved or previous run restores that run's editable settings (method, values and source assignments) into the current display units, then opens Analysis. It does not change accepted inputs; if current inputs differ from the run, the status line says so. On the current request, Adjust analysis keeps the current draft.

## Current limitations

- The workspace retains the existing thumbnail grid rather than a new dedicated image-list/editor layout.
- Preparation actions wrap by measured group width; horizontal/vertical scrollbars appear only when content exceeds the viewport. Tab enters the preparation controls and cycles through actions/visible overflow controls; Shift+Tab reverses the order.
- Layout was exercised at 1280×800 and 1400×900 using ordinary fonts and doubled Tk named-font sizes. This is not OS-DPI certification.
- Batch threshold/separation runs use the active processing controls for every selected target. Background workers operate on one owned dispatch snapshot; only Tk's UI thread drains events and commits results.
- Brief 22 adds durable result projections, not serialization of private scientific caches. History payloads and checksum-verified assets currently load eagerly on project open; selected table preparation runs in a worker and object/distribution views page 250 rows. Out-of-core histories are not certified.
- Brief 21f is accepted on `e3d752ed539bf3bb302a077d304878a1da082b1a`; Brief 22 remains pending review/hosted evidence. Original FOAMS remains NOT COMPLETE; accepted multiphase project inputs and same-real-image MATLAB comparison remain outstanding. No material phases are inferred from object labels.

## Saved runs and exports (Brief 22, pending acceptance)

One project remains one physical sample. Each explicit completed **Run analysis** captures a unique run ID, captured sample name, UTC completion time, scientific configuration, editable request values, application version/Git revision (or explicit unavailable status), accepted image/snapshot/checksum/ROI/calibration identities, method outcomes and native result projections. Prepare, Suggest, Review selection and layout changes do not append runs. Cancelled or stale completions cannot append runs. Partial/total failure records contain honest method diagnostics and no fabricated numerical rows. Presentation errors are recorded separately from immutable computation data; rendering rollback retains the previously selected data/provenance.

### Durable record increment

`core/analysis_runs.py` creates validated immutable canonical JSON off-thread. The project owns records separately from `analysis_setup`. Content-addressed historical NPY bytes retain source images, working ROIs, accepted masks and native labels without embedding arrays in every JSON record; shared assets are deduplicated across runs. For a successful Original path, its legitimate builder-issued result is passed to the existing public canonical writer once. The resulting compatible files are retained as checksummed immutable assets, never reconstructed through fake validation records.

`core/sample_project_io.py` writes new assets and run JSON under project-relative paths before atomically publishing the schema-3 manifest. Run IDs, schemas, project identities, path containment, file hashes, historical array shapes/dtypes/checksums and projected row keys/references are checked. Save As through the public `save_project(project, new_folder)` path writes all referenced assets, and the portable-folder regression reopens after deleting the original folder. An interrupted manifest publication leaves the preceding project loadable and the existing GUI save handler does not clear unsaved state on failure.

Missing/damaged/unsupported history yields an explicit `unavailable_history` diagnostic while current preparation loads where safe. Saving is blocked until that unavailable history is repaired rather than silently deleting its manifest references. There is no automatic history repair or discard action in this increment.

### Results increment

The visible selector offers saved runs by captured completion time, preset, independent outcomes and short ID. Selecting one loads projections on a background worker; no measurement, preparation, nesting or reconstruction is invoked. Every tab retains saved/current/previous identity, input/settings stale status and outcomes. **Use this run's settings** copies captured editable configuration/source assignments only; it does not accept a draft, replace current inputs or run science.

- Overview shows the captured sample, outcomes, image/group/object populations and existing native scalar summaries/diagnostics. It displays the first 100 summary metrics; all projected metrics remain in the record and export.
- Distributions shows prepared/selected native rows with method/group/stage filters and bounded pages. Original duplicate label rows retain their native order and distinct ordinals; no artificial edges are assigned. Modern rows retain intervals and eligible areas.
- Objects / shape pages native measured objects with raw-selection/preparation/shape membership where those APIs supply it. Column sorting is page-local. Object inspection follows stable native identity after sorting. Shape statistics can be opened in Details. Modern nesting has no invented Original-style raw-object selection.
- Plot uses captured native plot coordinates and N_A values. Nonpositive/unavailable log omissions are counted; signed numerical tables are not clipped.
- Details retains captured configuration, assumptions, full identities, versions and diagnostics. Working arrays/private builder caches are not executable history payloads.

### Export increment

**Export selected run** exports that exact record, even when stale, into a fresh `run-{run_id}` directory beneath the chosen parent. Existing directories are refused. A staging directory is atomically renamed only after completion; cancellation/failure removes staging. The status identifies the run. Existing accepted-measurement CSV and draft-image exports retain their distinct meanings.

The bundle includes UTF-8 comma-separated `sample.csv`, `methods.csv`, `images.csv`, `groups.csv`, `group_images.csv`, `objects.csv`, `distributions.csv`, `summary_metrics.csv`, and `diagnostics.csv`, plus `manifest.json`, `settings.json`, the immutable `run.json`, `data_dictionary.json`, README, captured input NPY assets, and successful Original canonical files under `original_compatible/`. Every payload listed in the manifest has a SHA-256 hash and table row count/schema. The manifest itself is the publication marker, not a self-hashed file.

The data dictionary describes each table's row grain, primary/foreign keys, units and nullable values. Common joins start with project/run/method, then native image/snapshot/object or group identity. Distribution ordinals, not duplicate labels, identify rows. Numbers use locale-independent binary64 round-trip precision. Empty values have explicit availability/reason columns; true zero and negative inverse values remain numeric. Disabled reconstruction is unavailable, not zero. Failed methods contribute outcome/diagnostic rows only; empty native tables are explicitly marked header-only.

Each bundle's README contains a self-contained standard-library `csv.DictReader` example joining objects to images and method-filtered group membership without multiplying rows. It demonstrates concatenating two externally exported physical samples using stable project/run IDs, without cross-method/bin aggregation or object correspondence claims. Canonical Original TSV/sidecars remain byte-for-byte copies, clearly distinct from tidy CSV.

### Verification boundary

`tests/test_analysis_runs.py` covers Original/Modern/Compare projection round trips, immutable captured values, canonical writer byte equality, portable Save As, interrupted publication, damaged/future/escaping history, partial/total failure, keys, file hashes, numeric round trips, CSV Unicode/quotes/newlines, fresh-directory refusal and cancelled/failed export staging. Live tests add successful runs followed by save/reopen/inspection/export with scientific entry points forbidden, settings reuse without accepted-input changes, and responsive 900-object paging/history cancellation. Populated screenshots include `analysis-comparison.png`, `analysis-22-reopened-stale-run.png` and `analysis-22-export-complete.png`; the existing layout matrix still exercises both review sizes and font scales.

Local Windows/Python 3.11 gates: Ruff passed; full unit discovery passed (697 discovered, 685 executed, 12 live tests skipped). The separate GUI module passed all 14 tests (12 live plus 2 policy) in exact mode, and all 14 passed under an explicitly simulated 1008x681 WM client limit in available mode. This simulation is not hosted desktop certification. Large-scale/out-of-core loading and every failure-injection combination are not certified by these focused fixtures.

Brief 22 was pushed as `53a636a041430f1deabc60db18c598df09f2c157` ("csv"). Hosted [run 43384904572](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43384904572) passed all seven jobs; independent review nevertheless found history-entry, selection-ownership and scientific export-mapping gaps. Brief 22 remains NOT ACCEPTED pending the 22a corrections and independent acceptance. Scientific kernels, multiphase input limitations and the outstanding identical-mask/shared-raw-image MATLAB/PyRo comparison remain unchanged.

## Brief 22a corrections (pending acceptance)

The focused history-access commit is `a2a4a02ad8fa8f0946767dd52d7cece9fc279df0`; selection ownership is `13a58a4d447a55be2027f6f15633c0f534253010`; explicit scientific projections/units are `dbab21c2e7bf739d410343082c4bdc068933adb5`. All three were pushed to main.

- **Results / history** on the main project screen opens without `create_analysis_snapshot`. A history-only workspace has `snapshot=None`, never a fabricated historical/current snapshot. Excluded/uncalibrated current inputs do not prevent inspecting or exporting saved runs, using saved settings or saving editable setup. Run/Prepare/Suggest/Measurements validate only when invoked. Unavailable-history diagnostics remain accessible. The visible provenance marks current inputs unavailable while retaining captured run identities.
- Every selection intent invalidates incompatible history work. A history job captures generation, exact label/run, project object/ID and session; completion checks all of them and never reads the current selector to invent its identity. Returning to current/prior live views, another saved run, calculation, cancel, session replacement or close cannot apply a stale history completion. Failed loads restore the previous actual selector and panel data. Cancel/selector states derive from active operations, with conservative calculation/export exclusion. Prepared-only and projection-unavailable views clear previous Overview/Objects/filter data. Text rollback excludes Tk's implicit terminal newline.
- Run record schema 2 and table/export projection contract 2 replace recursive summary discovery and substring unit inference with `core/run_export_schema.py`. Shape statistic rows explicitly export unrounded maximum/minimum/mean/standard_deviation/median/mode/n/population_count, source status/reason and per-metric included/excluded identities. Aspect ratio, elongation, regularity and eccentricity remain dimensionless; n/population_count are counts. Deliberately exposed configured scale/minimum are labeled `kind=setting`, with units px/mm and px. Undefined wrappers remain one scientific metric with reason/classification/operands, not separate metadata metrics.
- Object `shape_population` now means summary-population membership. `shape_threshold_population` and `shape_histogram_population` are separate flags, and `shape_included_metrics`/`shape_excluded_metrics` retain metric-specific validity membership. Native numerical results and Original serialization are unchanged.
- Export contract 2 declares complete columns even for header-only failures. The dictionary provides table-specific grains, composite primary/foreign keys, physical/pixel/angle/density/count units and field definitions. Availability/reason fields have text units. Numeric CSV precision, zero/missing distinction and signed values are retained.
- Existing schema-1 run JSON and canonical files are never rewritten to fake corrected historical results. `run_tables` ignores contract-1 caches and explicitly reprojects from retained native fields without science. Views/exports identify source run schema and table projection schema. Saving old records preserves schema-1 identity/bytes; both supported record versions validate against their manifest index. Canonical Original artifacts remain byte-identical verified copies.

Regression coverage adds history-only save/reopen/export with science forbidden, barrier-driven selection races (current/prior/saved/new calculation/cancel/error/session/close), exact panel rollback and supplementary clearing. Scientific tests compare every shape reduction and membership directly with builder-issued public results in initial/updated modes, including a real two-summary/zero-threshold boundary, undefined statistics/reasons, complete failed-method headers/units, and schema-1 reprojection preserving canonical bytes. Local Ruff passed; unit discovery passed (703 discovered, 689 executed, 14 live tests skipped). The GUI module passed all 16 tests in available mode (14 live plus 2 policy), testing measured 1064x800/1064x900 clients on the current portrait desktop; this is not local exact-size certification. Screenshots `available-analysis-22a-history-only-excluded.png`, `available-analysis-22a-history-only-uncalibrated.png`, `available-analysis-22a-switch-current.png` and `available-analysis-22a-switch-saved.png` show captured provenance and consistent selection and were visually inspected.

Hosted [run 43388361305](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43388361305) completed successfully for implementation commit `dbab21c2e7bf739d410343082c4bdc068933adb5`. The jobs API confirmed seven completed/success outcomes: Ruff; Linux Python 3.11 and 3.12 units; Windows Python 3.11 and 3.12 units; [Windows available-display GUI](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43388361305/job/131762140386); and [Linux exact-display GUI](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43388361305/job/131762140349). Both GUI artifact-upload steps succeeded. These conclusions belong to the implementation revision, not the earlier reviewed base or this subsequent documentation-only evidence update.

Brief 22a remains pending independent acceptance despite the green implementation gates. Full original-FOAMS readiness remains unclaimed; identical-mask MATLAB/PyRo comparison and remaining explicit multiphase scope follow only after independent acceptance.

## Analysis corrections (Brief 21a, pending)

The shared analysis window now offers **Prepare / inspect**, **Suggest cutoffs**, **Review selection**, **Run analysis**, **Save setup**, and **Update shape minimum**. Preparation/suggestion/calculation run on owned workers. Conflicting edits are disabled during jobs; Cancel/close invalidates completion rather than interrupting scientific kernels. The Measurements action retains access to the existing modern inspection tool.

The Distributions tab contains native prepared and selected values with counts, corrected/eligible areas, N_A, and available signed N_V/volume values. Select contiguous prepared rows and choose a group to apply exact legacy labels or explicit modern half-open bin ranges. Raw legacy memberships and method-specific diagnostics are in Details. Log plots omit nonpositive/unavailable values only visually; tables retain them.

Modern multi-group analysis requires explicit `group:start:stop` segments; transition numbers alone are rejected. Group IDs retain coarse-to-fine calibration ordering, but ownership of small/large bins is chosen explicitly, not inferred from that order. Minimum detection and maximum reliability remain `None` when unspecified. Measurements can be inspected even when missing detection limits block N_A or when a composite plan is not ready. Reconstruction requires separate selection of **No 3D size classes above the selected upper edge**.

Setup schema 2 saves independent method settings, editable drafts, stable image/source-key assignments, and referenced image IDs. Schema-1 null inactive-method fields no longer become the text `None`. Future schemas and malformed mappings are reported, not silently treated as completed runs. Save Setup stores configuration without running science; Save Project persists it using existing atomic project I/O. Reopening restores configuration, not a completed calculation.

Captured jobs retain settings, project/session and accepted input identities. Inclusion, calibration and reacceptance changes mark results stale and reject late completions; Run captures fresh inputs. Draft-only edits and display renaming do not change scientific identity. Legacy preparation keys omit display/list order and unrelated project revisions. Selection, normalization, categories and shape summaries reuse canonical prepared results. Calculation/render failures retain earlier results and identify the failed method/stage.

Regression coverage is in `tests/test_sample_analysis.py` and the live `test_analysis_settings_workers_and_native_rendering` / `test_analysis_explicit_modern_plan_and_cancellation` tests. It includes both perimeter renders, direct API result checks, manual raw membership, normalization/shape preparation-call counts, settings disk round trips, asymmetric group ownership, explicit reconstruction consent, both Compare partial-success directions, cancellation, reacceptance and stale completion. Local populated screenshots include `analysis-distributions.png`, `analysis-manual-cutoffs.png`, `analysis-comparison.png`, `analysis-validation-error.png`, and plots at both window/font settings.

The Brief 21a corrections were pushed as `5afb74e76130bf7bb532c67e09af32efcd0a0d66` ("fixins"). Hosted [run 43367128530](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43367128530) passed all six jobs: lint, Linux/Windows Python 3.11/3.12 unit tests, and Windows Python 3.12 live Tk. This baseline still contained the saved-setup and comparison-provenance defects corrected in Brief 21b below. Earlier foundation commit `025ed6dd64db63477789188ea463b6f471d9d22b` had [run 43363606911](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43363606911): lint and all four unit jobs passed, but the Windows live-Tk job failed after its 10-minute workflow-test timeout.

Recorded Brief 21a local validation: lint passed; unit discovery passed (676 discovered, 670 executed, 6 live tests skipped). A separate live-Tk run passed all 6 live tests with no skips. Populated plot captures were visually checked after fixing owned-window foreground capture; these are not complete OS-DPI certification.

## Brief 21b corrections (pending acceptance)

- Saved setup: `core/sample_analysis.py::normalize_analysis_setup` copies historical records, normalizes only schema-1 missing/null inactive method payloads, preserves active settings and meaningful unspecified limits, and validates canonical schema 2. Restore, Save Setup, and Run use this common baseline. Unknown versions, active null payloads, and malformed method payloads remain explicit errors. Tests cover both historical method directions, Save Setup before Run, successful dispatch, switching defaults, and disk save/reopen without restoring calculations.
- Comparison provenance: frozen `CapturedAnalysisRequest` and `MethodResultEnvelope` records retain settings, project/session identity, accepted inputs and a unique request ID. Current comparisons render only their own successful sides. A visible status on every result tab identifies failed sides. The result selector exposes earlier successes separately as **Previous successful result**, with their captured metadata and view-specific stale status; no old rows/curves are borrowed by a failing current side. These envelopes are session-only, not durable history.
- Rollback/lifecycle: failed rendering restores the selected data, provenance and selection together. Stale completion cannot replace a selected earlier result. Operation diagnostics are tied to the input identity at which they occurred, so a subsequent reacceptance can still mark the viewed result stale. The broad workflow smoke explicitly asserts its expected `binned_selection` area1 diagnostic instead of accepting an arbitrary success/failure.
- Regression evidence: `test_schema1_null_method_setup_restores_runs_and_saves` and `test_comparison_current_and_previous_provenance_are_separate` exercise current and prior views, both partial-failure directions, both failures/successes, table values, plotted legends/data, metadata, renderer rollback and stale completion. Screenshots `analysis-21b-current-partial-failure.png` and `analysis-21b-previous-success.png` were captured and visually inspected.

Brief 21b was pushed as `0cd4ac85b155cbfbef01220cfb6047ff947e4b12` ("b side"). Recorded local gates passed: Ruff, focused analysis/project tests (36), full unit discovery (680 discovered, 672 executed, 8 live tests skipped), and all 8 separately executed live tests. Hosted [run 43368913949](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43368913949) passed lint and all four unit jobs, but [the Windows/Python 3.12 live job](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43368913949/job/131699882497) failed. Brief 21c addresses its presentation failure below; no complete hosted acceptance is claimed for Brief 21b.

## Brief 21c layout correction (pending hosted acceptance)

The result notebook now occupies the expanding weighted grid area. First entry to Plot collapses setup and its secondary action toolbar; **Show setup / Hide setup** reopens or hides them without changing drafts, requests or science. Run, Cancel, setup toggle and Back to preparation stay in the primary row, with the result selector below. Setup scrolls and its height is constrained to preserve useful result space when reopened. The minimum window size and chosen fonts are unchanged.

The sample heading contains only a width-fitted name and included-image count/binary scope. Full names, images, calibrations, request IDs and settings remain in Details. Current/previous identity, stale state and per-method outcomes remain visible above every result tab. Labels wrap to available width through coalesced, value-guarded resize callbacks; long operational status text is limited to two visible lines with scrolling rather than consuming plot space.

`test_analysis_results_focused_layout_preserves_state` covers populated Original, Modern and Compare success, partial failure, both failures, and a separately selected prior success with changed inputs. Each is checked at 1280x800 and 1400x900 with normal/doubled named fonts, both collapsed and reopened setup (48 measured layouts). Checks preserve edits, envelope identity and provenance, verify keyboard access and unchanged preparation-call counts, and require at least 240 canvas pixels and 120 axes pixels. The original greater-than-100 assertion remains in `test_analysis_settings_workers_and_native_rendering`.

Every layout assertion logs `ANALYSIS_LAYOUT` JSON with state, requested/actual size, font scale, Tk scaling, plot width/height and setup visibility. An owned-window screenshot is captured before assertions and cleanup, including failing states. Screenshots use `analysis-21c-{state}-{width}x{height}-font{scale}x.png`; doubled-font current Compare and previous-inputs-changed captures were visually inspected for readable axes/legends and clear identity/stale distinctions.

Local measurements at Tk scaling 1.3335775335775335: results-focused canvas heights were 485-719 pixels across the six states; reopened setup retained at least 245 pixels. At 1280x800/doubled fonts, long-status current success/failure plots measured 485 pixels, and the separately selected stale prior result measured 517 pixels. These are measured local results, not predictions of hosted font/DPI behavior.

The reviewed hosted failure reported a 70-pixel plot in `test_analysis_settings_workers_and_native_rendering`. Its exact size/font iteration was not identified in the provided log evidence and is not inferred from local screenshots. New per-iteration diagnostics are intended to resolve that ambiguity on the corrected hosted run. Public job pages confirm failure but require sign-in for detailed logs.

Brief 21c was pushed as `db70a769864b5bb8c1ddaf59cf6057494318d73a` ("more fixin"). Recorded local checks passed: Ruff, unit discovery (681 discovered, 672 executed, 9 live tests skipped), and all 9 separately executed live tests. Hosted [run 43370370979](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43370370979) passed lint and all four unit jobs, but [the Windows GUI job](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43370370979/job/131704518570) failed actual-size equality in two tests: requested 1280x800, actual 1028x749, with plots of 536/568 pixels. This is not the earlier 70-pixel regression and does not establish completion of the full hosted matrix. The exact desktop/WM constraint needs the geometry diagnostics below.

## Brief 21d explicit display coverage (pending hosted gates)

CI now declares two distinct tracks without removing Windows GUI tests:

- **Windows available display**, `PYRO_FOAMS_GUI_DISPLAY_MODE=available`: derive client-size targets from measured work area, native decorations and WM maximum, with the supported 980x640 minimum. Preserve normal/doubled fonts, all outcomes, open/closed setup and the nine scientific/migration/provenance/lifecycle tests. Actual-size equality is still required against these declared targets. Duplicate size targets on a small desktop are reported once, not mislabeled as the two full review sizes.
- **Linux exact-size display**, `PYRO_FOAMS_GUI_DISPLAY_MODE=exact`: run the same tests at both original 1280x800/1400x900 sizes on a configured 1920x1200, 96-DPI Xvfb display with Openbox, Tk, screenshot and X11 dependencies. A bounded `_NET_SUPPORTING_WM_CHECK` readiness probe requires a window manager before testing focus. Exact mode fails if target client geometry is unavailable; it never silently clamps targets.

The harness settles mapped client geometry through a bounded Tk event loop, not arbitrary sleeps. Requests are positioned at the measured work-area origin. JSON artifacts record platform/Python/Tk versions, screen and virtual-root dimensions, Tk scaling, WM min/max, requested/actual client sizes, client bounds, Windows decorated bounds/work area, focus, screenshot dimensions/scope and matrix state/font scale. Mismatches record whether the target exceeds reported WM/work-area limits. These distinguish a measured constraint from an unexplained settled mismatch; no root cause is inferred solely from the old 1028x749 result.

Owned-window PNGs are captured before assertions and cleanup. Windows captures include decorated bounds; other platforms explicitly record client capture scope when decorated bounds are unavailable. Screenshot dimensions and on-screen bounds are checked; cropped diagnostics are marked incomplete and cannot be accepted as visual coverage. Available-mode filenames are prefixed `available-` and use actual tested dimensions. Both CI tracks upload `display-*.json` and PNGs, including failures. Existing greater-than-100, 240-pixel canvas and 120-pixel axes requirements remain unchanged.

Local Windows/Python 3.11 evidence: Ruff passed; unit discovery passed (683 discovered, 674 executed, 9 live tests skipped). All nine live tests passed in exact mode on the measured 3440x1440 primary screen (work area 3440x1392; Tk scaling 1.3335775335775335), exercising both original sizes and font scales. All nine also passed with an explicitly simulated native WM limit of 1008x689 on that otherwise large desktop. This simulation is not hosted Windows desktop coverage. Its analysis plots retained at least 374 pixels collapsed and 245 pixels with setup open; complete 1024x728 decorated screenshots were checked. Product layout did not require changes.

Brief 21d was pushed as `c006a073b03139036298a0edb801b325c5cb8d2b` ("fix"). Hosted [run 43373538516](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43373538516) passed lint, all four unit jobs, and Windows available-display GUI coverage. Review evidence records actual 1008x681 Windows clients and successful Linux analysis-layout matrices at both original sizes/font scales. The Linux exact-display job still failed the broad workflow's reverse-Tab assertion; it did not complete the full GUI gate. Both display tracks remain required.

## Brief 21e reverse navigation (pending hosted verification)

Preparation controls, the image canvas and participating scrollbars retain their widget-local Tab/Shift-Tab handlers. On X11 only, `ISO_Left_Tab` is now bound to the existing reverse handler, which returns `break`; no global key interception or new focus order is introduced. `_preparationFocusOrder` uses ttk's state API for ttk widgets, including scrollbars that have no `state` configuration option, while preserving Canvas state handling.

Observed local Windows event: generated Shift-Tab delivered `keysym=Tab`, `keycode=9`, `state=1`. Binding tags were widget, `TButton`/`Canvas`/`TScrollbar`, toplevel, and `all`; the widget binding called `_onPreparationShiftTab` and consumed the event. Add Images and the image canvas each reached Save Project with one actual focus transition. Visible scrollbar traversal also produces a `NotifyNonlinearVirtual` notification for the ancestor canvas followed by `NotifyNonlinear` for the focused child; these are logged separately rather than miscounted as two transitions.

The regression dispatches real Tk key events, records the delivered keysym/modifiers, applicable binding scripts/tags, raw focus details and final target in the existing JSON artifacts, and asserts one actual transition. X11 runs both the existing Shift-Tab simulation and native `ISO_Left_Tab`; Windows retains its existing simulation. Ordinary predecessors, disabled-control skipping, focused-control visibility and visible vertical/horizontal scrollbars are checked at normal/doubled fonts. A reversible one-group-per-row overflow fixture exercises actual scrollbar bindings without retaining layout edits or changing the user's font. The broad test still continues to batch, analysis, accepted export and project reopen.

The prior hosted Linux failure did not record its delivered keysym, so the ISO_Left_Tab diagnosis is not claimed as an observed X11 fact yet. The missing native binding is corrected and the next hosted JSON will establish delivery/binding order. Local Linux execution remains unavailable on this Windows host.

Brief 21e was pushed as `dc61136341757b7853c65386edd70fbba7bb833a`. Recorded local validation passed Ruff, unit discovery (683 discovered, 674 executed, 9 live tests skipped), and the GUI module's 11 tests (9 live plus 2 policy). Hosted [run 43376334915](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43376334915) passed lint and all four unit jobs. Both Python 3.12 GUI jobs failed during root destruction and then reported cascading font errors, despite passing keyboard assertions; their complete acceptance remains open. Review identified the probe callback ownership mismatch addressed below.

## Brief 21f probe ownership (accepted)

The keyboard diagnostic probe is now explicitly registered through `self.root.bind_class` and removed through `self.root.deletecommand`. [CPython 3.12.10's tkinter source](https://github.com/python/cpython/blob/v3.12.10/Lib/tkinter/__init__.py) routes class binding registration through the root; deleting through a child can leave a root-tracked name that root destruction later tries to delete again. Registration and deletion now share one owner on both supported versions.

Both callback handles start as `None` before `try`. Cleanup restores source bindtags, removes the temporary probe script before deleting its successfully registered callback, restores original FocusIn scripts, and removes the separately root-owned focus callback. Partial registration failures preserve their original exception. No private callback lists or tkinter default-root state are cleared or reset.

`test_keyboard_probe_cleanup_allows_fresh_root_fonts` exercises an injected registration failure, repeated real probe creation/cleanup on child controls, exact tag/script restoration, normal `root.destroy`, then creation of a fresh root with working implicit/explicit TkDefaultFont lookups. Normal teardown propagates Tcl errors when destroying live roots. A Tcl window-command existence check avoids operating on the root after the broad workflow has already closed it intentionally; it does not catch or suppress a live-root destruction failure.

Local Windows/Python 3.11 validation: Ruff passed; unit discovery passed (684 discovered, 674 executed, 10 live tests skipped); all 12 GUI-module tests passed separately (10 live plus 2 policy). The new ownership regression, broad close/reopen workflow and setup-migration test also passed in that explicit order in one process. Existing navigation, single-transition, provenance, layout and both CI display modes are unchanged.

Brief 21f was pushed as `e3d752ed539bf3bb302a077d304878a1da082b1a`. Hosted [run 43378658856](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/43378658856) passed all seven jobs: lint, four unit jobs, Windows available-display GUI and Linux exact-display GUI on Python 3.12. The callback-cleanup/close-reopen/migration sequence also passed independent local review. This closes the integration/callback correction stage, not full original-FOAMS scientific readiness.

## Live GUI test

On a display-capable Windows host, run the committed widget-level smoke and capture empty and populated workspace screenshots at both sizes and font settings:

```powershell
$env:PYRO_FOAMS_LIVE_TK = "1"
$env:PYRO_FOAMS_GUI_DISPLAY_MODE = "exact"
$env:PYRO_FOAMS_GUI_ARTIFACTS = "artifacts/gui-smoke"
python -m unittest -v main.tests.test_sample_project_gui
```

The test drives real workspace and processing-window buttons, delays batch computation to verify Tk timer responsiveness, checks accepted-input export routing, draft file round-trips and partial failures, cancellation-safe cleanup, keyboard traversal, and layout bounds. Screenshots include `workspace_1280x800_font1x.png`, `workspace_1280x800_font2x.png`, `workspace_1400x900_font1x.png`, `workspace_1400x900_font2x.png`, populated workspace captures, and the analysis captures above. Use explicit `available` mode on a constrained Windows desktop; its measured sizes must not be reported as exact-size coverage. GitHub Actions now has separate Windows-available and Linux-exact Python 3.12 jobs, uploading JSON and PNG evidence. Run without `PYRO_FOAMS_LIVE_TK=1` only for discovery; live tests will be skipped, which is not GUI acceptance.

Commit `4928e03f3844919ded6716d0f93075174e530ec9` passed hosted run [42262702398](https://github.com/jsoteloflores/PyRo-FOAMS/actions/runs/42262702398): lint, all four Linux/Windows Python 3.11/3.12 unit jobs, and the Windows Python 3.12 live-Tk job succeeded. The GUI job uploaded artifact `windows-live-tk-gui-smoke` (artifact ID `13526245699`), containing the screenshots listed above.

Earlier run `42244733714` stalled during dependency installation for more than 54 minutes. Run `42259395489` did not complete its GUI step; local reproduction identified an unmocked standalone-export success dialog. The test now mocks that dialog and captures Tk stderr as a failure; the passing run above verifies the correction. Same-real-image comparison against MATLAB FOAMS remains future work; no scientific formulas changed.
