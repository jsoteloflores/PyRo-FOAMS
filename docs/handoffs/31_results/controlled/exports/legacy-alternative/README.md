# Selected Analysis Run

This bundle exports one captured physical sample and run, not current project drafts.
Original and Modern populations, denominators and grids are not interchangeable.
CSV is UTF-8, comma separated, with binary64 round-trip precision. Null values are
empty with availability/reason fields; real zero and signed inverse values remain numeric.
Original distribution labels have no invented edges. Duplicate labels retain distinct
row ordinals. Modern nesting issues density selections, not an Original raw-object selection.
Reconstruction disabled is unavailable, not zero. Canonical TSV/sidecar files, when
available, are preserved byte-for-byte under original_compatible, not tidy CSV tables.
Full keys, grains, foreign keys and units are in data_dictionary.json.
Table/export projection contract 2 uses explicit public-field mappings. Shape
summary, threshold/histogram and per-metric validity populations are distinct.
For source run schema 1, tidy tables are reprojected from retained native data
without running science; run.json and original_compatible remain unchanged.
The manifest identifies both source_run_schema and table_projection_schema.
Inverse Saltykov runs additionally export inverse_kde.csv (the original KDE
evaluation grid), inverse_grid.csv (KDE reevaluated on the inverse grid and
the inferred 3D curve), inverse_objects.csv (radii and local bandwidths by
accepted identity), and inverse_fields.csv (full-field sampled exposure).
All coordinates and intensities are canonical mm units. Unsupported parent
cells and unavailable reconstructions are blank, not zero. Each supported 3D
cell's abundance is its density times width; summing these cells reproduces
the reported supported abundance. The inferred 3D curve is not a measured
section distribution and is not interchangeable with native class totals.

## Join example (standard library only)

```python
import csv
from pathlib import Path

def joined_objects(folder, method_id):
    folder = Path(folder)
    def rows(name):
        with (folder / name).open(encoding="utf-8", newline="") as handle:
            return list(csv.DictReader(handle))
    image_keys = ("project_id", "run_id", "image_id", "snapshot_id")
    images = {tuple(row[key] for key in image_keys): row for row in rows("images.csv")}
    memberships = {}
    for row in rows("group_images.csv"):
        if row["method_id"] == method_id:
            key = tuple(row[field] for field in image_keys)
            if key in memberships:
                raise ValueError("Multiple groups for an image; do not multiply object rows")
            memberships[key] = row
    for object_row in rows("objects.csv"):
        if object_row["method_id"] == method_id:
            key = tuple(object_row[field] for field in image_keys)
            yield object_row, images[key], memberships[key]

external_rows = list(joined_objects("sample_a", "modern"))
external_rows.extend(joined_objects("sample_b", "modern"))
# Stable project/run IDs keep samples separate; no cross-method/bin aggregation.
```
