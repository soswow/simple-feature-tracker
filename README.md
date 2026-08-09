# Simple Feature Tracker

Desktop app for tracking features across a folder of image frames using OpenCV template matching (object window + search window), with a PySide6 UI.

| App in action | Research from exported CSV |
| --- | --- |
| ![Simple Feature Tracker UI tracking points on a landspeeder plate](docs/app-screenshot.png) | ![Google Sheets chart of Y-per-frame motion from exported tracks](docs/sheets-graph.png) |

## Features

- Open a folder of frames (PNG/JPEG/TIFF/…)
- Click once to place a feature (solid object rect + dashed search rect)
- Adjust feature size and search size per feature or as defaults for new ones
- Track one frame at a time, or through the whole sequence
- Track all features in one go
- Manual placement when auto-track fails (used as a seed for later tracking)
- Trajectory overlay: previous locations as dots connected by a dotted line
- Reset one feature or all features
- Save/load project JSON
- Export CSV: one row per frame; for each feature: absolute `X`/`Y`, `X/Y from first` (delta from first tracked sample), and `X/Y per frame` (delta from previous tracked sample ÷ frame gap)

## Requirements

- Python 3.10+ (tested with 3.14)
- macOS / Windows / Linux with a desktop display

## Install

```bash
cd simple-feature-tracker
python3 -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pip install -e .
```

## Run

```bash
source .venv/bin/activate
python -m feature_tracker
```

Optional launch args:

```bash
python -m feature_tracker --frames-dir /path/to/frames
python -m feature_tracker --project /path/to/project.json
```

Or after editable install:

```bash
feature-tracker
```

## Workflow

1. **File → Open Frames Folder…** and pick a directory of sequentially named images.
2. **Select a feature** in the list, then click the image to place or correct it on the **current** frame (works even several frames after a lost track). With nothing selected (`Esc` / Deselect), click adds a new feature. `Shift+click` always adds a new feature.
3. Tune **Feature size** / **Search size** in the right panel (keep search larger than the feature).
4. Use **Track one** (`T`) / **Track all** (`Shift+T`) relative to the **current frame**: if this frame already has a point, tracking continues to the next; if you scrubbed past a gap, Track one tries to fill **this** frame (search still centered on the last known point). Lookahead tries later frames on miss without widening the dashed search rect. Use **Cancel** to stop early.
5. If tracking still fails, scrub to a later frame where the feature is visible, keep it selected, click to place manually, then continue tracking. Use **Clear this frame** / **Clear from here** (or `Backspace` / `Shift+Backspace`) to drop a wrong detection and everything after it before re-tracking.
6. **File → Export CSV…** when done.

### Shortcuts

| Key | Action |
|-----|--------|
| `←` / `→` | Previous / next frame |
| `Esc` | Deselect feature (click then adds a new one) |
| `Backspace` | Clear selected feature on current frame |
| `Shift+Backspace` | Clear selected feature from current frame onward |
| `T` | Track selected feature one step |
| `Shift+T` | Track selected feature through remaining frames |
| `F` | Fit image in view |
| Space + drag / middle-mouse drag | Pan |
| Scroll wheel / trackpad | Zoom |

## Tracker settings

| Setting | Meaning |
|---------|---------|
| **Min confidence** | Reject matches below this score (0–1 for normalized methods) |
| **Match method** | OpenCV `matchTemplate` method (`TM_CCOEFF_NORMED` recommended) |
| **Template update** | `fixed` = always match the original/manual template; `rolling` = refresh template from the last good frame |
| **Lookahead frames** | If the target frame misses, try the next k frames using the **same** search window (does not expand outside the dashed rect) |
| **Grayscale** | Convert frames to gray before matching (usually more stable) |
| **Gaussian blur** | Light blur to reduce noise |
| **CLAHE** | Local contrast equalization for uneven lighting |
| **Subpixel peak** | Parabolic refinement of the correlation peak |
| **Stop on fail** | Halt forward tracking when confidence drops below threshold |

Coordinates in the UI and CSV are **pixel centers** of the feature rectangle (origin at the top-left of the image).

CSV columns per feature:

| Columns | Meaning |
|---------|---------|
| `<name> X` / `<name> Y` | Absolute position |
| `<name> X from first` / `<name> Y from first` | Offset from that feature’s first tracked frame |
| `<name> X per frame` / `<name> Y per frame` | `(current − previous) / frame_gap` from the previous tracked frame (blank on the first sample) |

## Project file

Projects are JSON with `framesDir`, `frameNames`, `defaults`, and `features` (each with sizes and per-frame points). Re-opening a project refreshes the frame list from disk.

## Related tools

If you only need results and not a custom app, [Kinovea](https://www.kinovea.org/) provides a similar object/search window tracker for video.

## License

Hobby project — use freely.
