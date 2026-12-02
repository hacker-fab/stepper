"""Compare camera-map tiling runs side by side, from their run folders (src/map_runs/run_*, or .zip of one).

    python tools/compare_runs.py RUN_A RUN_B [...] [--csv out.csv]     (or drag the folders onto compare_runs.bat)

Made for A/B tests such as "with the stage calibration" vs "without it" on two parts of the same chip.  Every
number comes from what the run folder recorded; nothing is re-measured.  Per run:

* mode           stage coordinates (stage calibration on or off) and focus mode, from run_log.txt
* map            photos, overlaps matched by picture (the rest fell back on the stage), camera scale per stage axis
* first photo    tile placement error at each tile's first photo: how far the stage alone landed (open loop)
* final          tile placement error when the closed-loop check let the tile expose
* photos / tile  how many photos the check needed; map-photo disagreement under the tiles (stitching error)
* time           per map photo, per tile (check + exposure), waiting on the user

The final error is measured by the same camera matching that corrects the stage, so it cannot show an error of
the matching itself; that needs the developed pattern (or the latent vision check).
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import statistics
import sys
import zipfile
from dataclasses import dataclass, field
from typing import Dict, List, Optional

import numpy as np


class RunFiles:
    """Reads files of one run folder, or of a .zip holding one (the folder may sit one level down)."""

    def __init__(self, path: str):
        self.path = path
        self.zip: Optional[zipfile.ZipFile] = None
        self.prefix = ""
        if path.lower().endswith(".zip"):
            self.zip = zipfile.ZipFile(path)
            logs = [n for n in self.zip.namelist() if n.endswith("run_log.txt")]
            self.prefix = logs[0][: -len("run_log.txt")] if logs else ""

    def name(self) -> str:
        base = self.prefix.rstrip("/").split("/")[-1] if self.zip else os.path.basename(os.path.normpath(self.path))
        return base or os.path.basename(self.path)

    def text(self, rel: str) -> Optional[str]:
        try:
            if self.zip is not None:
                return self.zip.read(self.prefix + rel).decode("utf-8", "replace")
            with open(os.path.join(self.path, rel), encoding="utf-8", errors="replace") as f:
                return f.read()
        except (KeyError, OSError):
            return None

    def list(self, rel_dir: str) -> List[str]:
        if self.zip is not None:
            p = self.prefix + rel_dir.rstrip("/") + "/"
            return sorted(n[len(p):] for n in self.zip.namelist() if n.startswith(p) and "/" not in n[len(p):] and n != p)
        d = os.path.join(self.path, rel_dir)
        return sorted(os.listdir(d)) if os.path.isdir(d) else []


@dataclass
class Tile:
    name: str
    aligned: bool
    errors: List[float]  # tile placement error at each photo, um
    refs_differ: List[float]
    stage_s: Optional[float] = None
    pattern_s: Optional[float] = None


@dataclass
class Run:
    name: str
    mode: str = "unknown (older run: not recorded)"
    focus: str = "unknown"
    start_matrix: str = ""
    map_photos: int = 0
    overlaps: int = 0
    overlaps_matched: int = 0
    scale_um_per_px: Optional[tuple] = None
    map_photo_s: Optional[float] = None
    waiting_s: Optional[float] = None
    tiles: List[Tile] = field(default_factory=list)


STEP_RE = re.compile(r"step \d+: .*?error ([\d.]+) um.*?(?:refs differ ([\d.]+) um)?\]?\s*$")


def parse_tile(name: str, text: str) -> Tile:
    lines = text.splitlines()
    aligned = bool(lines) and lines[0].startswith("ALIGNED")
    errors, refs = [], []
    stage_s = None
    for line in lines:
        m = STEP_RE.search(line.strip())
        if m:
            errors.append(float(m.group(1)))
            if m.group(2):
                refs.append(float(m.group(2)))
        m = re.search(r"~([\d.]+) s of stage time", line)
        if m:
            stage_s = float(m.group(1))
    return Tile(name, aligned, errors, refs, stage_s)


def scale_from_map(data: dict) -> Optional[tuple]:
    """um per photo px along stage x and y, fitted to every photo of the map (as in Progress Report 2)."""
    try:
        keys = [k for k in data["positions_px"] if k in data["stage_um"]]
        s = np.array([data["stage_um"][k] for k in keys], float)
        p = np.array([data["positions_px"][k] for k in keys], float)
        coef, *_ = np.linalg.lstsq(np.c_[s, np.ones(len(s))], p, rcond=None)
        m = coef[:2].T  # px = m @ stage
        return tuple(float(1.0 / np.linalg.norm(m[:, i])) for i in (0, 1))
    except Exception:  # noqa: BLE001 - an incomplete map just leaves the column empty
        return None


def read_run(path: str) -> Run:
    f = RunFiles(path)
    run = Run(f.name())
    log = f.text("run_log.txt") or ""
    for line in log.splitlines():
        if "stage coordinates:" in line:
            run.mode = line.split("stage coordinates:", 1)[1].strip()
        elif "focus:" in line:
            run.focus = line.split("focus:", 1)[1].strip()
        elif "starting camera vs stage:" in line:
            run.start_matrix = line.split("starting camera vs stage:", 1)[1].strip()
    raw = f.text("1_map/map_data.json")
    if raw:
        data = json.loads(raw)
        pairs = data.get("pairs", [])
        run.map_photos = len(data.get("positions_px", {}))
        run.overlaps = len(pairs)
        run.overlaps_matched = sum(1 for p in pairs if not p.get("estimated", False))
        run.scale_um_per_px = scale_from_map(data)
    timing = f.text("timing.txt") or ""
    patterning: Dict[int, float] = {}
    for line in timing.splitlines():
        m = re.search(r"map: photos: [\d.]+ s\s+\((\d+) photos, ([\d.]+) s each", line)
        if m:
            run.map_photo_s = float(m.group(2))
        m = re.search(r"patterning tile (\d+): ([\d.]+) s", line)
        if m:
            patterning[int(m.group(1))] = float(m.group(2))
        m = re.search(r"waiting for the user: ([\d.]+) s", line)
        if m:
            run.waiting_s = float(m.group(1))
    names = [n for n in f.list("3_align") if re.fullmatch(r"tile\d+\.txt", n)]
    for n in sorted(names, key=lambda n: int(re.findall(r"\d+", n)[0])):
        t = parse_tile(n[:-4], f.text("3_align/" + n) or "")
        t.pattern_s = patterning.get(int(re.findall(r"\d+", n)[0]))
        run.tiles.append(t)
    return run


def fmt(v: Optional[float], unit: str = "", nd: int = 2) -> str:
    return "-" if v is None else f"{v:.{nd}f}{unit}"


def med(vals: List[float]) -> Optional[float]:
    return statistics.median(vals) if vals else None


def summary_rows(runs: List[Run]) -> List[List[str]]:
    rows = [["Measure"] + [r.name for r in runs]]

    def row(label, fn):
        rows.append([label] + [fn(r) for r in runs])

    row("Stage coordinates", lambda r: r.mode)
    row("Focus", lambda r: r.focus)
    row("Map photos", lambda r: str(r.map_photos) if r.map_photos else "-")
    row("Overlaps matched", lambda r: f"{r.overlaps_matched} of {r.overlaps}" if r.overlaps else "-")
    row("Camera scale x / y (um/px)",
        lambda r: "-" if not r.scale_um_per_px else f"{r.scale_um_per_px[0]:.3f} / {r.scale_um_per_px[1]:.3f}")
    row("Map photo disagreement under tiles, median",
        lambda r: fmt(med([d for t in r.tiles for d in t.refs_differ]), " um"))
    row("Tiles checked (exposed)", lambda r: f"{len(r.tiles)} ({sum(t.aligned for t in r.tiles)} within limit)")
    row("First-photo error, median (stage alone)", lambda r: fmt(med([t.errors[0] for t in r.tiles if t.errors]), " um"))
    row("First-photo error, worst", lambda r: fmt(max([t.errors[0] for t in r.tiles if t.errors], default=None), " um"))
    row("Final error, median (closed loop)", lambda r: fmt(med([t.errors[-1] for t in r.tiles if t.errors]), " um"))
    row("Final error, worst", lambda r: fmt(max([t.errors[-1] for t in r.tiles if t.errors], default=None), " um"))
    row("First correction removed", lambda r: fmt(med([100 * (1 - t.errors[1] / t.errors[0]) for t in r.tiles
                                                        if len(t.errors) > 1 and t.errors[0] > 0]), " %", 0))
    row("Photos per tile, mean", lambda r: fmt(statistics.mean([len(t.errors) for t in r.tiles]) if r.tiles else None, "", 1))
    row("Time per map photo", lambda r: fmt(r.map_photo_s, " s", 1))
    row("Time per tile (check + UV), median", lambda r: fmt(med([t.pattern_s for t in r.tiles if t.pattern_s]), " s", 1))
    row("Waiting on the user", lambda r: fmt(r.waiting_s, " s", 0))
    return rows


def tile_rows(runs: List[Run]) -> List[List[str]]:
    rows = [["Run", "Tile", "Error at each photo (um)", "Photos", "Map photos disagree (um)", "Within limit"]]
    for r in runs:
        for t in r.tiles:
            rows.append([r.name, t.name, " -> ".join(f"{e:.2f}" for e in t.errors), str(len(t.errors)),
                         fmt(med(t.refs_differ)), "yes" if t.aligned else "NO"])
    return rows


def markdown(rows: List[List[str]]) -> str:
    out = ["| " + " | ".join(rows[0]) + " |", "|" + " --- |" * len(rows[0])]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("runs", nargs="+", help="run folders (or .zip files of them)")
    ap.add_argument("--csv", help="also write the summary table to this CSV file")
    a = ap.parse_args(argv)
    runs = [read_run(p) for p in a.runs]
    summary = summary_rows(runs)
    print(markdown(summary))
    print()
    print(markdown(tile_rows(runs)))
    print("\nFinal errors are measured by the camera matching that also corrects the stage; an independent check "
          "needs the developed pattern (or the latent vision check).")
    if a.csv:
        with open(a.csv, "w", newline="", encoding="utf-8") as fh:
            csv.writer(fh).writerows(summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
