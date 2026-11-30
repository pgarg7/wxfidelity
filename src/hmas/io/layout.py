"""Folder layout of the stage outputs under the results folder.

The names are those of the original analysis (``results/analysis_v1/``), so a folder of stored results can be used
directly as ``paths.results``:

    run_a/per_file/{model}_{init}_{member}.npz   streaming pass (spectra, scores, balance, energy); era5_{init}_m000.npz
    events_a/per_file/, events_a/tc/              extremes, wind, rain and the first-pass cyclone tracker
    events_b/per_file/                            forecast-selected tail calibration
    events_c/per_file/                            out-of-record temperatures, matched within the record
    ensemble_a/per_group/{model}_{init}.npz       ensembles
    consensus_a/per_init/consensus_{init}.npz     shared-error Gram matrices
    genesis_a/tracks/, scores_headline/, sens_*/  cyclone genesis tracks and scores
    maps_a/crops/                                 T2M crops of the six temperature cases
    aggregate_a/, aggregate_b/                    JSON tables
    figures_a/                                    HMAS tables (CSV)
    figures_e/                                    paper figures (PDF, PNG, TIFF, source-data CSV)
    logs/                                         per-stage error logs
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Layout:
    results: Path

    def __post_init__(self):
        object.__setattr__(self, "results", Path(self.results))

    # ------------------------------------------------------------------ stage folders
    @property
    def run_a(self) -> Path: return self.results / "run_a"
    @property
    def run_a_files(self) -> Path: return self.run_a / "per_file"
    @property
    def events_a(self) -> Path: return self.results / "events_a"
    @property
    def events_a_files(self) -> Path: return self.events_a / "per_file"
    @property
    def events_a_tc(self) -> Path: return self.events_a / "tc"
    @property
    def events_b_files(self) -> Path: return self.results / "events_b" / "per_file"
    @property
    def events_c_files(self) -> Path: return self.results / "events_c" / "per_file"
    @property
    def ensemble_groups(self) -> Path: return self.results / "ensemble_a" / "per_group"
    @property
    def consensus_inits(self) -> Path: return self.results / "consensus_a" / "per_init"
    @property
    def genesis(self) -> Path: return self.results / "genesis_a"
    @property
    def genesis_tracks(self) -> Path: return self.genesis / "tracks"
    @property
    def maps_crops(self) -> Path: return self.results / "maps_a" / "crops"
    @property
    def aggregate_a(self) -> Path: return self.results / "aggregate_a"
    @property
    def aggregate_b(self) -> Path: return self.results / "aggregate_b"
    @property
    def figures_a(self) -> Path: return self.results / "figures_a"
    @property
    def figures(self) -> Path: return self.results / "figures_e"
    @property
    def logs(self) -> Path: return self.results / "logs"

    # ------------------------------------------------------------------ record names
    def stream_record(self, model: str, init: str, member: str) -> Path:
        return self.run_a_files / f"{model}_{init}_{member}.npz"

    def era5_record(self, init: str) -> Path:
        return self.run_a_files / f"era5_{init}_m000.npz"

    def genesis_scores(self, setting: str = "headline") -> Path:
        return self.genesis / ("scores_headline" if setting == "headline" else f"sens_{setting}")
