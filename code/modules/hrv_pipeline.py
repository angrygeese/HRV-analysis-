"""Implements pipeline for analysis of heart rate variability."""

from pathlib import Path

import numpy as np
import pandas as pd

from modules.figures import FigureCardiorhythmogram, FigurePulsogram, FigureScatter
from modules.logs import LogMixin
from modules.reports import PowerSpectrumReport, Reports, StatisticalReport, StressStateReport
from modules.sources import Source


class HrvPipeline(LogMixin):
    """Pipeline for analysis of heart rate variability."""

    NN_LEN_MIN = 300
    NN_LEN_MAX = 2000
    NN_RATIO = 0.2

    def __init__(self, source: Source, output_dir: Path | str) -> None:
        """Initializes pipeline.

        Args:
            source: record(s) containing RR intervals from one subject.
            output_dir: folder to store figures and summary.
        """
        super().__init__()
        self.source = source
        self.output_dir = output_dir
        self._reports: Reports = Reports()

    @property
    def output_dir(self) -> Path:
        """Path to output directory for current run."""
        return self._output_dir

    @output_dir.setter
    def output_dir(self, path: Path | str) -> None:
        self._output_dir = Path(path)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _filter_record(self, rr_intervals: pd.Series) -> pd.Series:
        rr_intervals_clean = rr_intervals[
            (rr_intervals >= self.NN_LEN_MIN) & (rr_intervals <= self.NN_LEN_MAX)
        ]
        self._log.write(f"Удалено выбросов:\t{rr_intervals.size - rr_intervals_clean.size}\n")

        is_nn_interval_mask = np.concat(
            (
                np.ones(1, dtype=bool),
                np.zeros(rr_intervals_clean.size - 1, dtype=bool),
            )
        )
        last_nn_interval_idx = 0

        for interval_idx in range(1, rr_intervals_clean.size):
            current_interval = rr_intervals_clean.iloc[interval_idx]
            last_nn_interval = rr_intervals_clean.iloc[last_nn_interval_idx]
            if abs(current_interval - last_nn_interval) / last_nn_interval < self.NN_RATIO:
                is_nn_interval_mask[interval_idx] = True
                last_nn_interval_idx = interval_idx

        nn_intervals = rr_intervals_clean[is_nn_interval_mask]
        self._log.write(f"Удалено экстрасистол:\t{rr_intervals_clean.size - nn_intervals.size}\n")

        return nn_intervals

    def _calculate_statistics(
        self,
        nn_intervals: pd.Series,
    ) -> StatisticalReport:
        stat_report = StatisticalReport(
            nn_intervals,
            self.output_dir,
        )
        stat_report.generate_report()
        self._extend_log(stat_report.log)
        self._reports.statistics.append(stat_report)

        return stat_report
    def _analyze_stress_state(self) -> None:
        stat_report = self._reports.statistics[-1]
        stress_state_report = StressStateReport(stat_report)
        stress_state_report.generate_report()
        self._extend_log(stress_state_report.log)
        self._reports.states.append(stress_state_report)

    def _analyze_power_spectrum(self, nn_intervals: pd.Series) -> None:
        stat_report = self._reports.statistics[-1]
        power_spectrum_report = PowerSpectrumReport(
            nn_intervals,
            stat_report,
            self.output_dir,
        )
        power_spectrum_report.generate_report()
        self._extend_log(power_spectrum_report.log)
        self._reports.spectres.append(power_spectrum_report)

    def _plot_figures(self, nn_intervals: pd.Series) -> None:
        stat_report = self._reports.statistics[-1]
        power_spectrum_report = self._reports.spectres[-1]

        stat_report.histogram.plot_figure()
        stat_report.autocorrelation_figure.plot_figure()
        power_spectrum_report.power_spectrum.plot_figure()

        nn_intervals_np = np.array(nn_intervals)
        FigureScatter(
            data=(nn_intervals_np[:299], nn_intervals_np[1:300]),
            outpur_dir=self.output_dir,
            name=stat_report.name,
        ).plot_figure()

        timeline_sec = np.concatenate([pd.Series([0.0]), nn_intervals[:-1].cumsum()]) / 1000
        crg = FigureCardiorhythmogram(
            data=(nn_intervals_np, timeline_sec),
            outpur_dir=self.output_dir,
            name=stat_report.name,
        )
        crg.plot_figure()

        FigurePulsogram(
            data=(nn_intervals_np, timeline_sec),
            outpur_dir=self.output_dir,
            name=stat_report.name,
        ).plot_figure()

    def _print_summary(self) -> None:
        summary = pd.DataFrame(
            {
                "subject": [stat_report.name for stat_report in self._reports.statistics],
                "mean": [stat_report.mean.value for stat_report in self._reports.statistics],
                "sdnn": [stat_report.sdnn.value for stat_report in self._reports.statistics],
                "rmssd": [stat_report.rmssd.value for stat_report in self._reports.statistics],
                "stress_index": [
                    stress_state_report.stress_index for stress_state_report in self._reports.states
                ],
                "lf_hf": [
                    (
                        power_spectrum_report.frequency_bands.low_frequency_power
                        / power_spectrum_report.frequency_bands.high_frequency_power
                    )
                    for power_spectrum_report in self._reports.spectres
                ],
                "hurst": [
                    ps_report.hurst_index for ps_report in self._reports.spectres
                ],
                "state": [
                    stress_state_report.state for stress_state_report in self._reports.states
                ],
            }
        ).round(2)
        summary.to_csv(f"{self.output_dir}/hrv_summary.csv", index=False)
        self._log.write("=====  Сводка  =====\n")
        self._log.write(summary.to_string(index=False))
        self._print_log()
        self._reset_log()

    def run(self) -> None:
        """Orchestrates the pipeline."""
        for record in self.source.read_records():
            self._extend_log(self.source.log)
            record_filtered = self._filter_record(record)
            self._calculate_statistics(record_filtered)
            self._analyze_stress_state()
            self._analyze_power_spectrum(record_filtered)
            self._plot_figures(record_filtered)
            self._print_log()
            self._reset_log()
        self._print_summary()
