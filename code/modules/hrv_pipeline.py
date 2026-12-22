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

    RECORD_LEN_MIN = 2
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
        self._reports: dict[str, Reports] = {}

    @property
    def output_dir(self) -> Path:
        """Path to output directory for current run."""
        return self._output_dir

    @output_dir.setter
    def output_dir(self, path: Path | str) -> None:
        self._output_dir = Path(path)
        self._output_dir.mkdir(parents=True, exist_ok=True)

    def _filter_record(self, rr_intervals: pd.Series) -> pd.Series | None:
        if rr_intervals.empty or rr_intervals.size < self.RECORD_LEN_MIN:
            return None
        subject_name = str(rr_intervals.name)
        rr_intervals_clean = rr_intervals[
            (rr_intervals >= self.NN_LEN_MIN) & (rr_intervals <= self.NN_LEN_MAX)
        ]
        self._log[subject_name].write(
            f"Удалено выбросов:\t{rr_intervals.size - rr_intervals_clean.size}\n"
        )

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
        self._log[subject_name].write(
            f"Удалено экстрасистол:\t{rr_intervals_clean.size - nn_intervals.size}\n"
        )

        return nn_intervals

    def _calculate_metrics(
        self,
        nn_intervals: pd.Series,
    ) -> None:
        subject_name = str(nn_intervals.name)

        stat_report = StatisticalReport(nn_intervals, self.output_dir)
        stress_state_report = StressStateReport(nn_intervals, stat_report)
        power_spectrum_report = PowerSpectrumReport(nn_intervals, stat_report, self.output_dir)

        subject_reports = Reports(stat_report, stress_state_report, power_spectrum_report)
        self._extend_log(subject_name, *[report.log for report in subject_reports])
        self._reports.update(subject_reports.to_dict())

    def _plot_figures(self, nn_intervals: pd.Series) -> None:
        subject_name = str(nn_intervals.name)
        subject_reports = self._reports[subject_name]

        subject_reports.statistical.histogram.plot_figure()
        subject_reports.statistical.autocorrelation_figure.plot_figure()
        subject_reports.power_spectrum.power_spectrum.plot_figure()

        nn_intervals_np = np.array(nn_intervals)
        FigureScatter(
            data=(nn_intervals_np[:299], nn_intervals_np[1:300]),
            outpur_dir=self.output_dir,
            name=subject_name,
        ).plot_figure()

        timeline_sec = np.concatenate([pd.Series([0.0]), nn_intervals[:-1].cumsum()]) / 1000
        crg = FigureCardiorhythmogram(
            data=(nn_intervals_np, timeline_sec),
            outpur_dir=self.output_dir,
            name=subject_name,
        )
        crg.plot_figure()

        FigurePulsogram(
            data=(nn_intervals_np, timeline_sec),
            outpur_dir=self.output_dir,
            name=subject_name,
        ).plot_figure()

    def _print_summary(self) -> None:
        filename_prefix = "hrv_summary"
        reports = self._reports.values()
        summary = pd.DataFrame(
            {
                "subject": [report.statistical.name for report in reports],
                "mean": [report.statistical.mean.value for report in reports],
                "sdnn": [report.statistical.sdnn.value for report in reports],
                "rmssd": [report.statistical.rmssd.value for report in reports],
                "stress_index": [report.stress_state.stress_index for report in reports],
                "lf_hf": [
                    (
                        report.power_spectrum.frequency_bands.low_frequency_power
                        / report.power_spectrum.frequency_bands.high_frequency_power
                    )
                    for report in reports
                ],
                "hurst": [report.power_spectrum.hurst_index for report in reports],
                "state": [report.stress_state.state for report in reports],
            }
        ).round(2)
        summary.to_csv(f"{self.output_dir}/{filename_prefix}.csv", index=False)
        self._init_log(filename_prefix)
        self._log[filename_prefix].write("=====  Сводка  =====\n")
        self._log[filename_prefix].write(summary.to_string(index=False))
        self._print_log(filename_prefix)

    def run(self) -> None:
        """Orchestrates the pipeline."""
        for record in self.source.read_records():
            subject_name = str(record.name)
            self._init_log(subject_name)
            self._extend_log(subject_name, self.source.log)
            record_filtered = self._filter_record(record)
            if record_filtered is not None:
                try:
                    self._calculate_metrics(record_filtered)
                    self._plot_figures(record_filtered)
                    self._print_log(subject_name)
                except Exception as generic_error:
                    print(f"Generic error after record filtration step: {generic_error}")
                    continue
        self._print_summary()
