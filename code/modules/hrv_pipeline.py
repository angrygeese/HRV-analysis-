"""Implements pipeline for analysis of heart rate variability."""

from collections import defaultdict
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

    def _validate_record(self, rr_intervals: pd.Series) -> pd.Series | None:
        if rr_intervals.empty or (rr_intervals.size < self.RECORD_LEN_MIN):
            return None
        return rr_intervals

    def _filter_record(self, rr_intervals: pd.Series) -> pd.Series | None:
        rr_intervals_validated = self._validate_record(rr_intervals)

        if rr_intervals_validated is not None:
            subject_name = str(rr_intervals_validated.name)
            rr_intervals_validated_clean = rr_intervals_validated[
                (rr_intervals_validated >= self.NN_LEN_MIN)
                & (rr_intervals_validated <= self.NN_LEN_MAX)
            ]
            outliers_size = rr_intervals_validated.size - rr_intervals_validated_clean.size
            self._log[subject_name].write(f"Удалено выбросов:\t{outliers_size}\n")

            is_nn_interval_mask = np.concat(
                (
                    np.ones(1, dtype=bool),
                    np.zeros(rr_intervals_validated_clean.size - 1, dtype=bool),
                )
            )
            last_nn_interval_idx = 0
            for interval_idx in range(1, rr_intervals_validated_clean.size):
                current_interval = rr_intervals_validated_clean.iloc[interval_idx]
                last_nn_interval = rr_intervals_validated_clean.iloc[last_nn_interval_idx]
                if abs(current_interval - last_nn_interval) / last_nn_interval < self.NN_RATIO:
                    is_nn_interval_mask[interval_idx] = True
                    last_nn_interval_idx = interval_idx

            nn_intervals = rr_intervals_validated_clean[is_nn_interval_mask]
            extrasystols_size = rr_intervals_validated_clean.size - nn_intervals.size
            self._log[subject_name].write(f"Удалено экстрасистол:\t{extrasystols_size}\n")
            return self._validate_record(nn_intervals)
        return rr_intervals_validated

    def _calculate_metrics(
        self,
        nn_intervals: pd.Series,
    ) -> None:
        subject_name = str(nn_intervals.name)

        stat_report = StatisticalReport(nn_intervals, self.output_dir)
        stress_state_report = StressStateReport(nn_intervals, stat_report)
        power_spectrum_report = PowerSpectrumReport(nn_intervals, stat_report, self.output_dir)

        subject_reports = Reports(stat_report, stress_state_report, power_spectrum_report)
        subject_reports.generate_report()

        self._extend_log(subject_name, subject_reports.log)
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

    def _print_summary(self, filename_prefix: str = "hrv_summary") -> None:
        summary: defaultdict[str, list[str | float | np.float64 | pd.api.typing.NAType]] = (
            defaultdict(list)
        )
        for subject in self._log:
            if subject in self._reports:
                report = self._reports[subject]
                summary["subject"].append(report.statistical.name)
                summary["mean"].append(report.statistical.mean.value)
                summary["sdnn"].append(report.statistical.sdnn.value)
                summary["rmssd"].append(report.statistical.rmssd.value)
                summary["stress_index"].append(report.stress_state.stress_index)
                summary["lf_hf"].append(
                    report.power_spectrum.frequency_bands.low_frequency_power
                    / report.power_spectrum.frequency_bands.high_frequency_power
                )
                summary["hurst"].append(report.power_spectrum.hurst_index)
                summary["state"].append(report.stress_state.state)
            else:
                summary["subject"].append(subject)
                summary["mean"].append(pd.NA)
                summary["sdnn"].append(pd.NA)
                summary["rmssd"].append(pd.NA)
                summary["stress_index"].append(pd.NA)
                summary["lf_hf"].append(pd.NA)
                summary["hurst"].append(pd.NA)
                summary["state"].append(pd.NA)

        self._init_log(filename_prefix)
        self._log[filename_prefix].write("=====  Сводка  =====\n")
        summary_df = pd.DataFrame(summary).round(2)
        summary_df.to_csv(f"{self.output_dir}/{filename_prefix}.csv", index=False)
        self._log[filename_prefix].write(summary_df.to_string(index=False))
        self._print_log(filename_prefix)

    def run(self) -> None:
        """Orchestrates the pipeline."""
        for record in self.source.read_records():
            try:
                subject_name = str(record.name)
                self._init_log(subject_name)
                self._extend_log(subject_name, self.source.log)
                record_filtered = self._filter_record(record)
            except Exception as generic_error:
                print(f"Generic error at log initialization step: {generic_error}")
                continue
            try:
                record_filtered = self._filter_record(record)
            except Exception as generic_error:
                print(f"Generic error at record filtration step: {generic_error}")
                continue
            if record_filtered is not None:
                try:
                    self._calculate_metrics(record_filtered)
                except Exception as generic_error:
                    print(f"Generic error at metrics calculation step: {generic_error}")
                    continue
                try:
                    self._plot_figures(record_filtered)
                except Exception as generic_error:
                    print(f"Generic error at figures plotting step: {generic_error}")
                    continue
            else:
                self._log[subject_name].write(f"{subject_name}:\tnon-valid record")
            self._print_log(subject_name)
        self._print_summary()
