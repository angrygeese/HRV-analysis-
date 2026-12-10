from io import StringIO
from pathlib import Path

import numpy as np
import pandas as pd

from modules.figures import FigureCardiorhythmogram, FigurePulsogram, FigureScatter
from modules.logs import LogsMixIn
from modules.reports import PowerSpectrumReport, StatisticalReport, StressStateReport
from modules.sources import Source


class HrvPipeline(LogsMixIn):
    """Performs analysis of heart rate variability."""

    NN_LEN_MIN = 300
    NN_LEN_MAX = 2000
    NN_RATIO = 0.2

    def __init__(self, source: Source, output_dir: Path | str) -> None:
        super().__init__()
        self.source = source
        self.output_dir = Path(output_dir)
        self._stat_reports: list[StatisticalReport] = []
        self._states: list[StressStateReport] = []
        self._spectres: list[PowerSpectrumReport] = []

    @property
    def output_dir(self):
        return self._output_dir

    @output_dir.setter
    def output_dir(self, path):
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
        for interval_idx in range(1, rr_intervals_clean.size):
            current_interval = rr_intervals_clean.iloc[interval_idx]
            last_nn_interval = rr_intervals_clean.iloc[np.where(is_nn_interval_mask)[0].max()]
            if abs(current_interval - last_nn_interval) / last_nn_interval < self.NN_RATIO:
                is_nn_interval_mask[interval_idx] = True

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
        self._extend_log(stat_report.log)
        self._stat_reports.append(stat_report)

        return stat_report

    def _plot_figures(self, sample: pd.Series, stat_report: StatisticalReport):
        FigureScatter(
            data=(sample, stat_report.mo.value, None),
            outpur_dir=self.output_dir,
            name=stat_report.name,  # type: ignore[arg-type]  # `stat_report.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
        ).plot_figure()
        crg = FigureCardiorhythmogram(
            data=(sample, None, None),
            outpur_dir=self.output_dir,
            name=stat_report.name,  # type: ignore[arg-type]  # `stat_report.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
        )
        crg.plot_figure()
        FigurePulsogram(
            data=(sample, crg.y, None),
            outpur_dir=self.output_dir,
            name=stat_report.name,  # type: ignore[arg-type]  # `stat_report.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
        ).plot_figure()

    def _analyze_stress_state(
        self,
        stat_report: StatisticalReport,
    ) -> None:
        stress_state_report = StressStateReport(stat_report)
        self._extend_log(stress_state_report.log)
        self._states.append(stress_state_report)

    def _analyze_power_spectrum(
        self,
        nn_intervals: pd.Series,
        stat_report: StatisticalReport,
    ) -> None:
        power_spectrum_report = PowerSpectrumReport(
            nn_intervals,
            stat_report,
            self.output_dir,
        )
        self._extend_log(power_spectrum_report.log)
        self._spectres.append(power_spectrum_report)

    def _print_summary(self):
        summary = pd.DataFrame(
            {
                "subject": [stat_report.name for stat_report in self._stat_reports],
                "mean": [stat_report.mean.value for stat_report in self._stat_reports],
                "sdnn": [stat_report.sdnn.value for stat_report in self._stat_reports],
                "rmssd": [stat_report.rmssd.value for stat_report in self._stat_reports],
                "stress_index": [
                    stress_state_report.stress_index for stress_state_report in self._states
                ],
                "lf_hf": [
                    (
                        power_spectrum_report.power_spectrum_bands.low_frequency_power
                        / power_spectrum_report.power_spectrum_bands.high_frequency_power
                    )
                    for power_spectrum_report in self._spectres
                ],
                "hurst": [
                    power_spectre_report.hurst_index for power_spectre_report in self._spectres
                ],
                "state": [stress_state_report.state for stress_state_report in self._states],
            }
        ).round(2)
        summary.to_csv(f"{self.output_dir}/hrv_summary.csv", index=False)
        self._log.write("=====  Сводка  =====\n")
        self._log.write(summary.to_string(index=False))
        self._print_log()
        self._dump_log("summary")
        self._reset_log()

    def run(self) -> None:
        """Orchestrates the pipeline."""
        for record in self.source.read_records():
            self._extend_log(self.source.log)
            record_filtered = self._filter_record(record)
            stat_report = self._calculate_statistics(record_filtered)
            self._plot_figures(record_filtered, stat_report)
            self._analyze_stress_state(stat_report)
            self._analyze_power_spectrum(record_filtered, stat_report)
            self._print_log()
            self._dump_log(record.name)
            self._reset_log()
        self._print_summary()
