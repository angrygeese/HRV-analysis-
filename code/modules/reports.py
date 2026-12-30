"""Implements reports to store and print key metrics."""

import operator
from abc import ABC, abstractmethod
from collections.abc import Iterator
from dataclasses import dataclass, field
from math import inf
from pathlib import Path

import nolds
import numpy as np
import pandas as pd

from modules.figures import (
    FigureAutocorrelation,
    FigureHistogram,
    FigurePowerSpectrum,
)
from modules.logs import LogMixin
from modules.thresholds import Interval, Threshold, Thresholds


class Report(ABC):
    """Defines common logic for report."""

    @abstractmethod
    def generate_report(self) -> None:
        """Generates report."""
        raise NotImplementedError


class NamedReport(Report, LogMixin):
    """Defines common logic for report for named sample."""

    def __init__(self, sample_name: str):
        """Stores sample name and initializes log with it.

        Args:
            sample_name: record containing NN intervals from one subject.
        """
        super().__init__()
        self.name = sample_name
        self._init_log(self.name)


@dataclass
class Statistic:
    """Bounds statistic value to specified label."""

    label: str
    value: float | np.float64


class StatisticalReport(NamedReport):
    """Calculates and stores statistics for current sample."""

    BINS = range(400, 1300, 50)

    def __init__(self, sample: pd.Series, output_dir: Path) -> None:
        """Calculates statistics for given record.

        Args:
            sample: record containing NN intervals from one subject.
            output_dir: folder to store figures.
        """
        super().__init__(str(sample.name))
        self.output_dir = output_dir
        self.mean = Statistic(label="Среднее значение", value=sample.mean())
        self.sdnn = Statistic(label="Среднеквадратическое отклонение SDNN", value=sample.std())
        self.rmssd = Statistic(
            label="Среднеквадратическая разностная характеристика RMSSD",
            value=self.calculate_rmssd(sample),
        )
        self.counts, self.bins = np.histogram(sample, bins=self.BINS)
        self.histogram = FigureHistogram(
            data=(self.counts, self.bins),
            outpur_dir=self.output_dir,
            name=self.name,
        )
        self.autocorrelation = self.calculate_autocorrelation(sample, self.mean.value)
        self.autocorrelation_coef = Statistic(
            label="Автокорреляция, сдвиг 1",
            value=self.autocorrelation[1],
        )
        self.autocorrelation_figure = FigureAutocorrelation(
            data=(self.autocorrelation, np.arange(self.autocorrelation.size)),
            outpur_dir=self.output_dir,
            name=self.name,
        )
        self.cv = Statistic(
            label="Коэффициент вариации",
            value=self.calculate_cv(self.sdnn.value, self.mean.value),
        )
        self.a_mo = Statistic(
            label="Амплитуда моды",
            value=self.calculate_a_mo(self.counts),
        )
        self.mo = Statistic(
            label="Мода",
            value=self.calculate_mo(self.counts, self.bins),
        )
        self.mxdmn = Statistic(
            label="Вариационный размах",
            value=self.calculate_mxdmn(self.counts, self.bins),
        )

    @staticmethod
    def calculate_rmssd(sample: pd.Series) -> np.float64:
        """Calculates root mean square of successive differences (i. e. standard deviation)."""
        return np.float64(((sample.diff().dropna() ** 2).mean()) ** 0.5)

    @staticmethod
    def calculate_autocorrelation(
        sample: pd.Series,
        mean: float | np.float64,
    ) -> np.ndarray:
        """Calculates autocorrelation."""
        sample_mean_dev = sample - mean
        autocorrelation = np.correlate(
            sample_mean_dev,
            sample_mean_dev,
            mode="full",
        )[sample_mean_dev.size - 1 :] / np.sum(sample_mean_dev**2)
        return np.array(autocorrelation)

    @staticmethod
    def calculate_cv(sdnn: float | np.float64, mean: float | np.float64) -> float | np.float64:
        """Calculates coefficient of variation from mean and SDNN (i. e. StD)."""
        return sdnn / mean * 100

    @staticmethod
    def calculate_a_mo(counts: np.ndarray) -> np.float64:
        """Calculates amplitude of mode from histogram counts."""
        return np.float64((counts.max() / counts.sum()) * 100)

    @staticmethod
    def calculate_mo(counts: np.ndarray, bins: np.ndarray) -> np.float64:
        """Calculates mode from histogram data."""
        mo_bin_lidx = np.argmax(counts)
        mo_bin_ridx = mo_bin_lidx + 1
        return np.float64((bins[mo_bin_lidx] + bins[mo_bin_ridx]) / 2)

    @staticmethod
    def calculate_mxdmn(counts: np.ndarray, bins: np.ndarray) -> np.float64:
        """Calculates MxDMn (i. e. variation range of RR intervals) from histogram data."""
        first_nonzero_bin_lidx, last_nonzero_bin_lidx = np.flatnonzero(counts)[np.array([0, -1])]
        last_nonzero_bin_ridx = last_nonzero_bin_lidx + 1
        return np.float64(bins[last_nonzero_bin_ridx] - bins[first_nonzero_bin_lidx])

    def generate_report(self) -> None:
        """Writes all statistics that were bound to some label in log."""
        for statistic in vars(self).values():
            if isinstance(statistic, Statistic):
                self._log[self.name].write(f"{statistic.label}:\t{statistic.value:.2f}\n")


class StressStateReport(NamedReport):
    """Calculates and stores stress state metrics for current sample."""

    VARIABILITIES = pd.Series(
        {
            "сниженная вариабельность": Interval(
                Threshold(0, operator.ge), Threshold(70, operator.lt)
            ),
            "нормальная вариабельность": Interval(
                Threshold(70, operator.ge), Threshold(100, operator.lt)
            ),
            "повышенная вариабельность": Interval(
                Threshold(100, operator.ge), Threshold(inf, operator.lt)
            ),
        },
        dtype=object,
        name="Variability",
    )

    STRESS_STATES = pd.Series(
        {
            "расслабление": Interval(Threshold(0, operator.ge), Threshold(30, operator.lt)),
            None: Interval(Threshold(30, operator.ge), Threshold(35, operator.le)),
            "напряжение": Interval(Threshold(35, operator.gt), Threshold(inf, operator.lt)),
        },
        dtype=object,
        name="Stress state",
    )

    def __init__(self, sample: pd.Series, stat_report: StatisticalReport) -> None:
        """Calculates stress state metrics for given record.

        Args:
            sample: record containing NN intervals from one subject.
            stat_report: report containing statistics for NN intervals from one subject.
        """
        super().__init__(str(sample.name))
        self.stress_index = self._calculate_stress_index(stat_report)
        self.variability = self._label_metric(self.VARIABILITIES, stat_report.sdnn.value)
        self.stress_state = self._label_metric(self.STRESS_STATES, self.stress_index)

    @property
    def state(self) -> str | pd.api.typing.NAType:
        """Complex stress state."""
        try:
            if self.stress_state is pd.NA:
                state = self.variability
            else:
                state = f"{self.variability}, {self.stress_state}"
            return state
        except ValueError as state_err:
            print(state_err)
            return "Not identified"

    def _calculate_stress_index(self, stat_report: StatisticalReport) -> float | np.float64:
        return (
            stat_report.a_mo.value / (2 * stat_report.mo.value * stat_report.mxdmn.value) * 1000000
        )

    def _label_metric(self, metric_data: pd.Series, value: float) -> str | pd.api.typing.NAType:
        metric = metric_data.index[Thresholds(*metric_data).validate(value)]
        if metric.size == 0:
            raise ValueError(f"{metric.name} value is null.")
        if metric.size == 1:
            return str(metric[0])
        if metric.size > 1:
            raise ValueError(f"{metric.name} is ambiguous.")
        return pd.NA

    def generate_report(self) -> None:
        """Writes key parameters to log."""
        self._log[self.name].write(
            f"Индекс напряжения регуляторных систем:\t{self.stress_index:.2f}\n"
        )
        self._log[self.name].write(f"Состояние:\t{self.state}\n")


@dataclass
class FrequencyBandsReport(Report):
    """Calculates and stores information about frequency bands power for current sample."""

    high_frequency_power: float | np.float64
    low_frequency_power: float | np.float64
    very_low_frequency_power: float | np.float64
    ultra_low_frequency_power: float | np.float64
    total_power: np.float64 = field(init=False)

    def __post_init__(self) -> None:
        """Calculates total power."""
        self.total_power: np.float64 = np.sum(
            [
                self.high_frequency_power,
                self.low_frequency_power,
                self.very_low_frequency_power,
                self.ultra_low_frequency_power,
            ]
        )

    def generate_report(self) -> None:
        """Calculates key parameters and saves them as a string record."""
        self.report = (
            pd.Series(
                {
                    "Общая мощность:": self.total_power,
                    "Высокочастотный диапазон:": self.high_frequency_power / self.total_power,
                    "Низкочастотный диапазон:": self.low_frequency_power / self.total_power,
                    "Очень низкочастотный диапазон:": self.very_low_frequency_power
                    / self.total_power,
                    "Ультра низкочастотный компонент:": (
                        self.ultra_low_frequency_power / self.total_power
                    ),
                    "Индекс централизации:": (
                        self.very_low_frequency_power + self.low_frequency_power
                    )
                    / self.high_frequency_power,
                    "Индекс вагосимпатического взаимодействия:": (
                        self.low_frequency_power / self.high_frequency_power
                    ),
                    "Индекс активации подкорковых нервных центров:": (
                        self.low_frequency_power / self.very_low_frequency_power
                    ),
                }
            )
            .round(2)
            .to_string()
        )


class PowerSpectrumReport(NamedReport):
    """Calculates and stores power spectrum metrics for current sample."""

    FREQUENCY_BANDS = pd.Series(
        {
            "high_frequency_power": Interval(
                Threshold(0.15, operator.ge), Threshold(0.4, operator.lt)
            ),
            "low_frequency_power": Interval(
                Threshold(0.04, operator.ge), Threshold(0.15, operator.lt)
            ),
            "very_low_frequency_power": Interval(
                Threshold(0.015, operator.ge), Threshold(0.04, operator.lt)
            ),
            "ultra_low_frequency_power": Interval(
                Threshold(0.0, operator.ge), Threshold(0.015, operator.lt)
            ),
        },
        dtype=object,
    )

    def __init__(self, sample: pd.Series, stat_report: StatisticalReport, output_dir: Path):
        """Calculates power spectrum metrics for given record.

        Args:
            sample: record containing NN intervals from one subject.
            stat_report: report containing statistics for given record.
            output_dir: folder to store figures.
        """
        super().__init__(str(sample.name))
        self.output_dir = output_dir
        self.frequencies = np.fft.fftfreq(sample.shape[-1])
        self.sample_fft = self._calculate_fft(sample, stat_report)
        self.power_spectrum = FigurePowerSpectrum(
            data=(self.sample_fft, self.frequencies),
            outpur_dir=self.output_dir,
            name=self.name,
        )
        self.frequency_bands = self._analyze_bands()
        self.hurst_index = nolds.hurst_rs(sample)
        self.fluctuation = nolds.dfa(sample)

    def _calculate_fft(self, sample: pd.Series, stat_report: StatisticalReport) -> np.ndarray:
        sample_normalized = (sample - stat_report.mean.value) / sample.max()
        return np.fft.fft(sample_normalized)

    def _analyze_bands(self) -> FrequencyBandsReport:
        two_sided_power = np.abs(np.power(self.sample_fft, 2))
        frequency_bands_power = pd.Series(data=np.zeros(4), index=self.FREQUENCY_BANDS.index)
        frequency_bands_thresholds = Thresholds(*self.FREQUENCY_BANDS)

        for idx, frequency in enumerate(self.frequencies):
            frequency_label = self.FREQUENCY_BANDS.index[
                frequency_bands_thresholds.validate(frequency)
            ]
            frequency_bands_power[frequency_label] += two_sided_power[idx]

        return FrequencyBandsReport(**frequency_bands_power)

    def generate_report(self) -> None:
        """Writes key parameters to log."""
        self.frequency_bands.generate_report()
        self._log[self.name].write(f"{self.frequency_bands.report}\n")
        self._log[self.name].write(f"Индекс Херста:\t{self.hurst_index:.2f}\n")
        self._log[self.name].write(f"Показатель флуктуации a:\t{self.fluctuation:.2f}\n")


@dataclass(init=False)
class Reports(NamedReport):
    """Stores all types of reports defined above for current sample."""

    statistical: StatisticalReport
    stress_state: StressStateReport
    power_spectrum: PowerSpectrumReport

    def __init__(
        self,
        statistical: StatisticalReport,
        stress_state: StressStateReport,
        power_spectrum: PowerSpectrumReport,
    ) -> None:
        """Checks whetever all reports belong to the same sample."""
        if not (statistical.name == stress_state.name == power_spectrum.name):
            raise ValueError("All reports must belong to the same sample.")
        super().__init__(str(statistical.name))
        self.statistical = statistical
        self.stress_state = stress_state
        self.power_spectrum = power_spectrum
        self.array = [self.statistical, self.stress_state, self.power_spectrum]

    def __iter__(self) -> Iterator:
        """Allows iteration over all reports for current sample."""
        return iter(self.array)

    def generate_report(self) -> None:
        """Writes all reports to log."""
        self.statistical.generate_report()
        self.stress_state.generate_report()
        self.power_spectrum.generate_report()
        self._extend_log(self.name, *[report.log for report in self.array])

    def to_dict(self) -> dict[str, "Reports"]:
        """Returns dictionary where key is subject name, value is Reports instance."""
        return {self.name: self}
