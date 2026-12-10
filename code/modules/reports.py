from abc import ABC, abstractmethod
from collections.abc import Callable
from dataclasses import InitVar, dataclass, field
from pathlib import Path

import nolds  # type: ignore[import-untyped]  # у библиотеки нет аннотаций
import numpy as np
import pandas as pd

from modules.figures import (
    FigureAutocorrelation,
    FigureHistogram,
    FigurePowerSpectrum,
)
from modules.logs import LogMixIn


class Report(ABC):
    def __init__(self):
        super().__init__()

    @abstractmethod
    def _generate_report(self):
        raise NotImplementedError


@dataclass
class Statistic:
    name: str
    descriptor: Callable
    value: np.float64 = field(init=False)


@dataclass
class StatisticFromSample(Statistic):
    """Defines interface to calculate statistic from sample data."""

    sample: InitVar[pd.Series]

    def __post_init__(self, sample: pd.Series) -> None:
        self.value = self.descriptor(sample)


@dataclass
class StatisticFromStatistics(Statistic):
    """Defines interface to calculate statistic from other sample statistic(s)."""

    statistics: InitVar[tuple[np.float64 | np.ndarray, ...]]

    def __post_init__(self, statistics: tuple[np.float64 | np.ndarray, ...]) -> None:
        self.value = self.descriptor(*statistics)


class StatisticalReport(Report, LogMixIn):
    """Calculates and stores statistics for one sample."""

    def __init__(self, sample: pd.Series, output_dir: Path) -> None:
        super().__init__()
        self.name = sample.name
        self.output_dir = output_dir
        self.mean = StatisticFromSample(
            name="Среднее значение",
            descriptor=pd.Series.mean,
            sample=sample,
        )
        self.sdnn = StatisticFromSample(
            name="Среднеквадратическое отклонение SDNN",
            descriptor=pd.Series.std,
            sample=sample,
        )
        self.rmssd = StatisticFromSample(
            name="Среднеквадратическая разностная характеристика RMSSD",
            descriptor=self.calculate_rmssd,
            sample=sample,
        )
        self.histogram = FigureHistogram(
            data=(sample, None, None),
            outpur_dir=self.output_dir,
            name=self.name,  # type: ignore[arg-type]  # `self.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
        )
        self.histogram.plot_figure()
        self.autocorrelation = FigureAutocorrelation(
            data=(sample, self.mean.value, None),
            outpur_dir=self.output_dir,
            name=self.name,  # type: ignore[arg-type]  # `self.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
        )
        self.autocorrelation.plot_figure()
        self.autocorrelation_coef = StatisticFromStatistics(
            name="Автокорреляция, сдвиг 1",
            descriptor=self.get_autocorrelation_coef,
            statistics=(self.autocorrelation.x,),
        )
        self.cv = StatisticFromStatistics(
            name="Коэффициент вариации",
            descriptor=self.calculate_cv,
            statistics=(self.sdnn.value, self.mean.value),
        )
        self.a_mo = StatisticFromStatistics(
            name="Амплитуда моды",
            descriptor=self.calculate_a_mo,
            statistics=(self.histogram.x,),
        )
        self.mo = StatisticFromStatistics(
            name="Мода",
            descriptor=self.calculate_mo,
            statistics=(
                self.histogram.x,
                self.histogram.y,
            ),
        )
        self.mxdmn = StatisticFromStatistics(
            name="Вариационный размах",
            descriptor=self.calculate_mxdmn,
            statistics=(
                self.histogram.x,
                self.histogram.y,
            ),
        )
        self._generate_report()

    @staticmethod
    def calculate_rmssd(sample: pd.Series) -> np.float64:
        return ((sample.diff().dropna() ** 2).mean()) ** 0.5

    @staticmethod
    def get_autocorrelation_coef(autocorrelation: np.ndarray) -> np.float64:
        """Queries autocorrelation coefficient from autocorrelation data."""
        return autocorrelation[1]

    @staticmethod
    def calculate_cv(sdnn: np.float64, mean: np.float64) -> np.float64:
        """Calculates coefficient of variation from mean and SDNN
        (i. e. standart deviation for RR intervals record)."""
        return sdnn / mean * 100

    @staticmethod
    def calculate_a_mo(counts: np.ndarray) -> np.float64:
        """Calculates amplitude of mode from histogram counts."""
        return (counts.max() / counts.sum()) * 100

    @staticmethod
    def calculate_mo(counts: np.ndarray, bins: np.ndarray) -> np.float64:
        """Calculates mode from histogram data."""
        mo_bin_lidx = np.argmax(counts)
        mo_bin_ridx = mo_bin_lidx + 1
        return (bins[mo_bin_lidx] + bins[mo_bin_ridx]) / 2

    @staticmethod
    def calculate_mxdmn(counts: np.ndarray, bins: np.ndarray) -> np.float64:
        first_nonzero_bin_lidx, last_nonzero_bin_lidx = np.flatnonzero(counts)[np.array([0, -1])]
        last_nonzero_bin_ridx = last_nonzero_bin_lidx + 1
        return bins[last_nonzero_bin_ridx] - bins[first_nonzero_bin_lidx]

    def _generate_report(self) -> None:
        for statistic in vars(self).values():
            if isinstance(statistic, Statistic):
                self._log.write(f"{statistic.name}:\t{statistic.value:.2f}\n")


class StressStateReport(Report, LogMixIn):
    """Calculates and stores stress state parameters for one sample."""

    SDNN_LOWER = 70
    SDNN_UPPER = 100
    SI_LOWER = 30
    SI_UPPER = 35

    def __init__(self, stat_report: StatisticalReport) -> None:
        super().__init__()
        self.stress_index = stat_report
        self.state = stat_report
        self._generate_report()

    @property
    def stress_index(self) -> np.float64:
        return self._stress_index

    @stress_index.setter
    def stress_index(self, stat_report: StatisticalReport) -> None:
        stress_index = (
            stat_report.a_mo.value / (2 * stat_report.mo.value * stat_report.mxdmn.value) * 1000000
        )
        self._stress_index = stress_index

    @property
    def state(self) -> str:
        return self._state

    @state.setter
    def state(self, stat_report: StatisticalReport) -> None:
        variability_state = "повышенная вариабельность"
        if stat_report.sdnn.value < self.SDNN_LOWER:
            variability_state = "сниженная вариабельность"
        elif stat_report.sdnn.value < self.SDNN_UPPER:
            variability_state = "нормальная вариабельность"

        stress_state = ""
        if self.stress_index > self.SI_UPPER:
            stress_state = "напряжение"
        elif self.stress_index < self.SI_LOWER:
            stress_state = "расслабление"

        state = f"{variability_state}, {stress_state}" if stress_state else variability_state
        self._state = state

    def _generate_report(self) -> None:
        self._log.write(f"Индекс напряжения регуляторных систем:\t{self.stress_index:.2f}\n")
        self._log.write(f"Состояние:\t{self.state}\n")


@dataclass
class PowerSpectrumBands:
    high_frequency_power: np.float64
    low_frequency_power: np.float64
    very_low_frequency_power: np.float64
    ultra_low_frequency_power: np.float64
    total_power: np.float64 = field(init=False)

    def __post_init__(self) -> None:
        self.total_power = np.sum(list(vars(self).values()))


class PowerSpectrumReport(Report, LogMixIn):
    """Calculates and stores power spectrum parameters for one sample."""

    HF_LOWER = 0.15
    HF_UPPER = 0.4
    LF_LOWER = 0.04
    LF_UPPER = 0.15
    VLF_LOWER = 0.015
    VLF_UPPER = 0.04
    ULF_LOWER = 0.0
    ULF_UPPER = 0.04

    def __init__(self, sample: pd.Series, stat_report: StatisticalReport, output_dir: Path):
        super().__init__()
        self.name = sample.name
        self.output_dir = output_dir
        self.frequencies = np.fft.fftfreq(sample.shape[-1])
        self.power_spectrum = FigurePowerSpectrum(
            data=(sample, stat_report.mean.value, self.frequencies),
            outpur_dir=self.output_dir,
            name=self.name,  # type: ignore[arg-type]  # `self.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
        )
        self.power_spectrum.plot_figure()
        self.power_spectrum_bands = self._analyze_bands()
        self.hurst_index = nolds.hurst_rs(sample)
        self.fluctuation = nolds.dfa(sample)
        self._generate_report()

    def _analyze_bands(self) -> PowerSpectrumBands:
        two_sided_power = np.abs(np.power(self.power_spectrum.sample_fft, 2))

        high_frequency_power = np.float64(0.0)
        low_frequency_power = np.float64(0.0)
        very_low_frequency_power = np.float64(0.0)
        ultra_low_frequency_power = np.float64(0.0)

        for idx, frequency in enumerate(self.frequencies):
            if frequency >= self.HF_LOWER and frequency < self.HF_UPPER:
                high_frequency_power += two_sided_power[idx]
            elif frequency >= self.LF_LOWER and frequency < self.LF_UPPER:
                low_frequency_power += two_sided_power[idx]
            elif frequency >= self.VLF_LOWER and frequency < self.VLF_UPPER:
                very_low_frequency_power += two_sided_power[idx]
            elif frequency >= self.ULF_LOWER and frequency <= self.ULF_UPPER:
                ultra_low_frequency_power += two_sided_power[idx]

        return PowerSpectrumBands(
            high_frequency_power,
            low_frequency_power,
            very_low_frequency_power,
            ultra_low_frequency_power,
        )

    def _generate_report(self) -> None:
        self._log.write(f"Общая мощность:\t{self.power_spectrum_bands.total_power:.2f}\n")
        self._log.write(
            f"Высокочастотный диапазон:\t{(self.power_spectrum_bands.high_frequency_power / self.power_spectrum_bands.total_power):.2f}\n"
        )
        self._log.write(
            f"Низкочастотный диапазон:\t{(self.power_spectrum_bands.low_frequency_power / self.power_spectrum_bands.total_power):.2f}\n"
        )
        self._log.write(
            f"Очень низкочастотный диапазон:\t{(self.power_spectrum_bands.very_low_frequency_power / self.power_spectrum_bands.total_power):.2f}\n"
        )
        self._log.write(
            f"Ультра низкочастотный компонент:\t{(self.power_spectrum_bands.ultra_low_frequency_power / self.power_spectrum_bands.total_power):.2f}\n"
        )
        self._log.write(
            f"Индекс централизации:\t{((self.power_spectrum_bands.very_low_frequency_power + self.power_spectrum_bands.low_frequency_power) / self.power_spectrum_bands.high_frequency_power):.2f}\n"
        )
        self._log.write(
            f"Индекс вагосимпатического взаимодействия:\t{(self.power_spectrum_bands.low_frequency_power / self.power_spectrum_bands.high_frequency_power):.2f}\n"
        )
        self._log.write(
            f"Индекс активации подкорковых нервных центров:\t{(self.power_spectrum_bands.low_frequency_power / self.power_spectrum_bands.very_low_frequency_power):.2f}\n"
        )
        self._log.write(f"Индекс Херста:\t{self.hurst_index:.2f}\n")
        self._log.write(f"Показатель флуктуации a:\t{self.fluctuation:.2f}\n")
