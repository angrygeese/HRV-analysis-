from abc import ABC, abstractmethod
from pathlib import Path
from typing import Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline


class FigureXY(ABC):
    """Defines minimal interface for drawing two-axis figures."""

    def __init__(
        self,
        data: tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]],
        outpur_dir: Path,
        name: str,
    ) -> None:
        super().__init__()
        self.x, self.y = self._process_data(data)
        self.output_dir = outpur_dir
        self.filename = name

    @abstractmethod
    def _process_data(
        self, data: tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]]
    ):
        """ "Processes sample data into coordinates for X and Y axes."""
        sample, statistic_parameter, power_spectrum_parameter = data
        raise NotImplementedError

    @property
    @abstractmethod
    def filename(self):
        raise NotImplementedError

    @filename.setter
    @abstractmethod
    def filename(self, name: str) -> None:
        raise NotImplementedError

    @abstractmethod
    def plot_figure(self):
        raise NotImplementedError


class FigureHistogram(FigureXY):
    BINS = range(400, 1300, 50)

    def __init__(
        self,
        data: tuple[pd.Series, None, None],
        outpur_dir: Path,
        name: str,
    ) -> None:
        super().__init__(data, outpur_dir, name)

    def _process_data(
        self,
        data: tuple[pd.Series, None, None],  # type: ignore[override]  # не понимаю, почему аннотация `data` не соотвествует `tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]`
    ) -> tuple[np.ndarray, np.ndarray]:
        sample, _, _ = data
        counts, bins = np.histogram(sample, bins=self.BINS)
        return counts, bins

    @property
    def filename(self) -> Path:
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/hrv_hist_{name}.png")

    def plot_figure(self) -> None:
        plt.figure(figsize=(20, 8))
        plt.stairs(self.x, self.y)
        plt.savefig(self.filename)
        plt.close()


class FigureAutocorrelation(FigureXY):
    def __init__(
        self,
        data: tuple[pd.Series, np.float64, None],
        outpur_dir: Path,
        name: str,
    ) -> None:
        super().__init__(data, outpur_dir, name)

    def _process_data(
        self,
        data: tuple[pd.Series, np.float64, None],  # type: ignore[override]  # не понимаю, почему аннотация `data` не соотвествует `tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]`
    ) -> tuple[np.ndarray, np.ndarray]:
        sample, mean, _ = data
        sample_mean_dev = sample - mean
        autocorrelation = np.correlate(
            sample_mean_dev,
            sample_mean_dev,
            mode="full",
        )[sample_mean_dev.size - 1 :] / np.sum(sample_mean_dev**2)
        return autocorrelation, np.arange(autocorrelation.size)

    @property
    def filename(self) -> Path:
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/hrv_autocorellation_{name}.png")

    def plot_figure(self) -> None:
        _fig, ax = plt.subplots(1, figsize=(60, 30))
        ax.stem(self.y[:129], self.x[:129])
        plt.savefig(self.filename)
        plt.close()


class FigureScatter(FigureXY):
    def __init__(
        self,
        data: tuple[pd.Series, np.float64, None],
        outpur_dir: Path,
        name: str,
    ) -> None:
        super().__init__(data, outpur_dir, name)

    @property
    def mo(self) -> np.float64:
        return self._mo

    @mo.setter
    def mo(self, mo_value: np.float64) -> None:
        self._mo = mo_value

    def _process_data(
        self,
        data: tuple[pd.Series, np.float64, None],  # type: ignore[override]  # не понимаю, почему аннотация `data` не соотвествует `tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]`
    ) -> tuple[pd.Series, pd.Series]:
        sample, self.mo, _ = data
        data_sliced = sample.iloc[:299]
        data_sliced_shifted = sample.iloc[1:300]
        return data_sliced, data_sliced_shifted

    @property
    def filename(self) -> Path:
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/hrv_scatter_{name}.png")

    def plot_figure(self) -> None:
        plt.figure(figsize=(20, 8))
        plt.xlim(400, 1300)
        plt.ylim(400, 1300)
        plt.scatter(self.x, self.y)

        identity_line_x_coords = identity_line_y_coords = range(400, 1300, 1)

        plt.plot(identity_line_x_coords, identity_line_y_coords)

        ax = plt.gca()

        ellipse_center_coords = (float(self.mo), float(self.mo))

        ellipse = Ellipse(
            xy=ellipse_center_coords,
            width=300,
            height=110,
            edgecolor="r",
            fc="None",
            ls="solid",
            lw=3,
            angle=45,
        )

        ax.add_patch(ellipse)
        plt.savefig(self.filename)
        plt.close()


class FigureCardiorhythmogram(FigureXY):
    def __init__(self, data: tuple[pd.Series, None, None], outpur_dir: Path, name: str) -> None:
        super().__init__(data, outpur_dir, name)

    def _process_data(self, data: tuple[pd.Series, None, None]) -> tuple[pd.Series, pd.Series]:  # type: ignore[override]  # не понимаю, почему аннотация `data` не соотвествует `tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]`
        sample, _, _ = data
        timeline_sec = pd.concat([pd.Series([0.0]), sample[:-1].cumsum()]) / 1000
        return sample, timeline_sec

    @property
    def filename(self) -> Path:
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/hrv_rhythmogram_{name}.png")

    def plot_figure(self) -> None:
        plt.figure(figsize=(20, 8))
        plt.scatter(self.y, self.x)
        plt.plot(self.y, self.x)
        plt.title("Кардиоритмограмма")
        plt.savefig(self.filename)
        plt.close()


class FigurePulsogram(FigureXY):
    def __init__(
        self, data: tuple[pd.Series, pd.Series, None], outpur_dir: Path, name: str
    ) -> None:
        super().__init__(data, outpur_dir, name)

    def _process_data(
        self,
        data: tuple[pd.Series, pd.Series, None],  # type: ignore[override]  # не понимаю, почему аннотация `data` не соотвествует `tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]`
    ) -> tuple[np.ndarray, np.ndarray]:
        sample, timeline_sec, _ = data
        timeline_sec_resampled = np.arange(0, timeline_sec.max(), 3)

        data_interpolator = CubicSpline(timeline_sec, sample)
        data_resampled = data_interpolator(timeline_sec_resampled)
        return data_resampled, timeline_sec_resampled

    @property
    def filename(self) -> Path:
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/hrv_pulsogram_{name}.png")

    def plot_figure(self) -> None:
        plt.figure(figsize=(20, 8))
        plt.scatter(self.y, self.x)
        plt.plot(self.y, self.x)
        plt.title("Пульсограмма")
        plt.savefig(self.filename)
        plt.close()


class FigurePowerSpectrum(FigureXY):
    def __init__(
        self, data: tuple[pd.Series, np.float64, np.ndarray], outpur_dir: Path, name: str
    ) -> None:
        super().__init__(data, outpur_dir, name)

    @property
    def sample_fft(self) -> np.ndarray:
        return self._sample_fft

    @sample_fft.setter
    def sample_fft(self, sample_fft: np.ndarray) -> None:
        self._sample_fft = sample_fft

    def _process_data(
        self,
        data: tuple[pd.Series, np.float64, np.ndarray],  # type: ignore[override]  # не понимаю, почему аннотация `data` не соотвествует `tuple[pd.Series, Optional[pd.Series | np.float64], Optional[np.ndarray]`
    ) -> tuple[np.ndarray, np.ndarray]:
        sample, mean, frequencies = data
        sample_normalized = (sample - mean) / sample.max()
        self.sample_fft = np.fft.fft(sample_normalized)
        frequencies_positive_mask = frequencies >= 0
        frequencies_positive = frequencies[frequencies_positive_mask]
        sample_fft_onesided = self.sample_fft[frequencies_positive_mask]

        power_spectrum = 2 * np.abs(np.power(sample_fft_onesided, 2))
        return power_spectrum, frequencies_positive

    @property
    def filename(self) -> Path:
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/hrv_spectrum_{name}.png")

    def plot_figure(self) -> None:
        plt.figure(figsize=(20, 8))
        plt.plot(self.y, self.x)
        plt.savefig(self.filename)
        plt.close()
