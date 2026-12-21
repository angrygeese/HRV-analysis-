"""Wrappers to plot two-dimensional figures."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Ellipse
from scipy.interpolate import CubicSpline


class FigureXY(ABC):
    """Defines common logic to plot two-dimensional figures."""

    FILENAME_PREFIX: str
    FIGSIZE: tuple[int, int] = (20, 8)

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        outpur_dir: Path,
        name: str,
        filename_prefix: str | None = None,
        figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot specified figure."""
        self.x, self.y = self._process_data(data)
        self.output_dir = outpur_dir
        self.filename_prefix = self.FILENAME_PREFIX if filename_prefix is None else filename_prefix
        self.filename = name
        self.figsize = self.FIGSIZE if figsize is None else figsize

    @abstractmethod
    def _process_data(self, data: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        """Processes data into coordinates for X and Y axes.

        Unpacks data or performs additional calculations if required.

        Args:
            data: combination of two arrays containing values for X and Y axes corespondingly.

        Returns:
            x: array containing values for X axis.
            y: array containing values for Y axis.
        """
        raise NotImplementedError

    @property
    def filename(self) -> Path:
        """Path to save figure as PNG file."""
        return self._filename

    @filename.setter
    def filename(self, name: str) -> None:
        self._filename = Path(f"{self.output_dir}/{self.filename_prefix}_{name}.png")

    @abstractmethod
    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        raise NotImplementedError


class FigureHistogram(FigureXY):
    """Plots histogram."""

    FILENAME_PREFIX: str = "hrv_hist"

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        outpur_dir: Path,
        name: str,
        filename_prefix: str | None = None,
        figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot histogram."""
        super().__init__(data, outpur_dir, name, filename_prefix, figsize)

    def _process_data(
        self,
        data: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        counts, bins = data
        return counts, bins

    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        plt.figure(figsize=self.figsize)
        plt.stairs(self.x, self.y)
        plt.savefig(self.filename)
        plt.close()


class FigureAutocorrelation(FigureXY):
    """Plots autocorrelogram."""

    FILENAME_PREFIX: str = "hrv_autocorellation"
    FIGSIZE: tuple[int, int] = (60, 30)

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        outpur_dir: Path,
        name: str,
        filename_prefix: str | None = None,
        figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot autocorrelogram."""
        super().__init__(data, outpur_dir, name, filename_prefix, figsize)

    def _process_data(
        self,
        data: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        autocorrelation, autocorrelation_range = data
        return autocorrelation, autocorrelation_range

    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        _fig, ax = plt.subplots(1, figsize=self.figsize)
        ax.stem(self.y[:129], self.x[:129])
        plt.savefig(self.filename)
        plt.close()


@dataclass(frozen=True)
class RefEllipse:
    """Reference ellipse for scatterplot."""
    xy: tuple[float, float] = (975.00, 975.00)
    width: int = 300
    height: int = 110
    edgecolor: str = "r"
    fc: str = "None"
    ls: str = "solid"
    lw: int = 3
    angle: int = 45

    def to_dict(self) -> dict:
        """Converts attributes and corresponding values to dictionary."""
        return self.__dict__.copy()


class FigureScatter(FigureXY):
    """Plots scatterplot."""

    FILENAME_PREFIX: str = "hrv_scatter"
    X_LIM: tuple[int, int] = (400, 1300)
    Y_LIM: tuple[int, int] = X_LIM
    IDENTITY_LINE_COORDS: range = range(400, 1300, 1)
    REF_ELLIPSE = RefEllipse()

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        outpur_dir: Path,
        name: str,
        filename_prefix: str | None = None,
        figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot scatterplot."""
        super().__init__(data, outpur_dir, name, filename_prefix, figsize)

    def _process_data(
        self,
        data: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        data_sliced, data_sliced_shifted = data
        return data_sliced, data_sliced_shifted

    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        plt.figure(figsize=self.figsize)
        plt.xlim(self.X_LIM)
        plt.ylim(self.Y_LIM)
        plt.scatter(self.x, self.y)

        identity_line_x_coords = identity_line_y_coords = self.IDENTITY_LINE_COORDS

        plt.plot(identity_line_x_coords, identity_line_y_coords)

        ax = plt.gca()

        ellipse = Ellipse(**self.REF_ELLIPSE.to_dict())

        ax.add_patch(ellipse)
        plt.savefig(self.filename)
        plt.close()


class FigureCardiorhythmogram(FigureXY):
    """Plots cardiorhythmogram."""

    FILENAME_PREFIX: str = "hrv_rhythmogram"
    TITLE:str = "Кардиоритмограмма"

    def __init__(
            self,
            data: tuple[np.ndarray, np.ndarray],
            outpur_dir: Path,
            name: str,
            filename_prefix: str | None = None,
            figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot cardiorhythmogram."""
        super().__init__(data, outpur_dir, name, filename_prefix, figsize)

    def _process_data(self, data: tuple[np.ndarray, np.ndarray]) -> tuple[np.ndarray, np.ndarray]:
        sample, timeline_sec = data
        return sample, timeline_sec

    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        plt.figure(figsize=self.figsize)
        plt.scatter(self.y, self.x)
        plt.plot(self.y, self.x)
        plt.title(self.TITLE)
        plt.savefig(self.filename)
        plt.close()


class FigurePulsogram(FigureXY):
    """Plots pulsogram."""

    FILENAME_PREFIX: str = "hrv_pulsogram"
    TITLE: str = "Пульсограмма"

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        outpur_dir: Path,
        name: str,
        filename_prefix: str | None = None,
        figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot pulsogram."""
        super().__init__(data, outpur_dir, name, filename_prefix, figsize)

    def _process_data(
        self,
        data: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        sample, timeline_sec = data
        timeline_sec_resampled = np.arange(0, timeline_sec.max(), 3)

        data_interpolator = CubicSpline(timeline_sec, sample)
        data_resampled = data_interpolator(timeline_sec_resampled)
        return data_resampled, timeline_sec_resampled

    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        plt.figure(figsize=self.figsize)
        plt.scatter(self.y, self.x)
        plt.plot(self.y, self.x)
        plt.title(self.TITLE)
        plt.savefig(self.filename)
        plt.close()


class FigurePowerSpectrum(FigureXY):
    """Visualizes power spectrum."""

    FILENAME_PREFIX: str = "hrv_spectrum"

    def __init__(
        self,
        data: tuple[np.ndarray, np.ndarray],
        outpur_dir: Path,
        name: str,
        filename_prefix: str | None = None,
        figsize: tuple[int, int] | None = None,
    ) -> None:
        """Stores data required to plot power spectrum."""
        super().__init__(data, outpur_dir, name, filename_prefix, figsize)

    def _process_data(
        self,
        data: tuple[np.ndarray, np.ndarray],
    ) -> tuple[np.ndarray, np.ndarray]:
        sample_fft, frequencies = data
        frequencies_positive_mask = frequencies >= 0
        frequencies_positive = frequencies[frequencies_positive_mask]
        sample_fft_onesided = sample_fft[frequencies_positive_mask]

        power_spectrum = 2 * np.abs(np.power(sample_fft_onesided, 2))
        return power_spectrum, frequencies_positive

    def plot_figure(self) -> None:
        """Plots figure and saves result as PNG file."""
        plt.figure(figsize=self.figsize)
        plt.plot(self.y, self.x)
        plt.savefig(self.filename)
        plt.close()
