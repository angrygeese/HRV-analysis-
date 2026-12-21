"""Implements readers of RR intservals series from specified source."""

from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path

import pandas as pd

from modules.logs import LogMixin


class Source(ABC, LogMixin):
    """Defines common logic for reading RR intervals from specified source."""

    @abstractmethod
    def read_record(self) -> pd.Series:
        """Common logic for reading next record from the specified source."""
        raise NotImplementedError

    @abstractmethod
    def read_records(self) -> Generator[pd.Series, None, None]:
        """Common logic for sequential reading rest of the records from the specified source."""
        raise NotImplementedError


class TextSource(Source):
    """Defines common logic for reading RR intervals from plain text file(s)."""

    COL: int = 0
    _extension: str
    _delimiter: str

    def __init__(self, input_path: str, col: int | None = None) -> None:
        """Locates input files and stores information about the text file format."""
        super().__init__()
        self.path = Path(input_path)
        self.input_files = self.path
        self.col = (self.COL if col is None else col,)

    @property
    @abstractmethod
    def extension(self) -> str:
        """Filename extension of the specific format of text files."""
        raise NotImplementedError

    @property
    @abstractmethod
    def delimeter(self) -> str:
        """Delimeter used to separate fields in specific format of text files."""
        raise NotImplementedError

    @property
    def input_files(self) -> Generator[Path, None, None]:
        """Paths to input files."""
        return self._input_files

    @input_files.setter
    def input_files(self, path: Path) -> None:
        if path.is_dir() and any(path.glob(f"*{self.extension}")):
            self._input_files = path.glob(f"*{self.extension}")
        elif path.is_file() and (path.suffix == self.extension):
            self._input_files = (path for path in (path,))
        else:
            raise FileNotFoundError("Input files not found.")

    def read_record(self) -> pd.Series:
        """Reads next file from the pool of input files.

        Returns:
            rr_intervals: RR intervals.

        Raises:
            StopIteration: no more paths in the `input_files` attribute.
        """
        input_file = next(self.input_files)
        subject_name = input_file.stem
        self._init_log(subject_name)
        self._log[subject_name].write(f"====={input_file}=====\n")
        rr_intervals = pd.read_csv(
            input_file,
            delimiter=self.delimeter,
            usecols=self.col,
            header=None,
            names=[subject_name],
        )[subject_name]
        self._log[subject_name].write(f"Прочитано интервалов:\t{rr_intervals.size}\n")

        return rr_intervals

    def read_records(self) -> Generator[pd.Series, None, None]:
        """Sequentially reads rest of the input files.

        If no files were read previously using `read_record` method, reads the whole pool of input
        files.
        """
        while True:
            try:
                record = self.read_record()
            except StopIteration:
                break
            yield record


class CsvSource(TextSource):
    """Reads RR intervals from the comma-separated value file(s)."""

    def __init__(self, input_path: str, col: int | None = None) -> None:
        """Locates input files and stores information about the text file format."""
        super().__init__(input_path, col)
        self._delimiter = ","

    @property
    def extension(self) -> str:
        """Filename extension of the comma-separated values file format."""
        return ".csv"

    @property
    def delimeter(self) -> str:
        """Delimeter used to separate fields in the comma-separated values file format."""
        return self._delimiter
