from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path

import pandas as pd

from modules.logs import LogsMixIn


class Source(ABC, LogsMixIn):
    @abstractmethod
    def read_record(self):
        return NotImplementedError

    @abstractmethod
    def read_records(self):
        return NotImplementedError


class TextSource(Source):
    """Defines minimal interface for reading RR intervals from text file(s)."""

    COLS = (0,)

    def __init__(self, input_path: str, cols: tuple = COLS) -> None:
        super().__init__()
        self.path = Path(input_path)
        self.input_files = self.path
        self.cols = cols

    @property
    @abstractmethod
    def extension(self):
        return NotImplementedError

    @property
    @abstractmethod
    def delimeter(self):
        return NotImplementedError

    @property
    def input_files(self) -> Generator[Path, None, None]:
        return self._input_files

    @input_files.setter
    def input_files(self, path: Path) -> None:
        if path.is_dir():
            if any(path.glob(f"*{self.extension}")):
                self._input_files = path.glob(f"*{self.extension}")
        elif path.is_file() and (path.suffix == self.extension):
            self._input_files = (path for path in (path,))
        else:
            raise FileNotFoundError("Input files not found.")

    def read_record(self) -> pd.Series:
        """Reads next file from pool stored in self.input_files.

        Returns:
            rr_intervals (pd.Series): RR intervals.

        Raises:
            StopIteration: no more files available.
        """
        input_file = next(self.input_files)
        self._log.write(f"====={input_file}=====\n")
        rr_intervals = pd.read_csv(
            input_file,
            delimiter=self.delimeter,
            usecols=self.cols,
            header=None,
            names=[input_file.stem],
        )[input_file.stem]
        self._log.write(f"Прочитано интервалов:\t{rr_intervals.size}\n")

        return rr_intervals

    def read_records(self) -> Generator[pd.Series, None, None]:
        """Sequentially reads all files from pool stored in self.input_files."""
        while True:
            try:
                record = self.read_record()
            except StopIteration:
                break
            yield record
            self._dump_log(record.name)  # type: ignore[arg-type]  # `record.name` - всегда `str`, т. к. исходно его возвращает pathlib.Path.stem (code/modules/source.py:63)
            self._reset_log()


class CsvSource(TextSource):
    """Reads RR intervals from csv file(s)."""

    def __init__(self, input_path, cols=TextSource.COLS) -> None:
        super().__init__(input_path, cols)

    @property
    def extension(self) -> str:
        return ".csv"

    @property
    def delimeter(self) -> str:
        return ","
