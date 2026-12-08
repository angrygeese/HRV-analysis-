from abc import ABC, abstractmethod
from collections.abc import Generator
from pathlib import Path

import pandas as pd

from modules.logs import LogsMixIn


class Source(ABC):

    @abstractmethod
    def _read_record(self, input_file) -> pd.Series:
        return NotImplementedError

class TextSource(Source, LogsMixIn):
    """Defines minimal interface for reading RR intervals from text file(s)."""

    COLS = (0,)

    def __init__(self, input_path: str, cols=COLS) -> None:
        super().__init__()
        self.path = Path(input_path)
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
        if self.path.is_dir():
            return self.path.glob(f"*{self.extension}")
        if self.path.is_file():
            return (path for path in (self.path, ))
        raise FileNotFoundError("Input source not found.")

    def _read_record(self, input_file: Path) -> pd.Series:
        self._log.write(f"====={input_file}=====\n")
        rr_intervals = pd.read_csv(
            input_file,
            delimiter=self.delimeter,
            usecols=self.cols,
            header=None,
            names=[input_file.stem],
        ).squeeze()
        self._log.write(f"Прочитано интервалов:\t{rr_intervals.size}\n")
        self._dump_log(input_file.stem)

        return rr_intervals

    def read_records(self) -> Generator[pd.Series, None, None]:
        if not self.input_files:
            raise FileNotFoundError("Input files not found.")
        for input_file in self.input_files:
            yield self._read_record(input_file)
            self._reset_log()

class PlainTextSource(TextSource):
    """Reads RR intervals from txt file(s)."""

    def __init__(self, input_path, cols=TextSource.COLS) -> None:
        super().__init__(input_path, cols)

    @property
    def extension(self) -> str:
        return ".txt"

    @property
    def delimeter(self) -> None:
        return None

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
