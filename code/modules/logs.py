"""Implemets logging functionality."""

from io import StringIO


class LogMixin:
    """Mixin that adds logging functionality with single log."""

    _log: StringIO

    def __init__(self) -> None:
        """Creates log."""
        self._log = StringIO()

    @property
    def log(self) -> StringIO:
        """In-memory text stream used as log."""
        return self._log

    def _extend_log(self, another_log: StringIO) -> None:
        self._log.write(another_log.getvalue())

    def _reset_log(self) -> None:
        self._log = StringIO()

    def _print_log(self) -> None:
        print(self._log.getvalue())
