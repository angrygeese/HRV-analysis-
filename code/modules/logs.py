"""Implemets logging functionality."""

from io import StringIO


class LogMixin:
    """Mixin that adds logging functionality."""

    _log: dict[str, StringIO]

    def __init__(self) -> None:
        """Creates log."""
        self._log: dict[str, StringIO] = {}

    @property
    def log(self) -> dict[str, StringIO]:
        """Dictionary where key is subject name, value is in-memory text stream used as log."""
        return self._log

    def _init_log(self, subject: str) -> None:
        self.log[subject] = StringIO()

    def _extend_log(self, subject: str, *another_logs: dict[str, StringIO]) -> None:
        for another_log in another_logs:
            self.log[subject].write(another_log[subject].getvalue())

    def _print_log(self, subject: str) -> None:
        print(self.log[subject].getvalue())
