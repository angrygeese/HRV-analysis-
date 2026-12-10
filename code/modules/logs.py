from io import StringIO


class LogMixIn:
    """MixIn that adds logging functionality with single log."""

    _log: StringIO

    def __init__(self) -> None:
        self._log = StringIO()

    @property
    def log(self) -> StringIO:
        return self._log

    def _extend_log(self, another_log: StringIO) -> None:
        self._log.write(another_log.getvalue())

    def _print_log(self) -> None:
        print(self._log.getvalue())


class LogsMixIn(LogMixIn):
    """MixIn that adds logging functionality with ability to store logs history."""

    _logs: dict[str, StringIO]

    def __init__(self) -> None:
        super().__init__()
        self._logs = dict()

    @property
    def logs(self) -> dict:
        return self._logs

    def _dump_log(self, log_name: str) -> None:
        self._logs.update({log_name: self._log})

    def _reset_log(self) -> None:
        self._log = StringIO()
