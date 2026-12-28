"""Exceptions raised for expected, user-actionable failures."""


class KQuantError(Exception):
    """Base class. The CLI prints these without a traceback."""


class ConfigError(KQuantError):
    """The configuration or an argument is invalid."""


class UnsupportedError(KQuantError):
    """The requested method, device, operator or format combination is unsupported."""


class BackendUnavailableError(KQuantError):
    """An optional dependency required by the backend is not installed."""


class ValidationError(KQuantError):
    """An artifact or a model output violates its expected contract."""
