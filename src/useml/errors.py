"""Every error useml raises on purpose is a `UsemlError`.

    try:
        ...
    except useml.UsemlError as error:      # anything useml refused, with its reason
        ...

Each one also keeps the built-in type it always had (`ValueError`, `RuntimeError`,
`KeyError`), so `except ValueError` written for useml 2 still catches it.

An error useml did not foresee (a bug, a full disk, a broken library) is NOT wrapped:
it goes up as it is, with its own traceback.
"""
from __future__ import annotations


class UsemlError(Exception):
    """Base of every error useml raises on purpose."""


class SettingsError(UsemlError, ValueError):
    """A machine setting that does not exist or has a wrong value."""


class ConfigError(UsemlError, ValueError):
    """A config that cannot be read or built. Always carries the file and the place in
    the tree: an error without its address forces reading the whole file again."""


class ProjectError(UsemlError, ValueError):
    """A project declaration ([project] in useml.toml / pyproject.toml) that is wrong."""


class SchemaError(UsemlError, ValueError):
    """A declared file or column that the data does not have."""


class DatasetError(UsemlError, RuntimeError):
    """A dataset that cannot be prepared or read."""


class ManualDownloadRequired(DatasetError):
    """A source the user must fetch by hand (licence, login, rate limit)."""


class BudgetError(UsemlError, RuntimeError):
    """Writing this table would exceed the free disk or the `[data] max_size` budget."""


class ParallelDownloadError(UsemlError, RuntimeError):
    """A second thread tried to open a network connection while another holds one."""


class UndeclaredSpaceError(UsemlError, KeyError):
    """A store space used before it was declared."""


class InfoError(UsemlError, RuntimeError):
    """A summary that cannot be made (dashboard unreachable, unknown experience)."""


class MonitorError(UsemlError, RuntimeError):
    """The monitor is not set up (no dashboard, no token) or its dashboard refused."""


class ExperienceError(UsemlError, RuntimeError):
    """An experience that cannot be declared, run or read."""


class CorruptStateError(ExperienceError):
    """A file useml wrote (state.json, an index) that cannot be read back: it was cut by a
    crash or edited by hand. The message names the file."""


__all__ = [name for name, value in dict(globals()).items()
           if isinstance(value, type) and issubclass(value, UsemlError)]
