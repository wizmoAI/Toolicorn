"""Exceptions raised by Toolicorn.

Every error the library raises on purpose is a `ToolicornError`, so applications (and the command line)
can catch them in one place and show a short message instead of a traceback.
"""


class ToolicornError(Exception):
    """Base class of all errors raised by Toolicorn."""


class ConfigError(ToolicornError, ValueError):
    """A setting is invalid, e.g. a probability outside [0, 1]."""


class DatasetError(ToolicornError, ValueError):
    """A dataset or hard-negatives file is malformed."""


class RouterFormatError(ToolicornError, ValueError):
    """A folder is not a router that this version can load."""


class TrainingError(ToolicornError, RuntimeError):
    """Training cannot continue, e.g. the validation loss is NaN in every epoch."""


class SourceNotFoundError(ToolicornError, FileNotFoundError):
    """A local file or folder does not exist."""


class HubError(SourceNotFoundError):
    """A file or repository could not be loaded from the Hugging Face Hub."""
