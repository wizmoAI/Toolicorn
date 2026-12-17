"""Progress output for Python users: the command line shows it, a script or notebook calls enable_logging()."""

import logging

NOISY_LOGGERS = ("httpx", "httpcore", "huggingface_hub", "urllib3")


def enable_logging(*, verbose: bool = False) -> None:
    """Show Toolicorn's progress (training, mining, validation) on stderr, as the command line does.

    Args:
        verbose: also show detailed progress (debug messages).
    """
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    logging.getLogger("toolicorn").setLevel(logging.DEBUG if verbose else logging.INFO)
    for name in NOISY_LOGGERS:
        logging.getLogger(name).setLevel(logging.WARNING)
