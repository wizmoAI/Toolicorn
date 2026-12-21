"""Importing the settings and the command line does not load torch (fast `toolicorn --help` and `format`)."""

import subprocess
import sys


def test_settings_cli_and_formats_import_without_torch() -> None:
    code = (
        "import sys, toolicorn, toolicorn.config, toolicorn.cli, toolicorn.model.formats; "
        "heavy = [m for m in ('torch', 'transformers') if m in sys.modules]; "
        "assert not heavy, heavy"
    )
    result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=False)
    assert result.returncode == 0, result.stderr


def test_lazy_names_still_resolve() -> None:
    import toolicorn  # noqa: PLC0415

    assert toolicorn.Toolicorn.__name__ == "Toolicorn" and "train" in dir(toolicorn)
