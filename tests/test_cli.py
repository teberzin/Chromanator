"""The `chromanator` command: dispatch, help and error handling."""
import pytest

from chromanator import __version__
from chromanator.cli import COMMANDS, main


def test_help_lists_every_command(capsys):
    assert main(["--help"]) == 0
    out = capsys.readouterr().out
    for name in COMMANDS:
        assert name in out


def test_version(capsys):
    assert main(["--version"]) == 0
    assert capsys.readouterr().out.strip() == __version__


def test_unknown_command_is_an_error(capsys):
    assert main(["no-such-command"]) == 2
    assert "unknown command" in capsys.readouterr().err


@pytest.mark.parametrize("cmd", ["batch", "corpus", "study", "aggregate", "figures",
                                 "article", "calibrate", "validate-saliency", "robustness"])
def test_subcommand_help_uses_the_command_name(cmd, capsys):
    assert main([cmd, "--help"]) == 0
    assert f"chromanator {cmd}" in capsys.readouterr().out


def test_weights_status(capsys):
    assert main(["weights", "status"]) == 0
    out = capsys.readouterr().out
    assert "unisal" in out and "u2net" in out
