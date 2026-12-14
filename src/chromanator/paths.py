"""Where Chromanator keeps files that are not part of the package.

Model weights and GUI state live in a per-user folder, so an installed
package never writes into site-packages:

    CHROMANATOR_HOME           overrides the folder (default: ~/.chromanator)
    <home>/models/u2net.pth    U2Net weights      (chromanator weights download u2net)
    <home>/models/unisal.pth   UNISAL weights     (chromanator weights download unisal)
    <home>/session.json        GUI session state

A source checkout that already has ./models/<file> keeps working: that file is
used when the per-user copy does not exist.
"""
from __future__ import annotations

import os
from pathlib import Path

PACKAGE_DIR = Path(__file__).resolve().parent
_CHECKOUT_MODELS = PACKAGE_DIR.parent.parent / "models"   # <repo>/models in a source checkout


def home() -> Path:
    return Path(os.environ.get("CHROMANATOR_HOME", Path.home() / ".chromanator"))


def models_dir() -> Path:
    return home() / "models"


def model_path(filename: str, env_var: str | None = None) -> Path:
    """Path of a weights file: env override, per-user copy, or checkout copy.

    Returns the per-user location when no copy exists yet (the download target).
    """
    if env_var and os.environ.get(env_var):
        return Path(os.environ[env_var])
    user = models_dir() / filename
    if user.is_file():
        return user
    legacy = _CHECKOUT_MODELS / filename
    if legacy.is_file():
        return legacy
    return user


def session_file() -> Path:
    return home() / "session.json"


def asset(name: str) -> Path:
    return PACKAGE_DIR / "gui" / "assets" / name
