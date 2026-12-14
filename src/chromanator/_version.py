"""Single source of truth for the Chromanator version.

Bump this whenever a change can alter measured numbers, and record what changed
in CHANGELOG.md: every manifest.json stores this value, so a dataset can always
be traced to the code that produced it.
"""
__version__ = "1.0.1"
