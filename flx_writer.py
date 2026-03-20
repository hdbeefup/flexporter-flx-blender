"""
FLX format writing utilities — shared helpers for the exporter.
The main export logic lives in export_flx.py since it uses Blender APIs.
"""


def flx_fmt(value):
    """Format a float in European decimal style (comma separator)."""
    return f"{value:f}".replace('.', ',')


def yup_to_zup(v):
    """Convert Blender Y-up to 3ds Max Z-up: (x, -z, y)."""
    return (v[0], -v[2], v[1])
