"""
Combine BOOM crossmatches for redshifts
"""

import numpy as np
from blastwave import Source

# Multiple of the uncertainty taken off a redshift to give its lower limit
LLIM_SIGMA = 2.0


def as_float(value: float | None) -> float:
    """
    Convert a missing value to nan, for a float column

    :param value: Value to convert, or None where there is none
    :return: Value as a float, or nan where there is none
    """
    return np.nan if value is None else float(value)


def parse_redshift_crossmatch(source: Source) -> dict:
    """
    Get the redshift of a source, as BOOM resolves it

    `zspec` is set only where the redshift is spectroscopic and `zphot`
    whatever its kind, so the two agree for a spectroscopic redshift. The
    lower limit comes off the uncertainty where the catalogue gives one, and
    is the redshift itself otherwise. The offset is that of the host, which
    need not be the match the redshift came from.

    :param source: Source object containing crossmatch data
    :return: Dictionary with parsed redshift data
    """
    redshift = source.photz
    error = source.photz_error
    zllim = np.nan

    if redshift is not None:
        zllim = redshift if error is None else redshift - LLIM_SIGMA * error

    return {
        "zspec": as_float(source.redshift),
        "zphot": as_float(redshift),
        "zllim": zllim if zllim > 0.0 else np.nan,
        "zorigin": source.redshift_origin,
        "z_dist_arcsec": as_float(source.host.offset if source.host else None),
    }
