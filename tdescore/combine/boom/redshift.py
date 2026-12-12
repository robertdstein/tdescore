"""
Combine BOOM crossmatches for redshifts
"""

import numpy as np
import pandas as pd
from blastwave import Source, get_projected_distance

# Maximum separation for a crossmatch to count, projected and angular
MAX_MATCH_DIST_KPC = 20.0
MAX_MATCH_DIST_ARCSEC = 2.0

# Separation within which a crossmatch always counts
MIN_MATCH_DIST_ARCSEC = 1.0

# Redshift below which a match is not a galaxy at a cosmological distance
MIN_GALAXY_REDSHIFT = 0.001

# Maximum uncertainty for a photometric redshift to count
MAX_PHOTZ_STD = 0.05

# The BOOM LSDR10 catalogue uses -99. for redshifts with no measurement
NULL_Z = -99.0


def get_lsdr10_value(match: pd.Series, key: str) -> float:
    """
    Get a redshift value from a Legacy Survey DR10 crossmatch

    The catalogue uses -99. where there is no measurement, which is replaced
    by nan.

    :param match: Series of a crossmatch
    :param key: Name of the field to read
    :return: Value of the field, nan where there is no measurement
    """
    value = match.get(key, np.nan)
    return np.nan if value == NULL_Z else value


def is_within_max_dist(match: pd.Series, redshift: float) -> bool:
    """
    Check whether a crossmatch is close enough to the source to count.

    A galaxy is cut on the projected separation of its angular separation at
    its redshift, and anything in the foreground on its angular separation.
    The closest matches always count, and an empty match is never within the
    maximum separation.

    :param match: Series of a crossmatch
    :param redshift: Redshift of the match
    :return: Whether the match is within the maximum separation
    """
    dist_arcsec = match.get("distance_arcsec", np.nan)

    if dist_arcsec < MIN_MATCH_DIST_ARCSEC:
        return True

    if redshift >= MIN_GALAXY_REDSHIFT:
        dist_kpc = get_projected_distance(redshift, dist_arcsec)
        return bool(dist_kpc < MAX_MATCH_DIST_KPC)

    return bool(dist_arcsec < MAX_MATCH_DIST_ARCSEC)


def get_nearest_match(source: Source, catalogue: str) -> pd.Series:
    """
    Get the nearest crossmatch of a source in a given catalogue

    :param source: Source object containing crossmatch data
    :param catalogue: Name of the BOOM catalogue
    :return: Series of the nearest match, empty if the source has no match
    """
    matches = (source.crossmatches or {}).get(catalogue, [])

    if len(matches) == 0:
        return pd.Series(dtype=object)

    match = (
        pd.DataFrame(matches)
        .sort_values(by="distance_arcsec")
        .reset_index(drop=True)
        .iloc[0]
    )
    return match.replace({None: np.nan})


def parse_ned_redshift(source: Source) -> dict | None:
    """
    Get the redshift of the nearest NED crossmatch

    :param source: Source object containing crossmatch data
    :return: Dictionary of redshift values, or None if there is no match
    """
    match = get_nearest_match(source, "NED")
    redshift = match.get("z", np.nan)

    if pd.isnull(redshift) or not is_within_max_dist(match, redshift):
        return None

    z_tech = match["z_tech"].lower()

    res = {
        "zphot": redshift,
        "zorigin": f"NED_{z_tech}",
        "z_dist_arcsec": match["distance_arcsec"],
    }

    if z_tech == "phot":
        res["zorigin"] = "NED_photz"
    elif z_tech == "spec":
        res["zspec"] = redshift
        res["zllim"] = redshift
        res["zorigin"] = "NED_specz"

    return res


def parse_desi_redshift(source: Source) -> dict | None:
    """
    Get the spectroscopic redshift of the nearest DESI DR1 crossmatch

    :param source: Source object containing crossmatch data
    :return: Dictionary of redshift values, or None if there is no match
    """
    match = get_nearest_match(source, "DESI_DR1")
    redshift = match.get("z", np.nan)

    if pd.isnull(redshift) or not is_within_max_dist(match, redshift):
        return None

    return {
        "zspec": redshift,
        "zphot": redshift,
        "zllim": redshift - 2.0 * match["zerr"],
        "zorigin": "DESI_DR1_specz",
        "z_dist_arcsec": match["distance_arcsec"],
    }


def parse_lsdr10_spec_redshift(source: Source) -> dict | None:
    """
    Get the spectroscopic redshift of the nearest Legacy Survey DR10 crossmatch

    :param source: Source object containing crossmatch data
    :return: Dictionary of redshift values, or None if there is no measurement
    """
    match = get_nearest_match(source, "LSDR10")
    redshift = get_lsdr10_value(match, "z_spec")

    if pd.isnull(redshift) or not is_within_max_dist(match, redshift):
        return None

    return {
        "zspec": redshift,
        "zphot": redshift,
        "zllim": redshift,
        "zorigin": "LSDR10_specz",
        "z_dist_arcsec": match["distance_arcsec"],
    }


def parse_lsdr10_phot_redshift(source: Source) -> dict | None:
    """
    Get the photometric redshift of the nearest Legacy Survey DR10 crossmatch.

    A redshift is only taken where it is positive and constrained to better
    than the maximum uncertainty.

    :param source: Source object containing crossmatch data
    :return: Dictionary of redshift values, or None if there is no measurement
    """
    match = get_nearest_match(source, "LSDR10")
    redshift = get_lsdr10_value(match, "z_phot_median")

    if not redshift > 0.0 or not is_within_max_dist(match, redshift):
        return None

    if not 0.0 < get_lsdr10_value(match, "z_phot_std") < MAX_PHOTZ_STD:
        return None

    res = {
        "zphot": redshift,
        "zorigin": "LSDR10_photz",
        "z_dist_arcsec": match["distance_arcsec"],
    }

    z_llim = get_lsdr10_value(match, "z_phot_l95")

    if z_llim > 0.0:
        res["zllim"] = z_llim

    return res


# Catalogues in order of preference, stopping at the first spectroscopic redshift
all_parse_fs = [
    parse_ned_redshift,
    parse_desi_redshift,
    parse_lsdr10_spec_redshift,
    parse_lsdr10_phot_redshift,
]


def parse_redshift_crossmatch(source: Source) -> dict:
    """
    Parse redshift crossmatch data from a Source object.

    :param source: Source object containing crossmatch data
    :return: Dictionary with parsed redshift data
    """
    match_dict = {
        "zspec": np.nan,
        "zphot": np.nan,
        "zllim": np.nan,
        "zorigin": None,
        "z_dist_arcsec": np.nan,
    }

    for parse_f in all_parse_fs:
        if not pd.isnull(match_dict["zspec"]):
            break

        res = parse_f(source)

        if res is not None:
            match_dict.update(res)

    return match_dict
