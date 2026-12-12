"""
Combine BOOM crossmatches from Pan-STARRS1
"""

import logging

import numpy as np
import pandas as pd
from blastwave import Source

logger = logging.getLogger(__name__)

PS1_FILTERS = ["g", "r", "i", "z", "y"]

PS1_BASE_KEY = "MeanPSFMag"

COPY_KEYS = ["distance_arcsec", "ps_score"]

# The BOOM PS1_DR2 catalogue uses -999. for magnitudes with no measurement
NULL_MAG = -999.0

# A match further than this is not taken as the counterpart, in arcseconds,
# which is the radius the crossmatches were originally searched within
MAX_PS1_DIST_ARCSEC = 1.0

STRM_COPY_KEYS = {
    "strm_prob_galaxy": "strm_prob_Galaxy",
    "strm_prob_star": "strm_prob_Star",
    "strm_prob_qso": "strm_prob_QSO",
    "strm_z_phot": "strm_z_phot",
    "strm_z_phot_err": "strm_z_photErr",
}

STRM_CLASS_MAP = {
    "GALAXY": 0,
    "STAR": 1,
    "QSO": 2,
    "UNSURE": 3,
}


def get_colour_keys() -> list[tuple[str, str, str]]:
    """
    Get the pairs of adjacent PS1 filters, and the name of the resulting colour

    :return: List of (bluer filter, redder filter, colour name)
    """
    return [
        (
            filter_1,
            PS1_FILTERS[i + 1],
            f"{filter_1}-{PS1_FILTERS[i + 1]}_{PS1_BASE_KEY}",
        )
        for i, filter_1 in enumerate(PS1_FILTERS[:-1])
    ]


def get_ps1_match(source: Source) -> pd.Series:
    """
    Get the nearest Pan-STARRS1 crossmatch of a source

    The cone search reaches well beyond the source, so a match further than
    MAX_PS1_DIST_ARCSEC is not taken as its counterpart.

    :param source: Source object containing PS1 crossmatch data
    :return: Series of the nearest PS1 match, empty if the source has no match
    """
    if source.crossmatches is None:
        return pd.Series(dtype=object)

    matches = source.crossmatches.get("PS1_DR2", [])

    if len(matches) == 0:
        return pd.Series(dtype=object)

    match = (
        pd.DataFrame(matches)
        .sort_values(by="distance_arcsec")
        .reset_index(drop=True)
        .iloc[0]
    )

    if not match["distance_arcsec"] < MAX_PS1_DIST_ARCSEC:
        return pd.Series(dtype=object)

    return match.replace({None: np.nan})


def parse_ps1_magnitudes(match: pd.Series) -> dict:
    """
    Extract the PS1 mean PSF magnitudes of a match, and the resulting colours

    :param match: Series of a PS1 match
    :return: Dictionary of magnitudes, magnitude errors and colours
    """
    res = {}

    for filter_name in PS1_FILTERS:
        for suffix in ["", "Err"]:
            key = f"{filter_name}{PS1_BASE_KEY}{suffix}"
            value = match.get(key, np.nan)
            res[key] = np.nan if value == NULL_MAG else value

    for filter_1, filter_2, colour_key in get_colour_keys():
        res[colour_key] = (
            res[f"{filter_1}{PS1_BASE_KEY}"] - res[f"{filter_2}{PS1_BASE_KEY}"]
        )

    return res


def parse_ps1_strm(match: pd.Series) -> dict:
    """
    Extract the PS1-STRM classification and photometric redshift of a match

    :param match: Series of a PS1 match
    :return: Dictionary of PS1-STRM probabilities, redshift and class
    """
    res = {
        new_key: match.get(old_key, np.nan)
        for old_key, new_key in STRM_COPY_KEYS.items()
    }
    res["strm_class"] = np.nan

    strm_class = match.get("strm_class", np.nan)

    if isinstance(strm_class, str):
        if strm_class.upper() in STRM_CLASS_MAP:
            res["strm_class"] = STRM_CLASS_MAP[strm_class.upper()]
        else:
            logger.warning(f"Unknown PS1-STRM class '{strm_class}'")

    return res


def parse_ps1_crossmatch(source: Source) -> dict:
    """
    Parse Pan-STARRS1 crossmatch data from a Source object.

    The BOOM PS1_DR2 catalogue carries mean PSF magnitudes, and the PS1-STRM
    classification and photometric redshift of the matched source.

    :param source: Source object containing PS1 crossmatch data
    :return: Dictionary with parsed PS1 crossmatch data
    """
    match = get_ps1_match(source)

    match_dict = {
        "ra_ps1": match.get("ra", np.nan),
        "dec_ps1": match.get("dec", np.nan),
    }

    for key in COPY_KEYS:
        match_dict[f"ps1_{key}"] = match.get(key, np.nan)

    match_dict.update(parse_ps1_magnitudes(match))
    match_dict.update(parse_ps1_strm(match))

    return match_dict
