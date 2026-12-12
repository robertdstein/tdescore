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


def parse_ps1_crossmatch(source: Source) -> dict:
    """
    Parse Pan-STARRS1 crossmatch data from a Source object.

    The BOOM PS1_DR2 catalogue carries mean PSF magnitudes, and the PS1-STRM
    classification and photometric redshift of the matched source.

    :param source: Source object containing PS1 crossmatch data
    :return: Dictionary with parsed PS1 crossmatch data
    """

    match_dict = {"ra_ps1": np.nan, "dec_ps1": np.nan, "strm_class": np.nan}

    for key in COPY_KEYS:
        match_dict[f"ps1_{key}"] = np.nan

    for filter_name in PS1_FILTERS:
        match_dict[f"{filter_name}{PS1_BASE_KEY}"] = np.nan
        match_dict[f"{filter_name}{PS1_BASE_KEY}Err"] = np.nan

    for _, _, colour_key in get_colour_keys():
        match_dict[colour_key] = np.nan

    for new_key in STRM_COPY_KEYS.values():
        match_dict[new_key] = np.nan

    if source.crossmatches is not None:
        if "PS1_DR2" in source.crossmatches:
            if len(source.crossmatches["PS1_DR2"]) > 0:

                match = (
                    pd.DataFrame(source.crossmatches["PS1_DR2"])
                    .sort_values(by="distance_arcsec")
                    .reset_index(drop=True)
                    .iloc[0]
                )
                match = match.replace({None: np.nan})

                match_dict["ra_ps1"] = match["ra"]
                match_dict["dec_ps1"] = match["dec"]

                for key in COPY_KEYS:
                    if key in match:
                        match_dict[f"ps1_{key}"] = match[key]

                for filter_name in PS1_FILTERS:
                    for suffix in ["", "Err"]:
                        key = f"{filter_name}{PS1_BASE_KEY}{suffix}"
                        if key in match:
                            value = match[key]
                            if value == NULL_MAG:
                                value = np.nan
                            match_dict[key] = value

                for filter_1, filter_2, colour_key in get_colour_keys():
                    match_dict[colour_key] = (
                        match_dict[f"{filter_1}{PS1_BASE_KEY}"]
                        - match_dict[f"{filter_2}{PS1_BASE_KEY}"]
                    )

                for old_key, new_key in STRM_COPY_KEYS.items():
                    if old_key in match:
                        match_dict[new_key] = match[old_key]

                strm_class = match.get("strm_class", np.nan)
                if isinstance(strm_class, str):
                    if strm_class.upper() in STRM_CLASS_MAP:
                        match_dict["strm_class"] = STRM_CLASS_MAP[strm_class.upper()]
                    else:
                        logger.warning(f"Unknown PS1-STRM class '{strm_class}'")

    return match_dict
