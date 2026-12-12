"""
Script for calculating the offset from the average position of the source
"""

import numpy as np
import pandas as pd
from astropy.coordinates import SkyCoord


def offset_from_average_position(alert_df: pd.DataFrame) -> tuple[float, float, float]:
    """
    Get the offset from the median position of the source

    :param alert_df: DataFrame of alerts
    :return: Float offset from median
    """
    med_ra = alert_df["ra"].median()
    med_dec = alert_df["dec"].median()

    # May only be present for latest alert, so use nanmedian
    host_coords = SkyCoord(
        ra=alert_df["host_ra"].median(), dec=alert_df["host_dec"].median(), unit="deg"
    )

    dist = (
        host_coords.separation(SkyCoord(ra=med_ra, dec=med_dec, unit="deg"))
        .to("arcsec")
        .value
    )

    return dist, med_ra, med_dec


def sigma_offset(alert_df: pd.DataFrame) -> tuple[float, float, float]:
    """
    Get the offset from the median position of the source in arcsec and sigma

    :param alert_df: DataFrame of alerts
    :return: N sigma offset, 1 sig lower bound on offset, 1 sig upper bound on offset
    """

    if alert_df["ra"].count() < 2:
        return np.nan, np.nan, np.nan

    delta_ra = alert_df["ra"].std()
    delta_dec = alert_df["dec"].std()

    delta_rad = np.sqrt(delta_ra**2.0 + delta_dec**2.0) * 60.0 * 60.0

    dist, _, _ = offset_from_average_position(alert_df)

    offset_n_sigma = dist / delta_rad

    offset_ll = max([dist - delta_rad, 0])
    offset_ul = dist + delta_rad

    return offset_n_sigma, offset_ll, offset_ul
