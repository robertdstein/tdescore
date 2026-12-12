"""
Module for calculating extinction from the
Schlegel, Finkbeiner, and Davis (1998) dust maps.
"""

import logging
from pathlib import Path

import extinction
import numpy as np
import pandas as pd
import sfdmap
from astropy.coordinates import SkyCoord

from tdescore.paths import sfd_path

logger = logging.getLogger(__name__)

m = sfdmap.SFDMap(sfd_path.as_posix())

sfd_download_message = (
    f"Could not find the sfd dust maps in {sfd_path}. "
    f"You can download them by running 'python -m tdescore.download.sfd'."
)

ztf_wavelengths = {
    "g": 4770.0,
    "r": 6231.0,
    "i": 7625.0,
}

extra_wavelengths = {
    "UVW2": 1928.0,
    "U": 3465.0,
    "g": 4770.0,
    "J": 12350.0,
}

all_wavelengths = (
    ztf_wavelengths
    | extra_wavelengths
    | {
        "UVW1": 2600.0,
        "UVM2": 2246.0,
        "u": 3650.0,
        "z": 9000.0,
        "y": 10200.0,
    }
)


def get_extinction_correction(
    ra_deg: float,
    dec_deg: float,
    wavelengths: list[float] | None = None,
) -> float:
    """
    Apply extinction correction

    See ... citation
    """
    coordinates = SkyCoord(ra_deg, dec_deg, frame="icrs", unit="degree")

    try:
        ebv = m.ebv(coordinates)
    except OSError as exc:
        if exc.filename is not None and not Path(exc.filename).exists():
            logger.error(sfd_download_message)
            raise FileNotFoundError(sfd_download_message) from exc
        raise

    if wavelengths is None:
        wavelengths = [4770.0, 6231.0]

    wave = np.array(wavelengths)

    return extinction.fitzpatrick99(wave, 3.1 * ebv)


def apply_extinction_correction(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Apply extinction correction to a DataFrame of candidates.

    :param df: DataFrame containing candidates with 'ra' and 'dec' columns
    :return: DataFrame with extinction correction applied
    """
    df = df.copy()
    if "filter" not in df.columns:
        df["filter"] = df["fid"].map({1: "g", 2: "r", 3: "i"})

    missing = [x for x in set(df["filter"]) if x not in all_wavelengths]
    if len(missing) > 0:
        err = f"Unrecognized filters: {missing}"
        logger.error(err)
        raise ValueError(err)

    df["wavelength"] = df["filter"].map(all_wavelengths)

    ra = df["ra"].mean()
    dec = df["dec"].mean()

    for wavelength in df["wavelength"].unique():
        mask = df["wavelength"] == wavelength
        if mask.sum() > 0:
            ext = get_extinction_correction(
                ra_deg=ra, dec_deg=dec, wavelengths=[wavelength]
            )
            df.loc[mask, ["magpsf"]] -= ext

    return df
