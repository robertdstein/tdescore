"""
Download from BOOM
"""

import logging
from typing import Optional

import pandas as pd
from blastwave import BOOM_POOL_MAXSIZE, ZTFClient
from blastwave.utils import get_source_path

from tdescore.raw import load_raw_sources

logger = logging.getLogger(__name__)


def download_boom(
    src_table: Optional[pd.DataFrame] = None,
    overwrite: bool = True,
) -> None:
    """
    Download BOOM data for a table of sources

    The sources are passed to the client as one batch, which queries them in
    parallel and skips any source whose query fails. A source BOOM has no data
    for is logged and left out of the cache, so it stays distinct from a source
    which was never queried.

    :param src_table: Table of sources
    :param overwrite: Whether to re-download sources which are already cached
    :return: None
    """
    logger.info("Downloading BOOM data")

    if src_table is None:
        src_table = load_raw_sources()

    names = [
        name
        for name in src_table["name"].tolist()
        if overwrite or not get_source_path(name).exists()
    ]

    if len(names) == 0:
        logger.info("All sources are already cached")
        return

    logger.info(f"Querying BOOM for {len(names)} sources")

    client = ZTFClient(n_threads=BOOM_POOL_MAXSIZE)
    sources = client.batch_get_source(names, progress=True, skip_errors=True)

    for source in sources:
        if source is not None:
            source.to_parquet()

    missing = [name for name, source in zip(names, sources) if source is None]

    if len(missing) > 0:
        logger.warning(f"BOOM returned no data for {len(missing)} sources: {missing}")
