"""
Download from BOOM
"""

import logging
from typing import Optional

import pandas as pd
from blastwave import BOOM_POOL_MAXSIZE, ZTFClient
from blastwave.utils import get_source_path
from tqdm import tqdm

from tdescore.raw import load_raw_sources

logger = logging.getLogger(__name__)

# Sources per batch, each batch being written to the cache before the next
BATCH_SIZE = 100


def download_boom(
    src_table: Optional[pd.DataFrame] = None,
    overwrite: bool = True,
    batch_size: int = BATCH_SIZE,
) -> None:
    """
    Download BOOM data for a table of sources, querying BOOM in batches

    Each batch is fetched by the blastwave client, which runs the queries of a
    batch in parallel and skips any source whose query fails. A source BOOM has
    no data for is logged and left out of the cache, so it stays distinct from
    a source which was never queried.

    :param src_table: Table of sources
    :param overwrite: Whether to re-download sources which are already cached
    :param batch_size: Number of sources to fetch per batch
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

    batches = [names[i : i + batch_size] for i in range(0, len(names), batch_size)]
    missing: list[str] = []

    for batch in tqdm(batches, desc="BOOM batches"):
        sources = client.batch_get_source(batch, skip_errors=True)

        for name, source in zip(batch, sources):
            if source is None:
                missing.append(name)
            else:
                source.to_parquet()

    if len(missing) > 0:
        logger.warning(f"BOOM returned no data for {len(missing)} sources: {missing}")
