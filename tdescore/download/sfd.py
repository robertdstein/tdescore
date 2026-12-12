"""
Module to download the Schlegel, Finkbeiner and Davis (1998) dust maps,
as required by sfdmap (see https://github.com/kbarbary/sfddata)
"""

import argparse
import logging
import shutil
import tarfile
import tempfile
from pathlib import Path

import requests
from tqdm import tqdm

from tdescore.paths import sfd_path

logger = logging.getLogger(__name__)

SFD_URL = "https://github.com/kbarbary/sfddata/archive/master.tar.gz"

REQUIRED_FILES = [
    "SFD_dust_4096_ngp.fits",
    "SFD_dust_4096_sgp.fits",
    "SFD_mask_4096_ngp.fits",
    "SFD_mask_4096_sgp.fits",
]

CHUNK_SIZE = 1024 * 1024


class SfdDownloadError(Exception):
    """
    Error relating to downloading the sfd dust maps
    """


def sfd_files_present(directory: Path = sfd_path) -> bool:
    """
    Check whether the sfd dust maps are already available

    :param directory: directory which should contain the maps
    :return: boolean whether all required files are present
    """
    return all((directory / x).exists() for x in REQUIRED_FILES)


def download_archive(output_path: Path, url: str = SFD_URL):
    """
    Download the sfd map archive to a given path

    :param output_path: path to save the archive to
    :param url: url of the archive
    :return: None
    """
    logger.info(f"Downloading sfd maps from {url}")

    with requests.get(url, stream=True, timeout=120) as response:
        response.raise_for_status()

        total = int(response.headers.get("content-length", 0))

        with open(output_path, "wb") as output_f, tqdm(
            total=total if total > 0 else None,
            unit="B",
            unit_scale=True,
            desc="sfd maps",
        ) as progress:
            for chunk in response.iter_content(chunk_size=CHUNK_SIZE):
                output_f.write(chunk)
                progress.update(len(chunk))


def extract_archive(archive_path: Path, output_dir: Path) -> Path:
    """
    Extract the sfd map archive, and return the directory containing the maps

    :param archive_path: path of the downloaded archive
    :param output_dir: directory to extract the archive into
    :return: path of the directory containing the extracted maps
    """
    with tarfile.open(archive_path, "r:gz") as tar:
        tar.extractall(path=output_dir, filter="data")

    candidates = [x for x in output_dir.iterdir() if x.is_dir()]

    if len(candidates) != 1:
        raise SfdDownloadError(
            f"Expected exactly one directory in the sfd archive, "
            f"but found {len(candidates)} ({candidates})"
        )

    extracted = candidates[0]

    missing = [x for x in REQUIRED_FILES if not (extracted / x).exists()]

    if len(missing) > 0:
        raise SfdDownloadError(f"Archive is missing expected sfd map files: {missing}")

    return extracted


def download_sfd_maps(directory: Path = sfd_path, overwrite: bool = False):
    """
    Download the sfd dust maps, and unpack them to the expected directory

    :param directory: directory in which the maps should end up
    :param overwrite: boolean whether to redownload maps which are already present
    :return: None
    """
    if sfd_files_present(directory) and not overwrite:
        logger.info(f"sfd maps already present in {directory}, skipping download")
        return

    directory.parent.mkdir(parents=True, exist_ok=True)

    with tempfile.TemporaryDirectory(dir=directory.parent) as temp_dir:
        temp_path = Path(temp_dir)

        archive_path = temp_path / "sfddata.tar.gz"
        download_archive(archive_path)

        extract_dir = temp_path / "extracted"
        extract_dir.mkdir()
        extracted = extract_archive(archive_path, extract_dir)

        if directory.exists():
            logger.info(f"Removing existing directory {directory}")
            shutil.rmtree(directory)

        shutil.move(str(extracted), str(directory))

    logger.info(f"Saved sfd maps to {directory}")


def main():
    """
    Download the sfd dust maps from the command line

    :return: None
    """
    logging.basicConfig(level=logging.INFO)

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "-d",
        "--directory",
        type=Path,
        default=sfd_path,
        help="Directory in which to save the sfd maps",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Redownload the maps, even if they are already present",
    )
    args = parser.parse_args()

    download_sfd_maps(directory=args.directory, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
