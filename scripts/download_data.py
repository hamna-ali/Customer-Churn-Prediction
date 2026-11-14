"""CLI: download and validate the IBM Telco Customer Churn dataset."""

import argparse

from churn.data.ingestion import download_raw_data, load_raw_data
from churn.logger import get_logger

logger = get_logger("download_data")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true", help="Re-download even if file exists")
    args = parser.parse_args()

    download_raw_data(force=args.force)
    df = load_raw_data()
    logger.info("Schema OK: %d rows x %d columns", *df.shape)


if __name__ == "__main__":
    main()
