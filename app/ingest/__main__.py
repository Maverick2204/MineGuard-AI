"""CLI: ``python -m app.ingest [sensors|docs|all] [--force]``."""

import argparse
import logging

from app.ingest.documents import ingest_documents
from app.ingest.sensors import ingest_sensors
from app.logging_setup import configure_logging


def main() -> None:
    """Run the requested ingestion steps."""
    parser = argparse.ArgumentParser(description="Load sensor data and regulation documents into Postgres")
    parser.add_argument("what", nargs="?", choices=["sensors", "docs", "all"], default="all")
    parser.add_argument("--force", action="store_true", help="reload sensor data even if already loaded")
    args = parser.parse_args()
    configure_logging()
    log = logging.getLogger("app.ingest")
    if args.what in ("sensors", "all"):
        log.info("sensors: %s", ingest_sensors(force=args.force))
    if args.what in ("docs", "all"):
        log.info("documents: %s", ingest_documents())


if __name__ == "__main__":
    main()
