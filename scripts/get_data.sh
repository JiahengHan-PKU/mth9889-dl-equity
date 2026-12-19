#!/usr/bin/env bash
# Unzip the raw price parquet into data/raw/ (the zip is tracked in git, the parquet is not).
set -euo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
unzip -oq "$ROOT/data/raw/sp500_prices_with_metadata.parquet.zip" -d "$ROOT/data/raw/"
ls -lh "$ROOT/data/raw/"
