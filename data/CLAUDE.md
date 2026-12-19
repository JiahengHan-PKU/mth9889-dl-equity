# data/

- `raw/`: S&P 500 daily prices (`.parquet.zip` tracked; unzip with `scripts/get_data.sh`), sector metadata, FF5 daily
  factors (percent). See `researchers/hao/docs/DATA_README.md` for a verified data dictionary.
- `interim/`, `processed/`: derived artefacts, git-ignored. Anything here must be reproducible from code.
