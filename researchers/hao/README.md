# Systematic Equity Strategy

Open Report.html for the final report and 15 figures. The notebook contains saved outputs.

## Review experiments

- docs/EXPERIMENT_LOG.md records experiments and decisions. See docs/REFERENCES.md for sources.
- Start in cache/results/ with ablation.csv, strategy_performance_metrics.csv and strategy_equity_curves.csv. See signal_ic.csv and significance.csv for signal comparisons.
- Parquet files contain scores and logs. The .pt files contain saved model checkpoints. Historical experiments may only appear in the log.

## Run the project

1. Extract the project ZIP. Extract Equity_Data.zip into the same directory so data/ is next to systematic_equity_strategy.ipynb. See docs/DATA_README.md.
2. In a fresh Python environment run python -m pip install -r requirements.txt and then jupyter lab from this directory. Dependencies are inferred from imports and unpinned.
3. Open systematic_equity_strategy.ipynb and run cells in order. Keep reference/ alongside the five Python modules. notebook_src/ contains notebook generation sources.
4. Work on a copy to preserve saved results. Existing scores may be reused. Large panel, factor, model-array and covariance caches are omitted, so rebuilding can take time. Full retraining has not been tested in this package.
