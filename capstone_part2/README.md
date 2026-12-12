# Smart City Traffic Intelligence — Part 2: Reproducible Traffic Analytics Pipeline

## Project Overview
This project implements a reproducible Python data engineering and traffic analytics pipeline on the **Metro Interstate Traffic Volume** dataset (`data/Metro_Interstate_Traffic_Volume.csv`). It covers schema validation, data cleaning with month-specific median imputation, feature engineering, visualisations, structured logging, and a command-line analytics application.

## Project Structure
- `data/Metro_Interstate_Traffic_Volume.csv`: Raw input dataset
- `cli_app/cli.py`: Command-line mini-application for querying traffic metrics
- `figures/`: Saved visualisation charts (`hourly_traffic_demand.png`, `weekday_vs_weekend_traffic.png`, `weather_vs_traffic.png`)
- `logging_config.py`: Centralised logging setup (`setup_logging()`) for console and log file output
- `pipeline.py`: Loads, validates schema, and cleans the traffic dataset
- `feature_engineering.py`: Builds time, weather, scaled, and target features
- `visualizations.py`: Generates and saves Matplotlib traffic charts
- `pipeline.log`: Execution log output file
- `report.md`: Summary report of methodology, findings, and limitations
- `README.md`: Main project guide

## Tools and Technologies Used
- Python 3.10+
- `pandas` and `numpy` for data cleaning, validation, and feature engineering
- `matplotlib` for visualisations
- Python standard `logging` and `argparse` for logging and CLI commands
## Instructions for Running Python Code
Install dependencies and run the pipeline scripts from `capstone_part2/`:

```bash
pip install pandas numpy matplotlib
python3 pipeline.py
python3 feature_engineering.py
python3 visualizations.py
```

## Instructions for Running Mini-Application
Run the CLI traffic analytics tool (`cli_app/cli.py`) from `capstone_part2/`:

```bash
python3 cli_app/cli.py by-datetime --datetime 2016-05-01
python3 cli_app/cli.py peak-hours --top 5
python3 cli_app/cli.py compare-daytype
python3 cli_app/cli.py --debug peak-hours --top 5
## Information About Machine Learning Models
Part 2 focuses on data validation, cleaning, feature engineering, exploratory visualisations, and CLI analytics rather than training supervised or deep learning models (model training and evaluation are implemented in Part 3).
## Logging Configuration and Where Logs Are Written
- Logs are written to `pipeline.log` in `capstone_part2/` and streamed to the console.
- Modules obtain loggers via `logging.getLogger(__name__)`, and handlers are configured in the entry-point flow via `setup_logging()`.
- Log format uses `Timestamp | Level | Module | Message` across `DEBUG`, `INFO`, `WARNING`, and `ERROR` levels.
## How to Reproduce the Main Analysis or Results
1. Run `python3 pipeline.py` to validate and clean the raw dataset.
2. Run `python3 feature_engineering.py` to compute engineered features.
3. Run `python3 visualizations.py` to regenerate charts in `figures/`.
4. Run `cli_app/cli.py` commands and review `pipeline.log` and `report.md` to verify results.
## Important Assumptions or Limitations
- Cleaning and imputation rely on rule-based checks and month-specific median values, assuming monthly seasonal patterns hold.
- Outputs reflect historical dataset records and engineered features; see `report.md` for full methodology notes and limitations.
