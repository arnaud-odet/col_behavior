# colbesp — Collective Behavior Analysis for Rugby Union

A Python pipeline for processing GPS tracking data and analyzing collective behavior in rugby union.

## Repository Structure

```
col_behavior/
├── colbesp/                        # Core package
│   ├── __init__.py
│   ├── constants.py                # Field dimensions, stadium GPS, player mappings, paths
│   ├── coordinates.py              # GPS lat/lon → field-aligned Cartesian conversion
│   ├── group.py                    # Group and Player classes for subgroup analysis
│   ├── plots.py                    # Plotting: heatmaps, Voronoi, angular histograms, fields
│   ├── animations.py               # Animated GIFs and LaTeX frame sequences
│   ├── utils.py                    # Console helpers, DataFrame querying, Jaccard similarity
│   └── usc/                        # US Colomiers-specific pipeline
│       ├── data.py                 # Aggregator: parallel game processing → CSVs
│       ├── data_preparation.py     # SequenceExtractor: positions → ML-ready numpy arrays
│       ├── eda.py                  # EDA: action progress metrics
│       ├── feature_engineering.py  # Velocity, goal angle, centroids, dispersion, polarization
│       ├── main.py                 # Entry point: runs full pipeline
│       ├── preprocessing.py        # Game class: raw GPS → enriched position data
│       └── scraping.py             # Web scraper for player lineups
├── notebook.ipynb                  # Exploratory analysis: dispersion/polarization vs. performance
├── requirements.txt
├── setup.py
└── README_data.md                  # Dataset documentation
```

## Pipeline

1. **Scraping** — Fetch player lineups from web (`scraping.py`)
2. **Coordinate transformation** — Convert GPS lat/lon to field-aligned meters (`coordinates.py`)
3. **Preprocessing** — Per-game pipeline: smoothing, ball tracking, substitutions, card handling (`preprocessing.py`)
4. **Feature engineering** — Velocity, goal angle, team centroid, dispersion, polarization (`feature_engineering.py`)
5. **Aggregation** — Parallel processing of all games into unified CSVs (`data.py`)
6. **Sequence extraction** — Fixed-length windows for sequence prediction models (`data_preparation.py`)
7. **Analysis** — Relate collective metrics to performance via regression (`notebook.ipynb`)

## Module Reference

| Module | Key Components |
|---|---|
| `constants` | `USC` dict, `opponents_stadium_dict`, `x_max`/`y_max`, player name mappings |
| `coordinates` | `process_field()`, `process_player_xy()` |
| `group` | `Group` (centroid, dispersion, polarization, convex hull), `Player` |
| `plots` | `plot_field()`, `plot_bivariate_heatmap()`, `plot_voronoi()`, `plot_angular_histplot()` |
| `animations` | `create_animatation_from_action()`, `save_frame_by_frame_animatation_from_action()` |
| `utils` | `custom_query()`, `jaccard_similarity()`, progress display helpers |
| `usc.data` | `Aggregator` class |
| `usc.data_preparation` | `SequenceExtractor` class |
| `usc.feature_engineering` | `feature_engineering_pipeline()`, `process_individual_movement()`, `create_centroids_df()` |
| `usc.preprocessing` | `Game` class (13-step per-game pipeline) |
| `usc.scraping` | `scrap_player_number()` |
| `usc.eda` | `compute_progress_metrics()` |

## Installation

```bash
pip install -e .
```

Requires Python 3.8+ with dependencies listed in `requirements.txt` (pandas, numpy, geopandas, scipy, matplotlib, seaborn, scikit-learn, statsmodels, etc.).

## Usage

Run the full pipeline:

```bash
python -m colbesp.usc.main
```

For exploratory analysis, see `notebook.ipynb`.

## Data

The data is available [here](https://entrepot.recherche.data.gouv.fr/dataset.xhtml?persistentId=doi:10.57745/AHCULP)

## Dependencies

pandas, numpy, geopandas, shapely, scipy, matplotlib, seaborn, scikit-learn, statsmodels, beautifulsoup4, requests, tqdm
