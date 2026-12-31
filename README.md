# Pkl Analyzer

A command-line Python utility that recursively scans a directory and its subdirectories for `.pkl` files, extracts numeric payloads across nested Python/NumPy/Pandas structures, computes comprehensive descriptive statistics, exports multi-format summary tables, and generates publication-ready diagnostic plots.

## Features

- **Recursive Discovery:** Automatically traverses nested directory trees (`*.pkl`) and preserves relative paths and subfolder groupings.
- **Flexible Payload Extraction:** Handles `pandas.DataFrame`, `pandas.Series`, `numpy.ndarray`, Python `dict`, `list`, `tuple`, `set`, and scalar numeric objects.
- **Comprehensive Statistical Profiling:** Computes central tendency, dispersion, tail quantiles, energy norms, data quality ratios, and distribution shape metrics at three levels:
  - Per-file statistics
  - Subfolder-aggregated statistics
  - Global pooled statistics across all valid numeric entries
- **Multi-Format Exports:** Saves results as `.csv`, `.pkl`, and a multi-sheet `.xlsx` workbook.
- **Automated Visualization:** Produces five high-resolution (200 DPI) summary charts comparing means, spreads, quantile bands, subfolder boxplots, and skewness/kurtosis profiles.

## Installation

1. Clone the repository:
   ```bash
   git clone [https://github.com/alexcarregsa/pkt-analyzer.git](https://github.com/alexcarregsa/pkt-analyzer.git
   cd pkt-analyzer
    ```
