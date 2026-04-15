# Specimen Hemolysis Vibration Spectrum Prediction System

## Project Overview

During laboratory specimen logistics transport, vibration is one of the major factors causing hemolysis. This system performs FFT frequency-domain analysis on vibration time-series data from specimen conveyor belts, combined with SPC control charts to detect abnormal vibration patterns. It predicts hemolysis probability before test results are available, helping laboratory technicians identify at-risk specimens in advance and reducing wasted repeat blood draws.

## Core Features

- **Vibration Data Generator**: Generates simulated conveyor belt vibration time-series data, including normal and abnormal vibration events
- **FFT Spectrum Analysis Engine**: Performs frequency-domain analysis on vibration data, extracting features such as dominant frequency, spectral centroid, spectral entropy, and frequency band energy ratios
- **SPC Control Chart Detection Engine**: Implements X-bar/S control charts based on spectral features, detecting time-series drift events
- **Hemolysis Prediction Model**: Logistic regression prediction model based on SPC drift events and vibration spectrum features
- **HTML Visualization Report**: Generates visualization reports containing vibration time-series plots, spectrum heatmaps, SPC control charts, and hemolysis risk scores
- **CLI Interactive Tool**: Provides four sub-commands: generate, analyze, report, and demo

## Technical Architecture

```
Vibration Data → FFT Spectrum Analysis → SPC Control Chart Detection → Hemolysis Prediction Model → HTML Report
    ↑                              ↑                    ↑
Data Generator                 Anomaly Detection      Visualization Engine
```

## Installation

```bash
pip install -r requirements.txt
```

## Quick Start

### 1. Generate Sample Data

```bash
# Generate vibration data for 100 specimens
python -m src.cli generate --n-specimens 100 --output data/specimens.csv

# Specify sampling rate and duration
python -m src.cli generate --n-specimens 50 --sampling-rate 1000 --duration 10 --output data/specimens.csv

# Specify random seed for reproducibility
python -m src.cli generate --n-specimens 30 --random-seed 42 --output reproducible.csv

# Specify abnormal vibration ratio (default 0.3, i.e., 30% of specimens have abnormal vibration)
python -m src.cli generate --n-specimens 50 --abnormal-ratio 0.5 --output half_risky.csv
```

### 2. Analyze Data

```bash
# Analyze a single CSV file
python -m src.cli analyze --input data/specimens.csv --output-dir output/

# Batch analyze all CSV files in a folder
python -m src.cli analyze --input ./data/ --recursive --output-dir output/

# Customize FFT window size and SPC window size
python -m src.cli analyze --input data.csv --fft-window-size 512 --spc-window-size 30

# Analyze using a specified pre-trained model
python -m src.cli analyze --input data.csv --model-path data/hemolysis_model.pkl

# Auto-train when no pre-trained model is available
python -m src.cli analyze --input data.csv --train-if-no-model

# Enable detailed log output to file
python -m src.cli analyze --input data.csv --log-level DEBUG --log-file analysis.log
```

### 3. Generate Reports

```bash
# Generate HTML visualization report based on analysis results
python -m src.cli report --input output/analysis_results.json --output report.html

# Generate individual HTML summary report cards for each specimen
python -m src.cli report --input output/analysis_results.json --cards --cards-dir specimen_cards/

# Generate individual full HTML report pages for each specimen
python -m src.cli report --input output/analysis_results.json --standalone --cards-dir specimen_reports/
```

### 4. One-Click Demo

```bash
# Standard demo (generate data + analyze + report)
python -m src.cli demo

# Demo with specified specimen count
python -m src.cli demo --n-specimens 100

# Demo with real-time alert mode enabled
python -m src.cli demo --realtime --alert-threshold 0.7

# Demo with specified output directory
python -m src.cli demo --output-dir ./demo_output/
```

### 5. View Help

```bash
# View main command help
python -m src.cli --help

# View generate sub-command help
python -m src.cli generate --help

# View analyze sub-command help
python -m src.cli analyze --help

# View report sub-command help
python -m src.cli report --help

# View demo sub-command help
python -m src.cli demo --help
```

## Configuration File

Key thresholds can be modified in `config.yaml`:

- Hemolysis amplitude threshold
- FFT window size
- SPC control limit multiplier
- Drift detection window length

## Project Structure

```
specimen-hemolysis-vibration-predictor/
├── README.md              # This file
├── requirements.txt       # Python dependencies
├── config.yaml            # Configuration file
├── .gitignore
├── buymeacoffee.png       # Donation image
├── data/                  # Data directory
├── templates/             # HTML template directory
└── src/
    ├── __init__.py
    ├── cli.py             # CLI entry point
    ├── config.py          # Configuration loader
    ├── data_generator.py  # Vibration data generator
    ├── fft_engine.py      # FFT spectrum analysis
    ├── spc_engine.py      # SPC control chart
    ├── predictor.py       # Hemolysis prediction model
    ├── reporter.py        # Report generator
    ├── data_loader.py     # Data loader
    └── simulator.py       # Sensor simulator
```

## Output Description

### CLI Output

- Hemolysis risk specimen list
- Statistical summary for each module
- Real-time alerts (color highlighted)

### HTML Report

- Specimen hemolysis risk distribution histogram
- Vibration time-series and spectrum heatmap
- SPC control chart
- High-risk specimen list table
- Per-specimen summary report cards

## Applicable Scenarios

- Hospital laboratory specimen logistics monitoring
- Conveyor equipment maintenance early warning
- Quality control department data analysis

## License

MIT License
