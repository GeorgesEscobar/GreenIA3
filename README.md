# TP3: Model Compression Analysis Dashboard

Interactive Streamlit dashboard for analyzing model compression under energy constraints.

## Installation
```bash
git clone https://github.com/YOUR_USERNAME/GreenIA-TP3.git
cd GreenIA-TP3
python -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```

## Usage
```bash
streamlit run streamlit_app.py
```

Upload your CSV/Excel file with results and explore!

## Required Columns

- Backbone, Scenario, Accuracy (%), Model Size (MB)
- Training Time (s), Energy Consumption (kWh), CO2 Emissions (kg)
- Params (M), FLOPs (G), Latency (ms)