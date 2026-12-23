# quickcommerce-demand-bi
A quick-commerce Business Intelligence and predictive stockout engine built with Streamlit, SQLite, and Scikit-Learn, simulating 90 days of dark-store inventory, order flows, and delivery SLAs.

# ⚡ Quick-Commerce BI & Demand Forecasting Dashboard

An end-to-end data engineering and machine learning project simulating a high-velocity quick-commerce dark-store network (inspired by Blinkit). The application integrates SQL-based analytics with a Random Forest predictive model to identify stockout risks and optimize inventory replenishment in real time.

## 🚀 Key Features
- **Relational Data Pipeline:** Ingests raw multi-store order logs into SQLite and computes rolling windows, fill rates, and revenue impact using SQL CTEs and window functions.
- **Predictive ML Engine:** Utilizes a Scikit-Learn `RandomForestRegressor` trained on temporal features (weekends, rain alerts, lag demand) to forecast next-day SKU-level demand.
- **Interactive BI Dashboard:** Built with Streamlit and Plotly to monitor dark-store revenue loss, delivery SLAs (12-minute target), and automated restock alerts.

## 🛠️ Tech Stack
- **Python** (Pandas, NumPy, Scikit-Learn)
- **SQL / SQLite** (Window Functions, CTEs)
- **Streamlit & Plotly** (Interactive UI & Data Visualization)


# quickcommerce-demand-bi

End-to-end Business Intelligence and predictive stockout engine for a quick-commerce dark-store network (inspired by Blinkit). Built with **Python, SQLite, Scikit-Learn, Streamlit, and Plotly**, it simulates 90 days of inventory movements, order flows, and delivery SLA performance.

## Key Features
- **Relational Data Pipeline:** Loads multi-store order and inventory logs into SQLite and computes rolling demand, fill rates, and lost-revenue metrics using SQL CTEs and window functions.
- **Predictive Demand & Stockout Engine:** Trains a `RandomForestRegressor` on calendar and operational signals (weekends, rain alerts, lagged SKU demand) to forecast next-day SKU demand and flag reorder risks.
- **Interactive BI Dashboard:** Streamlit + Plotly views for dark-store revenue leakage, SLA attainment (12-minute target), and prioritized replenishment queues.

## Tech Stack
- **Data & ML:** Python, Pandas, NumPy, Scikit-Learn
- **Storage & Analytics SQL:** SQLite (CTEs, window functions)
- **Visualization & App:** Streamlit, Plotly

## Project Structure (Suggested)
```text
quickcommerce-demand-bi/
├── data/               # Simulated 90-day CSV/SQLite fixtures
├── sql/                # Schema, CTEs, and window-function queries
├── src/
│   ├── simulate.py     # Synthetic dark-store & weather/SLA generator
│   ├── pipeline.py     # SQLite ingestion & feature engineering
│   ├── train.py        # Time-aware train/val split & model export
│   └── metrics.py      # Fill rate, SLA %, stockout revenue loss
├── app.py              # Streamlit dashboard
└── requirements.txt