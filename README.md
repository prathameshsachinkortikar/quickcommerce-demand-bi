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
