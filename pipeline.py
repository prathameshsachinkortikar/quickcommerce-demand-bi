import sqlite3
from pathlib import Path
import numpy as np
import pandas as pd

DB_PATH = Path("darkstore_bi.db")


def simulate_darkstore_data(days: int = 90, seed: int = 42) -> pd.DataFrame:
    rng = np.random.default_rng(seed)

    stores = [
        ("DS-BLR-01", "Koramangala Hub", 1.25),
        ("DS-BLR-02", "Indiranagar Hub", 1.15),
        ("DS-MUM-01", "Powai Hub", 1.10),
        ("DS-MUM-02", "Bandra West Hub", 1.20),
    ]

    skus = [
        ("SKU-101", "Toned Milk 1L", "Dairy", 62.0, 95, 1.0),
        ("SKU-102", "Brown Bread 400g", "Bakery", 50.0, 70, 1.0),
        ("SKU-103", "Robusta Bananas 6pc", "Fresh", 45.0, 80, 1.0),
        ("SKU-104", "Cold Brew Coffee", "Beverages", 120.0, 45, 1.5),
        ("SKU-105", "Classic Salted Chips", "Snacks", 30.0, 110, 1.0),
        ("SKU-106", "Tub Ice Cream 500ml", "Frozen", 240.0, 35, 2.0),
        ("SKU-107", "Farm Eggs 6pc", "Dairy", 58.0, 65, 1.0),
        ("SKU-108", "Electrolyte ORS Pack", "Pharma", 35.0, 60, 1.5),
    ]

    dates = pd.date_range(end=pd.Timestamp.today().normalize(), periods=days, freq="D")
    rows = []

    for store_id, store_name, store_mult in stores:
        for sku_id, sku_name, category, price, base_demand, lead_time_days in skus:
            stock = int(base_demand * store_mult * 1.4)
            reorder_point = int(base_demand * store_mult * 0.9)
            reorder_qty = int(base_demand * store_mult * 1.6)

            for dt in dates:
                is_weekend = int(dt.dayofweek >= 5)
                rain_alert = int(rng.random() < (0.28 if is_weekend else 0.16))

                # Demand shock on weekends and rainy days
                weather_boost = 1.28 if rain_alert else 1.0
                weekend_boost = 1.22 if is_weekend else 1.0
                noise = rng.normal(1.0, 0.14)

                true_demand = max(
                    1,
                    int(round(base_demand * store_mult * weather_boost * weekend_boost * noise)),
                )

                opening_stock = stock
                fulfilled_units = min(opening_stock, true_demand)
                unfulfilled_units = max(0, true_demand - opening_stock)
                closing_stock = opening_stock - fulfilled_units

                # Automated replenishment cycle at end of day
                restocked_units = reorder_qty if closing_stock <= reorder_point else 0
                stock = closing_stock + restocked_units

                # Delivery time in minutes (target <= 12 min)
                base_delivery = 9.2 + (2.8 if rain_alert else 0.0) + (1.1 if is_weekend else 0.0)
                avg_delivery_min = round(float(np.clip(rng.normal(base_delivery, 1.4), 6.0, 22.0)), 1)
                sla_met_pct = round(
                    float(np.clip(100.0 - max(0.0, (avg_delivery_min - 10.5) * 9.5), 45.0, 100.0)),
                    1,
                )

                rows.append(
                    {
                        "date": dt.strftime("%Y-%m-%d"),
                        "day_of_week": int(dt.dayofweek),
                        "is_weekend": is_weekend,
                        "rain_alert": rain_alert,
                        "store_id": store_id,
                        "store_name": store_name,
                        "sku_id": sku_id,
                        "sku_name": sku_name,
                        "category": category,
                        "unit_price": price,
                        "lead_time_days": lead_time_days,
                        "opening_stock": opening_stock,
                        "true_demand": true_demand,
                        "fulfilled_units": fulfilled_units,
                        "unfulfilled_units": unfulfilled_units,
                        "closing_stock": closing_stock,
                        "restocked_units": restocked_units,
                        "avg_delivery_min": avg_delivery_min,
                        "sla_met_pct": sla_met_pct,
                    }
                )

    return pd.DataFrame(rows)


def build_sqlite_warehouse(db_path: Path = DB_PATH, force_refresh: bool = False) -> None:
    if db_path.exists() and not force_refresh:
        return

    df = simulate_darkstore_data()
    with sqlite3.connect(db_path) as conn:
        df.to_sql("raw_darkstore_logs", conn, if_exists="replace", index=False)

        conn.executescript(
            """
            CREATE INDEX IF NOT EXISTS idx_logs_store_sku_date
            ON raw_darkstore_logs (store_id, sku_id, date);

            DROP VIEW IF EXISTS vw_sku_analytics;
            CREATE VIEW vw_sku_analytics AS
            WITH base_metrics AS (
                SELECT
                    date,
                    day_of_week,
                    is_weekend,
                    rain_alert,
                    store_id,
                    store_name,
                    sku_id,
                    sku_name,
                    category,
                    unit_price,
                    lead_time_days,
                    opening_stock,
                    true_demand,
                    fulfilled_units,
                    unfulfilled_units,
                    closing_stock,
                    restocked_units,
                    avg_delivery_min,
                    sla_met_pct,
                    ROUND(fulfilled_units * unit_price, 2) AS realized_revenue,
                    ROUND(unfulfilled_units * unit_price, 2) AS lost_revenue,
                    ROUND(100.0 * fulfilled_units / NULLIF(true_demand, 0), 2) AS fill_rate_pct
                FROM raw_darkstore_logs
            )
            SELECT
                *,
                ROUND(
                    AVG(true_demand) OVER (
                        PARTITION BY store_id, sku_id
                        ORDER BY date
                        ROWS BETWEEN 6 PRECEDING AND CURRENT ROW
                    ),
                    2
                ) AS rolling_7d_demand,
                LAG(true_demand, 1) OVER (
                    PARTITION BY store_id, sku_id
                    ORDER BY date
                ) AS lag_1d_demand,
                LAG(true_demand, 7) OVER (
                    PARTITION BY store_id, sku_id
                    ORDER BY date
                ) AS lag_7d_demand,
                LEAD(true_demand, 1) OVER (
                    PARTITION BY store_id, sku_id
                    ORDER BY date
                ) AS next_day_demand
            FROM base_metrics;
            """
        )


def load_analytics_df(db_path: Path = DB_PATH) -> pd.DataFrame:
    build_sqlite_warehouse(db_path=db_path, force_refresh=False)
    with sqlite3.connect(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM vw_sku_analytics ORDER BY date, store_id, sku_id", conn)
        