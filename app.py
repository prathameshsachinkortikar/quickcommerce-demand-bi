import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from pipeline import DB_PATH, build_sqlite_warehouse, load_analytics_df

st.set_page_config(
    page_title="Quick-Commerce BI & Stockout Engine",
    page_icon="⚡",
    layout="wide",
)


@st.cache_resource
def train_demand_model(df: pd.DataFrame):
    model_df = df.dropna(subset=["lag_1d_demand", "lag_7d_demand", "next_day_demand"]).copy()

    cat_cols = ["store_id", "sku_id", "category"]
    encoded = pd.get_dummies(model_df, columns=cat_cols, drop_first=False)

    feature_cols = [
        "day_of_week",
        "is_weekend",
        "rain_alert",
        "unit_price",
        "lead_time_days",
        "rolling_7d_demand",
        "lag_1d_demand",
        "lag_7d_demand",
    ] + [c for c in encoded.columns if c.startswith(("store_id_", "sku_id_", "category_"))]

    # Chronological split: last 14 days held out for validation
    unique_dates = sorted(encoded["date"].unique())
    split_date = unique_dates[-14]

    train_mask = encoded["date"] < split_date
    val_mask = encoded["date"] >= split_date

    X_train, y_train = encoded.loc[train_mask, feature_cols], encoded.loc[train_mask, "next_day_demand"]
    X_val, y_val = encoded.loc[val_mask, feature_cols], encoded.loc[val_mask, "next_day_demand"]

    rf = RandomForestRegressor(
        n_estimators=180,
        max_depth=10,
        min_samples_leaf=3,
        random_state=42,
        n_jobs=-1,
    )
    rf.fit(X_train, y_train)

    val_preds = rf.predict(X_val)
    mae = mean_absolute_error(y_val, val_preds)
    r2 = r2_score(y_val, val_preds)

    # Residual std used for safety stock buffer (95% service level z = 1.65)
    residual_std = float(np.std(y_val - val_preds))

    return rf, feature_cols, {"mae": mae, "r2": r2, "residual_std": residual_std}


def predict_next_day_restock(
    df: pd.DataFrame,
    rf: RandomForestRegressor,
    feature_cols: list[str],
    residual_std: float,
    tomorrow_rain: bool,
    tomorrow_weekend: bool,
) -> pd.DataFrame:
    latest_date = df["date"].max()
    latest = df[df["date"] == latest_date].copy()

    # Shift calendar features to tomorrow
    latest["day_of_week"] = (latest["day_of_week"] + 1) % 7
    latest["is_weekend"] = int(tomorrow_weekend)
    latest["rain_alert"] = int(tomorrow_rain)
    latest["lag_1d_demand"] = latest["true_demand"]

    encoded_latest = pd.get_dummies(latest, columns=["store_id", "sku_id", "category"], drop_first=False)
    for col in feature_cols:
        if col not in encoded_latest.columns:
            encoded_latest[col] = 0

    preds = rf.predict(encoded_latest[feature_cols])
    latest["predicted_next_day_demand"] = np.ceil(preds).astype(int)

    # Safety stock = 1.65 * forecast error * sqrt(lead_time)
    safety_stock = np.ceil(1.65 * residual_std * np.sqrt(latest["lead_time_days"])).astype(int)
    latest["target_stock_level"] = latest["predicted_next_day_demand"] + safety_stock
    latest["recommended_restock_units"] = np.maximum(
        0, latest["target_stock_level"] - latest["closing_stock"]
    )
    latest["projected_unfulfilled"] = np.maximum(
        0, latest["predicted_next_day_demand"] - latest["closing_stock"]
    )
    latest["stockout_revenue_at_risk"] = (
        latest["projected_unfulfilled"] * latest["unit_price"]
    ).round(2)

    latest["risk_status"] = np.where(
        latest["projected_unfulfilled"] > 0,
        "HIGH RISK",
        np.where(latest["recommended_restock_units"] > 0, "REORDER SOON", "HEALTHY"),
    )
    return latest


# --- Sidebar Controls ---
st.sidebar.title("⚡ Dark-Store Controls")
if st.sidebar.button("Regenerate 90-Day SQLite Logs"):
    build_sqlite_warehouse(DB_PATH, force_refresh=True)
    st.cache_resource.clear()
    st.rerun()

df = load_analytics_df(DB_PATH)
rf_model, feature_cols, metrics = train_demand_model(df)

stores = ["All Stores"] + sorted(df["store_name"].unique().tolist())
selected_store = st.sidebar.selectbox("Dark Store", stores)

categories = ["All Categories"] + sorted(df["category"].unique().tolist())
selected_cat = st.sidebar.selectbox("Category", categories)

st.sidebar.markdown("---")
st.sidebar.subheader("Tomorrow's Demand Simulator")
tomorrow_rain = st.sidebar.toggle("Simulate Rain Alert", value=True)
tomorrow_weekend = st.sidebar.toggle("Simulate Weekend Surge", value=False)

# --- Filter Historical Data ---
filtered = df.copy()
if selected_store != "All Stores":
    filtered = filtered[filtered["store_name"] == selected_store]
if selected_cat != "All Categories":
    filtered = filtered[filtered["category"] == selected_cat]

# --- Header & KPIs ---
st.title("⚡ Quick-Commerce BI & Predictive Stockout Engine")
st.caption("90-Day Dark-Store Telemetry • SQLite CTE & Window Analytics • Random Forest Replenishment")

total_rev = filtered["realized_revenue"].sum()
lost_rev = filtered["lost_revenue"].sum()
avg_fill = filtered["fill_rate_pct"].mean()
avg_sla = filtered["sla_met_pct"].mean()
avg_mins = filtered["avg_delivery_min"].mean()

c1, c2, c3, c4, c5 = st.columns(5)
c1.metric("Realized Revenue", f"₹{total_rev:,.0f}")
c2.metric("Stockout Revenue Loss", f"₹{lost_rev:,.0f}", delta=f"-{lost_rev / max(total_rev + lost_rev, 1) * 100:.1f}% leakage", delta_color="inverse")
c3.metric("Order Fill Rate", f"{avg_fill:.1f}%")
c4.metric("12-Min SLA Attainment", f"{avg_sla:.1f}%", delta=f"Avg {avg_mins:.1f} min")
c5.metric("RF Forecast MAE", f"{metrics['mae']:.2f} units", delta=f"R² = {metrics['r2']:.2f}")

st.markdown("---")

# --- Charts ---
col_left, col_right = st.columns(2)

daily_trend = (
    filtered.groupby("date", as_index=False)[["realized_revenue", "lost_revenue"]]
    .sum()
    .sort_values("date")
)
fig_rev = px.area(
    daily_trend,
    x="date",
    y=["realized_revenue", "lost_revenue"],
    title="Daily Realized Revenue vs. Stockout Revenue Loss (₹)",
    labels={"value": "INR (₹)", "date": "Date", "variable": "Metric"},
    color_discrete_map={"realized_revenue": "#00B894", "lost_revenue": "#FF6B6B"},
)
col_left.plotly_chart(fig_rev, use_container_width=True)

store_sla = (
    df.groupby("store_name", as_index=False)
    .agg(
        avg_delivery_min=("avg_delivery_min", "mean"),
        sla_met_pct=("sla_met_pct", "mean"),
        lost_revenue=("lost_revenue", "sum"),
    )
    .sort_values("lost_revenue", ascending=False)
)
fig_sla = px.bar(
    store_sla,
    x="store_name",
    y="lost_revenue",
    color="avg_delivery_min",
    title="Stockout Revenue Loss & Avg Delivery Time by Dark Store",
    labels={"store_name": "Dark Store", "lost_revenue": "Lost Revenue (₹)", "avg_delivery_min": "Avg Mins"},
    color_continuous_scale="Tealrose",
)
col_right.plotly_chart(fig_sla, use_container_width=True)

# --- Automated Restock Queue ---
st.subheader("🚨 Next-Day Predictive Restock Queue")
restock_df = predict_next_day_restock(
    df=df,
    rf=rf_model,
    feature_cols=feature_cols,
    residual_std=metrics["residual_std"],
    tomorrow_rain=tomorrow_rain,
    tomorrow_weekend=tomorrow_weekend,
)

if selected_store != "All Stores":
    restock_df = restock_df[restock_df["store_name"] == selected_store]
if selected_cat != "All Categories":
    restock_df = restock_df[restock_df["category"] == selected_cat]

display_cols = [
    "risk_status",
    "store_name",
    "sku_id",
    "sku_name",
    "category",
    "closing_stock",
    "predicted_next_day_demand",
    "recommended_restock_units",
    "stockout_revenue_at_risk",
]

st.dataframe(
    restock_df[display_cols].sort_values(
        by=["stockout_revenue_at_risk", "recommended_restock_units"], ascending=False
    ),
    use_container_width=True,
    hide_index=True,
)