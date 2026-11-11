"""E-Commerce Public Dataset Dashboard (January 2017 - August 2018).

Data: E-Commerce Public Dataset provided by Dicoding (based on the Brazilian E-Commerce
Public Dataset by Olist), cleaned and exported to main_data.csv by notebook.ipynb.

Run from the project root:
    streamlit run dashboard/dashboard.py
"""
from pathlib import Path

import matplotlib.patheffects as path_effects
import matplotlib.pyplot as plt
import matplotlib.ticker as mtick
import numpy as np
import pandas as pd
import seaborn as sns
import streamlit as st
from matplotlib.colors import ListedColormap

# ----------------------------------------------------------------------
# Page setup + chart style
# ----------------------------------------------------------------------
st.set_page_config(page_title="E-Commerce Public Dataset Dashboard", page_icon="🛒", layout="wide")

# Same palette as the notebook: blue = highlight, gray = context, red = late deliveries only
MAIN_COLOR = "#2a78d6"
NEUTRAL_COLOR = "#c9c8c3"
ALERT_COLOR = "#d03b3b"
TEXT_COLOR = "#52514e"
# Red color scale for the map, starting at a visible light red instead of white
LATE_CMAP = ListedColormap(plt.cm.Reds(np.linspace(0.15, 0.95, 256)))

sns.set_theme(
    style="whitegrid",
    rc={
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.edgecolor": "#b8b7b2",
        "grid.color": "#e6e5e1",
        "axes.titleweight": "bold",
        "axes.titlesize": 13,
        "axes.labelcolor": TEXT_COLOR,
        "xtick.color": TEXT_COLOR,
        "ytick.color": TEXT_COLOR,
    },
)

# Delay groups (days after the estimated date); pd.cut includes the right edge of each bin
DELAY_BINS = [-np.inf, -8, 0, 3, 7, 14, np.inf]
DELAY_LABELS = [
    "8+ days early", "0-7 days early", "1-3 days late", "4-7 days late", "8-14 days late", "15+ days late",
]


def format_brl(value, decimals=0):
    """Full currency format, e.g. R$ 1,234 or R$ 137.37."""
    return f"R$ {value:,.{decimals}f}"


def compact_brl(value):
    """Short currency format for metrics and labels, e.g. R$ 13.45M or R$ 12.3K."""
    if abs(value) >= 1e6:
        return f"R$ {value / 1e6:.2f}M"
    if abs(value) >= 1e3:
        return f"R$ {value / 1e3:.1f}K"
    return f"R$ {value:,.0f}"


def axis_brl(value, pos=None):
    """Short tick labels for currency axes, e.g. R$ 200K, R$ 1.2M."""
    if abs(value) >= 1e6:
        return f"R$ {value / 1e6:g}M"
    if abs(value) >= 1e3:
        return f"R$ {value / 1e3:g}K"
    return f"R$ {value:g}"


def format_currency_axis(axis):
    """Apply R$ tick labels to a chart axis, with at most ~6 ticks so labels do not overlap."""
    axis.set_major_locator(mtick.MaxNLocator(nbins=6))
    axis.set_major_formatter(mtick.FuncFormatter(axis_brl))


def pretty_category(name):
    """Readable category name, e.g. health_beauty -> Health Beauty."""
    return str(name).replace("_", " ").title()


def format_pct(value):
    """Percentage with one decimal, or '-' when there is no data (NaN)."""
    return "-" if pd.isna(value) else f"{value:.1f}%"


# ----------------------------------------------------------------------
# Data loading
# ----------------------------------------------------------------------
@st.cache_data  # read the CSV once and reuse it on every interaction
def load_data():
    """Load the cleaned item-level dataset exported by the notebook."""
    df = pd.read_csv(Path(__file__).parent / "main_data.csv", parse_dates=["order_purchase_timestamp"])
    # is_late is empty for orders that were not delivered, so pandas reads it as text; map it back to booleans
    df["is_late"] = df["is_late"].map({True: True, False: False, "True": True, "False": False})
    return df


# ----------------------------------------------------------------------
# Helper functions that prepare the data for each section
# ----------------------------------------------------------------------
def create_orders_df(df):
    """One row per order (main_data.csv has one row per order item)."""
    return df.groupby("order_id", as_index=False).agg(
        customer_unique_id=("customer_unique_id", "first"),
        customer_state=("customer_state", "first"),
        order_purchase_timestamp=("order_purchase_timestamp", "first"),
        revenue=("price", "sum"),
        freight=("freight_value", "sum"),
        review_score=("review_score", "first"),
        delivery_days=("delivery_days", "first"),
        delay_days=("delay_days", "first"),
        is_late=("is_late", "first"),
    )


def create_trend_df(orders_df, freq):
    # resample() groups the orders into calendar periods (month, week, or day)
    return (
        orders_df.set_index("order_purchase_timestamp")
        .resample(freq)
        .agg({"order_id": "nunique", "revenue": "sum"})
        .rename(columns={"order_id": "orders"})
    )


def create_category_df(df):
    category = (
        df.groupby("product_category")
        .agg(revenue=("price", "sum"), items_sold=("order_item_id", "count"), orders=("order_id", "nunique"))
        .sort_values("revenue", ascending=False)
    )
    category["revenue_share"] = category["revenue"] / category["revenue"].sum() * 100
    category["cumulative_share"] = category["revenue_share"].cumsum()
    return category


def create_growth_df(df):
    """Category revenue growth, Jan-Aug 2018 vs Jan-Aug 2017 (same months in both years)."""
    jan_aug = (
        df[df["order_purchase_timestamp"].dt.month <= 8]
        .assign(year=lambda d: d["order_purchase_timestamp"].dt.year)
    )
    growth = jan_aug.pivot_table(index="product_category", columns="year", values="price",
                                 aggfunc="sum", fill_value=0)
    growth = growth.reindex(columns=[2017, 2018], fill_value=0)  # make sure both years exist as columns
    growth.columns = ["revenue_2017", "revenue_2018"]
    total_2017, total_2018 = growth["revenue_2017"].sum(), growth["revenue_2018"].sum()
    total_increase = total_2018 - total_2017
    overall_pct = (total_2018 / total_2017 - 1) * 100 if total_2017 > 0 else np.nan

    growth = growth.drop(index="unknown", errors="ignore")  # products without a category are not actionable
    growth["increase"] = growth["revenue_2018"] - growth["revenue_2017"]
    growth["growth_pct"] = (growth["revenue_2018"] / growth["revenue_2017"] - 1).replace(np.inf, np.nan) * 100
    growth["share_of_growth"] = growth["increase"] / total_increase * 100 if total_increase else np.nan
    return growth.sort_values("increase", ascending=False), total_increase, overall_pct


def create_delivery_df(orders_df):
    # Same scope as the notebook: delivered orders that have a delay value and a review score
    delivered = orders_df.dropna(subset=["delay_days", "review_score"]).copy()
    delivered["is_late"] = delivered["is_late"].astype(bool)
    delivered["delay_group"] = pd.cut(delivered["delay_days"], bins=DELAY_BINS, labels=DELAY_LABELS)
    return delivered


def create_state_df(orders_df, delivered_df):
    state = orders_df.groupby("customer_state").agg(
        customers=("customer_unique_id", "nunique"),
        orders=("order_id", "nunique"),
        revenue=("revenue", "sum"),
        freight=("freight", "sum"),
    )
    state["revenue_share"] = state["revenue"] / state["revenue"].sum() * 100
    state["freight_to_price"] = state["freight"] / state["revenue"] * 100
    delivery = delivered_df.groupby("customer_state").agg(
        late_rate=("is_late", lambda s: s.mean() * 100),
        median_delivery_days=("delivery_days", "median"),
        avg_review_score=("review_score", "mean"),
    )
    return state.join(delivery).sort_values("revenue", ascending=False)


def quintile_score(values, labels):
    """Score values 1-5 by quintile; `labels` sets the direction ([5, 4, 3, 2, 1] = lower is better).

    Same method as the notebook. When a small selection has too many ties for five bins,
    percentile ranks are used instead, which works for any number of customers.
    """
    try:
        return pd.qcut(values, q=5, labels=labels).astype(int)
    except ValueError:
        quintile = np.ceil(values.rank(method="first", pct=True) * 5).astype(int)  # 1 = lowest values
        return quintile.map(dict(zip(range(1, 6), labels)))


def create_rfm_df(orders_df):
    reference_date = orders_df["order_purchase_timestamp"].max().normalize() + pd.Timedelta(days=1)
    rfm = orders_df.groupby("customer_unique_id", as_index=False).agg(
        last_purchase=("order_purchase_timestamp", "max"),
        frequency=("order_id", "nunique"),
        monetary=("revenue", "sum"),
    )
    rfm["recency"] = (reference_date - rfm["last_purchase"].dt.normalize()).dt.days

    # Scores: quintiles for recency/monetary (same as the notebook), business rules for frequency
    rfm["R_score"] = quintile_score(rfm["recency"], labels=[5, 4, 3, 2, 1])
    rfm["M_score"] = quintile_score(rfm["monetary"], labels=[1, 2, 3, 4, 5])
    rfm["F_score"] = pd.cut(rfm["frequency"], bins=[0, 1, 2, np.inf], labels=[1, 2, 3]).astype(int)

    # Rules are checked top to bottom; each customer gets the first segment whose rule matches
    conditions = [
        (rfm["F_score"] >= 2) & (rfm["R_score"] >= 3),
        (rfm["F_score"] >= 2),
        (rfm["R_score"] >= 4) & (rfm["M_score"] >= 4),
        (rfm["R_score"] >= 4),
        (rfm["R_score"] == 3),
        (rfm["M_score"] >= 4),
    ]
    segments = ["Loyal Customers", "At-Risk Loyalists", "High-Value New", "Promising New",
                "Need Attention", "At-Risk Big Spenders"]
    rfm["segment"] = np.select(conditions, segments, default="Hibernating")
    return rfm


def style_bar_axis(ax):
    """Clean look for horizontal bar charts: no y-axis label and no horizontal grid lines."""
    ax.set_ylabel(None)
    ax.grid(axis="y", visible=False)


# ----------------------------------------------------------------------
# Sidebar filters
# ----------------------------------------------------------------------
all_df = load_data()
min_date = all_df["order_purchase_timestamp"].min().date()
max_date = all_df["order_purchase_timestamp"].max().date()
all_states = sorted(all_df["customer_state"].dropna().unique())

with st.sidebar:
    st.title("🛒 E-Commerce Public Dataset")
    st.caption("Orders placed from January 2017 to August 2018")

    date_range = st.date_input(
        "Purchase date range",
        value=(min_date, max_date),
        min_value=min_date,
        max_value=max_date,
    )
    selected_states = st.multiselect(
        "Customer state",
        options=all_states,
        placeholder="All states",
        help="Leave empty to include every state.",
    )
    st.divider()
    st.caption(
        "Revenue = sum of item prices from all orders except canceled and unavailable ones "
        "(freight not included). Amounts in Brazilian Real (R$)."
    )

# While the user is picking a range, date_input can return 0, 1, or 2 dates; fill the gaps with the data limits
dates = tuple(date_range) if isinstance(date_range, (list, tuple)) else (date_range,)
start_date = dates[0] if len(dates) > 0 else min_date
end_date = dates[1] if len(dates) > 1 else max_date

main_df = all_df[
    (all_df["order_purchase_timestamp"].dt.date >= start_date)
    & (all_df["order_purchase_timestamp"].dt.date <= end_date)
]
if selected_states:
    main_df = main_df[main_df["customer_state"].isin(selected_states)]

if main_df.empty:
    st.warning("No orders match the selected filters. Please widen the date range or state selection.")
    st.stop()

orders_df = create_orders_df(main_df)
delivered_df = create_delivery_df(orders_df)

# ----------------------------------------------------------------------
# Header & KPIs
# ----------------------------------------------------------------------
st.title("E-Commerce Public Dataset Dashboard")
st.caption("Sales, product categories, delivery performance, and customers of an online marketplace. "
           "The data comes from Olist, a Brazilian e-commerce marketplace.")
scope = ", ".join(selected_states) if selected_states else "all states"
st.markdown(f"Showing **{start_date:%d %b %Y} to {end_date:%d %b %Y}** for **{scope}**.")

col1, col2, col3, col4, col5 = st.columns(5)
col1.metric("Orders", f"{orders_df['order_id'].nunique():,}")
col2.metric("Revenue", compact_brl(orders_df["revenue"].sum()))
col3.metric("Avg order value", format_brl(orders_df["revenue"].mean(), 2))
col4.metric("Avg review score", f"{orders_df['review_score'].mean():.2f} / 5")
late_rate = delivered_df["is_late"].mean() * 100 if not delivered_df.empty else np.nan
col5.metric("Late-delivery rate", format_pct(late_rate))

tab_trend, tab_category, tab_delivery, tab_region, tab_rfm = st.tabs([
    "📈 Sales Trend", "🏷️ Product Categories", "🚚 Delivery & Satisfaction",
    "🗺️ Regional Performance", "👥 Customer Segments (RFM)",
])

# ----------------------------------------------------------------------
# Tab 1: Sales trend
# ----------------------------------------------------------------------
with tab_trend:
    st.subheader("How did orders and revenue change over time?")
    granularity = st.radio("Granularity", ["Monthly", "Weekly", "Daily"], horizontal=True)
    freq = {"Monthly": "MS", "Weekly": "W-MON", "Daily": "D"}[granularity]
    trend_df = create_trend_df(orders_df, freq)

    fig, axes = plt.subplots(2, 1, figsize=(14, 7.5), sharex=True)
    show_markers = granularity == "Monthly"
    date_format = "%b %Y" if granularity == "Monthly" else "%d %b %Y"
    for ax, column, title in zip(axes, ["orders", "revenue"], ["Number of orders", "Revenue"]):
        ax.plot(trend_df.index, trend_df[column], color=MAIN_COLOR, linewidth=2,
                marker="o" if show_markers else None, markersize=5)
        ax.set_title(f"{title} ({granularity.lower()})", loc="left")
        peak_value = trend_df[column].max()
        ax.set_ylim(0, peak_value * 1.15 if peak_value > 0 else 1)
        # Label the highest point; xytext places the text 110 points to its left
        peak_idx = trend_df[column].idxmax()
        peak_label = f"{peak_value:,.0f}" if column == "orders" else compact_brl(peak_value)
        ax.annotate(f"Peak: {peak_label}\n{peak_idx:{date_format}}",
                    xy=(peak_idx, peak_value), xytext=(-110, -5), textcoords="offset points",
                    fontsize=10, color=TEXT_COLOR, arrowprops=dict(arrowstyle="-", color=TEXT_COLOR))
    axes[0].yaxis.set_major_formatter(mtick.StrMethodFormatter("{x:,.0f}"))
    format_currency_axis(axes[1].yaxis)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    st.info(
        "**Key finding (full dataset):** revenue in Jan-Aug 2018 was **138% higher** than in Jan-Aug 2017, driven by order "
        "volume (average order value stayed around R$ 137). The peak month was **November 2017 (Black Friday)**, "
        "and growth flattened in 2018."
    )

# ----------------------------------------------------------------------
# Tab 2: Product categories
# ----------------------------------------------------------------------
with tab_category:
    st.subheader("Which product categories drove most of the growth, and which lagged behind?")
    category_df = create_category_df(main_df)
    categories_for_80 = int((category_df["cumulative_share"] < 80).sum() + 1)

    c1, c2, c3 = st.columns(3)
    c1.metric("Categories sold", f"{len(category_df)}")
    c2.metric("Categories producing 80% of revenue", f"{min(categories_for_80, len(category_df))}")
    c3.metric("Top category", pretty_category(category_df.index[0]),
              f"{category_df['revenue_share'].iloc[0]:.1f}% of revenue", delta_color="off")

    st.markdown("##### Revenue by category (selected period)")
    top_n = st.slider("Number of categories to show", min_value=5, max_value=20, value=10)
    top_df = category_df.head(top_n).reset_index()

    fig, ax = plt.subplots(figsize=(14, 0.42 * top_n + 1.5))
    top_colors = [MAIN_COLOR if i < 5 else NEUTRAL_COLOR for i in range(len(top_df))]
    ax.barh(top_df["product_category"].map(pretty_category), top_df["revenue"], color=top_colors)
    ax.set_xlim(0, top_df["revenue"].max() * 1.2)
    for i, row in top_df.iterrows():
        ax.text(row["revenue"], i, f"  {row['revenue_share']:.1f}%", va="center", fontsize=10, color=TEXT_COLOR)
    ax.invert_yaxis()
    format_currency_axis(ax.xaxis)
    ax.set_xlabel("Revenue (R$)")
    style_bar_axis(ax)
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Blue bars are the five largest categories. Labels show each category's share of total revenue.")

    st.markdown("##### Growth drivers and laggards: Jan-Aug 2018 vs Jan-Aug 2017")
    st.caption("Always compares the same eight months of both years (only the state filter applies), "
               "so the result is not affected by the date range above. Products without a category are excluded.")
    # Growth uses the full Jan 2017 - Aug 2018 data (ignoring the date filter) so both periods are always present
    growth_base = all_df[all_df["customer_state"].isin(selected_states)] if selected_states else all_df
    growth_df, total_increase, overall_pct = create_growth_df(growth_base)

    if growth_df.empty or np.isnan(overall_pct):
        st.warning("Not enough data in both periods to compare growth for this selection.")
    elif total_increase <= 0:
        st.warning(f"Revenue did not grow for this selection ({compact_brl(total_increase)} vs Jan-Aug 2017), "
                   "so growth contributions cannot be calculated.")
    else:
        g1, g2, g3 = st.columns(3)
        g1.metric("Revenue added", compact_brl(total_increase), f"{overall_pct:+.0f}% vs Jan-Aug 2017")
        g2.metric("Largest contributor", pretty_category(growth_df.index[0]),
                  f"{growth_df['share_of_growth'].iloc[0]:.1f}% of the increase", delta_color="off")
        largest = growth_df.nlargest(15, "revenue_2018").sort_values("growth_pct", ascending=False).reset_index()
        g3.metric(f"Largest {len(largest)} lagging behind overall growth",
                  f"{(largest['growth_pct'] < overall_pct).sum()} of {len(largest)}")

        # Highlight the smallest group of top categories that together contributed half of the increase
        top_growth = growth_df.head(10).reset_index()
        cumulative = top_growth["share_of_growth"].cumsum()
        half_reached = cumulative.iloc[-1] >= 50
        half_count = int((cumulative < 50).sum() + 1) if half_reached else 0
        fig, axes = plt.subplots(1, 2, figsize=(16, 6.5))
        axes[0].barh(top_growth["product_category"].map(pretty_category), top_growth["increase"],
                     color=[MAIN_COLOR if i < half_count else NEUTRAL_COLOR for i in range(len(top_growth))])
        axes[0].set_title("Revenue added, top 10 categories", loc="left")
        axes[0].set_xlim(0, max(top_growth["increase"].max(), 1) * 1.35)
        format_currency_axis(axes[0].xaxis)
        for i, row in top_growth.iterrows():
            axes[0].text(max(row["increase"], 0), i, f"  {row['share_of_growth']:.1f}% of growth",
                         va="center", fontsize=10, color=TEXT_COLOR)

        growth_values = largest["growth_pct"].fillna(0)  # NaN = no sales in 2017 (no growth rate)
        axes[1].barh(largest["product_category"].map(pretty_category), growth_values,
                     color=[MAIN_COLOR if g >= overall_pct else NEUTRAL_COLOR for g in growth_values])
        axes[1].axvline(overall_pct, color=TEXT_COLOR, linestyle="--", linewidth=1)
        axes[1].set_title(f"Growth rate, largest categories (dashed line = overall {overall_pct:.0f}%)", loc="left")
        axes[1].xaxis.set_major_formatter(mtick.PercentFormatter())
        axes[1].set_xlim(min(growth_values.min() * 1.2, 0), max(growth_values.max() * 1.18, overall_pct * 1.1))
        for i, value in enumerate(growth_values):
            axes[1].text(max(value, 0), i, f"  {value:.0f}%", va="center", fontsize=10, color=TEXT_COLOR)
        for ax in axes:
            ax.invert_yaxis()
            style_bar_axis(ax)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        left_note = (f"blue = the {half_count} categories that together contributed about half of the increase"
                     if half_reached else "growth is spread widely; the top 10 contribute less than half of the increase")
        st.caption(f"Left: {left_note}. Right: blue = grew faster than the overall rate, gray = lagged behind.")

    st.info(
        "**Key finding (full dataset):** Health & Beauty and Watches & Gifts contributed about a quarter of the 2018 revenue increase, "
        "while 9 of the 15 largest categories lagged behind overall growth. Cool Stuff was almost flat (+9%)."
    )

    with st.expander("See the full category table"):
        table = category_df.reset_index()
        table["product_category"] = table["product_category"].map(pretty_category)
        st.dataframe(
            table,
            hide_index=True,
            column_config={
                "product_category": "Category",
                "revenue": st.column_config.NumberColumn("Revenue (R$)", format="%.2f"),
                "items_sold": "Items sold",
                "orders": "Orders",
                "revenue_share": st.column_config.NumberColumn("Share (%)", format="%.2f"),
                "cumulative_share": st.column_config.NumberColumn("Cumulative share (%)", format="%.2f"),
            },
        )

# ----------------------------------------------------------------------
# Tab 3: Delivery & satisfaction
# ----------------------------------------------------------------------
with tab_delivery:
    st.subheader("How much lower are review scores when orders arrive late?")
    if delivered_df.empty:
        st.warning("No delivered orders with a review in the current selection.")
    else:
        on_time = delivered_df[~delivered_df["is_late"]]
        late = delivered_df[delivered_df["is_late"]]
        on_time_score = on_time["review_score"].mean()
        late_score = late["review_score"].mean()
        has_both = not (late.empty or on_time.empty)

        c1, c2, c3, c4 = st.columns(4)
        c1.metric("Median delivery time", f"{delivered_df['delivery_days'].median():.1f} days")
        c2.metric("Avg score: on time", "-" if on_time.empty else f"{on_time_score:.2f}")
        c3.metric("Avg score: late", "-" if late.empty else f"{late_score:.2f}",
                  f"{late_score - on_time_score:.2f} vs on time" if has_both else None)
        c4.metric("1-2 star reviews when late", "-" if late.empty else f"{(late['review_score'] <= 2).mean() * 100:.0f}%")

        # observed=False keeps every delay group on the x-axis, even when a group is empty for this selection
        group_df = delivered_df.groupby("delay_group", observed=False).agg(
            orders=("order_id", "count"),
            avg_review_score=("review_score", "mean"),
            share_1_2_star=("review_score", lambda s: (s <= 2).mean() * 100),
        ).reset_index()
        group_df["delay_group"] = group_df["delay_group"].astype(str)
        colors = [ALERT_COLOR if "late" in g else MAIN_COLOR for g in group_df["delay_group"]]
        x = np.arange(len(group_df))

        fig, axes = plt.subplots(1, 2, figsize=(16, 5.5))
        axes[0].bar(x, group_df["avg_review_score"].fillna(0), color=colors, width=0.65)
        axes[0].set_ylim(0, 5)
        axes[0].set_title("Average review score (1-5)", loc="left")
        axes[1].bar(x, group_df["share_1_2_star"].fillna(0), color=colors, width=0.65)
        axes[1].set_ylim(0, 100)
        axes[1].yaxis.set_major_formatter(mtick.PercentFormatter())
        axes[1].set_title("Share of orders rated 1 or 2 stars", loc="left")
        for i, row in group_df.iterrows():
            if row["orders"] > 0:  # only label groups that have data
                axes[0].text(i, row["avg_review_score"] + 0.08, f"{row['avg_review_score']:.2f}",
                             ha="center", color=TEXT_COLOR)
                axes[1].text(i, row["share_1_2_star"] + 1.5, f"{row['share_1_2_star']:.0f}%",
                             ha="center", color=TEXT_COLOR)
        for ax in axes:
            ax.set_xticks(x, group_df["delay_group"], fontsize=9.5)
            ax.set_xlabel("Delivery date compared with the estimated date")
            ax.grid(axis="x", visible=False)
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)
        st.caption(f"Blue = on time or early, red = late. Based on {len(delivered_df):,} delivered orders with a review.")

        monthly_late = delivered_df.set_index("order_purchase_timestamp").resample("MS")["is_late"].mean() * 100
        fig, ax = plt.subplots(figsize=(16, 3.8))
        ax.plot(monthly_late.index, monthly_late.values, color=ALERT_COLOR, linewidth=2, marker="o", markersize=4)
        ax.set_ylim(0, max(monthly_late.max() * 1.2, 1))
        ax.yaxis.set_major_formatter(mtick.PercentFormatter())
        ax.set_title("Late-delivery rate by purchase month", loc="left")
        plt.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

        st.info(
            "**Key finding (full dataset):** late orders average about **2 points lower** than on-time orders, and the score keeps "
            "dropping as delays get longer. Arriving early adds little; keeping the promised date is what matters. "
            "Late-delivery rates spiked around Black Friday 2017 and in Feb-Mar 2018."
        )

# ----------------------------------------------------------------------
# Tab 4: Regional performance
# ----------------------------------------------------------------------
with tab_region:
    st.subheader("Which states contributed the most revenue, and which had above-average late-delivery rates?")
    state_df = create_state_df(orders_df, delivered_df)
    national_late = delivered_df["is_late"].mean() * 100 if not delivered_df.empty else np.nan

    top_states = state_df.head(10).reset_index()
    fig, axes = plt.subplots(1, 2, figsize=(16, 0.5 * len(top_states) + 2), sharey=True)
    axes[0].barh(top_states["customer_state"], top_states["revenue"], color=MAIN_COLOR)
    axes[0].set_title("Revenue by customer state (top 10)", loc="left")
    format_currency_axis(axes[0].xaxis)
    axes[0].set_xlim(0, top_states["revenue"].max() * 1.22)
    for i, row in top_states.iterrows():
        axes[0].text(row["revenue"], i, f"  {row['revenue_share']:.1f}%", va="center", fontsize=10, color=TEXT_COLOR)

    late_values = top_states["late_rate"].fillna(0)
    axes[1].barh(top_states["customer_state"], late_values,
                 color=[ALERT_COLOR if v > national_late else NEUTRAL_COLOR for v in late_values])
    axes[1].axvline(national_late, color=TEXT_COLOR, linestyle="--", linewidth=1)
    axes[1].set_title(f"Late-delivery rate (dashed line = overall {format_pct(national_late)})", loc="left")
    axes[1].xaxis.set_major_formatter(mtick.PercentFormatter())
    axes[1].set_xlim(0, max(late_values.max() * 1.25, 1))
    for i, value in enumerate(late_values):
        axes[1].text(value, i, f"  {value:.1f}%", va="center", fontsize=10, color=TEXT_COLOR)
    for ax in axes:
        style_bar_axis(ax)
    axes[0].invert_yaxis()  # the panels share the y-axis, so this puts the largest state on top in both
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)
    st.caption("Red bars mark states whose late-delivery rate is above the overall rate of the current selection.")

    st.markdown("##### Geospatial view")
    st.caption("Each dot is a customer location, colored by the late-delivery rate of its state. "
               "Circle area shows each state's revenue.")
    # One point per customer (customers without coordinates are skipped)
    geo_points = main_df.dropna(subset=["lat", "lng"]).drop_duplicates("customer_unique_id")
    geo_points = geo_points.merge(state_df[["late_rate"]], left_on="customer_state", right_index=True, how="left")
    state_centers = geo_points.groupby("customer_state")[["lat", "lng"]].median().join(state_df[["revenue"]])

    fig, ax = plt.subplots(figsize=(9, 9))
    # Fixed color range (0-22%) so colors mean the same thing for every filter; the highest state rate is ~21%
    points = ax.scatter(geo_points["lng"], geo_points["lat"], c=geo_points["late_rate"], cmap=LATE_CMAP,
                        vmin=0, vmax=22, s=2, linewidths=0, rasterized=True)
    ax.scatter(state_centers["lng"], state_centers["lat"],
               s=state_centers["revenue"] / state_centers["revenue"].max() * 3000,  # circle area ~ revenue
               facecolors="none", edgecolors="#2b2b2b", linewidths=1.2, zorder=3)
    for state, row in state_centers.iterrows():
        ax.text(row["lng"], row["lat"], state, ha="center", va="center", fontsize=8.5, fontweight="bold",
                zorder=4, path_effects=[path_effects.withStroke(linewidth=2.5, foreground="white")])
    fig.colorbar(points, ax=ax, shrink=0.5, pad=0.02, label="Late-delivery rate of the state (%)")
    ax.set_aspect("equal")
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.grid(False)
    plt.tight_layout()
    map_col, table_col = st.columns([3, 2])
    with map_col:
        st.pyplot(fig)
    plt.close(fig)
    with table_col:
        st.dataframe(
            state_df.reset_index()[["customer_state", "revenue_share", "late_rate", "median_delivery_days",
                                    "avg_review_score", "freight_to_price"]],
            hide_index=True,
            height=560,
            column_config={
                "customer_state": "State",
                "revenue_share": st.column_config.NumberColumn("Revenue share (%)", format="%.1f"),
                "late_rate": st.column_config.NumberColumn("Late (%)", format="%.1f"),
                "median_delivery_days": st.column_config.NumberColumn("Median delivery (days)", format="%.1f"),
                "avg_review_score": st.column_config.NumberColumn("Avg score", format="%.2f"),
                "freight_to_price": st.column_config.NumberColumn("Freight / price (%)", format="%.1f"),
            },
        )

# ----------------------------------------------------------------------
# Tab 5: RFM segments
# ----------------------------------------------------------------------
with tab_rfm:
    st.subheader("Who are our most valuable customers?")
    rfm_df = create_rfm_df(orders_df)

    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Customers", f"{len(rfm_df):,}")
    c2.metric("Avg recency", f"{rfm_df['recency'].mean():.0f} days")
    c3.metric("Avg frequency", f"{rfm_df['frequency'].mean():.2f} orders")
    c4.metric("Avg monetary", format_brl(rfm_df["monetary"].mean(), 2))

    segment_df = rfm_df.groupby("segment").agg(
        customers=("customer_unique_id", "count"),
        avg_recency=("recency", "mean"),
        avg_frequency=("frequency", "mean"),
        avg_monetary=("monetary", "mean"),
        revenue=("monetary", "sum"),
    ).sort_values("revenue", ascending=False)
    segment_df["customers_share"] = segment_df["customers"] / segment_df["customers"].sum() * 100
    segment_df["revenue_share"] = segment_df["revenue"] / segment_df["revenue"].sum() * 100
    plot_df = segment_df.reset_index()
    highlight = {"High-Value New", "At-Risk Big Spenders"}
    colors = [MAIN_COLOR if s in highlight else NEUTRAL_COLOR for s in plot_df["segment"]]

    fig, axes = plt.subplots(1, 2, figsize=(16, 5), sharey=True)
    panels = [("customers_share", "Share of customers"), ("revenue_share", "Share of revenue")]
    for ax, (column, title) in zip(axes, panels):
        ax.barh(plot_df["segment"], plot_df[column], color=colors)
        ax.set_title(title, loc="left")
        ax.set_xlim(0, plot_df[column].max() * 1.25)
        ax.xaxis.set_major_formatter(mtick.PercentFormatter())
        for i, value in enumerate(plot_df[column]):
            ax.text(value, i, f"  {value:.1f}%", va="center", fontsize=10, color=TEXT_COLOR)
        style_bar_axis(ax)
    axes[0].invert_yaxis()
    plt.tight_layout()
    st.pyplot(fig)
    plt.close(fig)

    with st.expander("How are the segments defined?"):
        st.markdown(
            """
            Recency (R) and Monetary (M) are scored 1-5 by quintile (5 = most recent / highest spend).
            Frequency (F) is scored by rule: 1 = one order, 2 = two orders, 3 = three or more.

            | Segment | Rule |
            |---|---|
            | Loyal Customers | F ≥ 2 and R ≥ 3 |
            | At-Risk Loyalists | F ≥ 2 and R ≤ 2 |
            | High-Value New | F = 1, R ≥ 4, M ≥ 4 |
            | Promising New | F = 1, R ≥ 4, M ≤ 3 |
            | Need Attention | F = 1, R = 3 |
            | At-Risk Big Spenders | F = 1, R ≤ 2, M ≥ 4 |
            | Hibernating | F = 1, R ≤ 2, M ≤ 3 |
            """
        )
    st.dataframe(
        segment_df.reset_index(),
        hide_index=True,
        column_config={
            "segment": "Segment",
            "customers": "Customers",
            "avg_recency": st.column_config.NumberColumn("Avg recency (days)", format="%.0f"),
            "avg_frequency": st.column_config.NumberColumn("Avg frequency", format="%.2f"),
            "avg_monetary": st.column_config.NumberColumn("Avg monetary (R$)", format="%.2f"),
            "revenue": st.column_config.NumberColumn("Revenue (R$)", format="%.2f"),
            "customers_share": st.column_config.NumberColumn("Customers (%)", format="%.1f"),
            "revenue_share": st.column_config.NumberColumn("Revenue (%)", format="%.1f"),
        },
    )
    st.info(
        "**Key finding (full dataset):** only about 3% of customers ever placed a second order. **High-Value New** and "
        "**At-Risk Big Spenders** (blue) hold roughly 30% of customers but 58% of revenue, so they "
        "are the priority targets for second-order and win-back campaigns."
    )

st.caption("Data source: E-Commerce Public Dataset (Dicoding), based on the Brazilian E-Commerce Public Dataset "
           "by Olist. Built with Streamlit.")
