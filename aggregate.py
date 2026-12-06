"""Analyze the cleaned sales data from ISM2411 Lab 14."""

from pathlib import Path
import calendar
from decimal import Decimal, ROUND_HALF_UP

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import StrMethodFormatter
import pandas as pd
import seaborn as sns


ROOT = Path(__file__).resolve().parent
CHARTS = ROOT / "charts"
DOLLARS = StrMethodFormatter("${x:,.0f}")


def save_chart(fig, filename):
    fig.tight_layout()
    fig.savefig(CHARTS / filename, dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    CHARTS.mkdir(exist_ok=True)
    sales = pd.read_csv(ROOT / "data" / "clean_sales.csv", parse_dates=["order_date"])
    sns.set_theme(style="whitegrid", palette="colorblind")

    # Q1. Which region generated the most revenue?
    regions = (
        sales.groupby("region")["revenue"].sum().reset_index()
        .sort_values("revenue", ascending=False)
    )
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars = ax.bar(regions["region"], regions["revenue"],
                  color=["#0072B2", "#83B9D6", "#83B9D6", "#83B9D6"])
    ax.bar_label(bars, labels=[f"${value:,.0f}" for value in regions["revenue"]],
                 padding=4)
    ax.set(title="Total Revenue by Region", xlabel="Region", ylabel="Total revenue (USD)")
    ax.yaxis.set_major_formatter(DOLLARS)
    ax.margins(y=0.15)
    save_chart(fig, "q1_revenue_by_region.png")

    top = regions.iloc[0]
    region_average = regions["revenue"].mean()
    region_above_average = (top.revenue / region_average - 1) * 100
    print(f"{top.region} led with ${top.revenue:,.2f} in revenue, "
          f"{region_above_average:.1f}% above the regional average of ${region_average:,.2f}.")

    # Q2. When did monthly sales revenue peak?
    sales["month"] = sales["order_date"].dt.month
    monthly = sales.groupby("month")["revenue"].sum().reindex(range(1, 13), fill_value=0)
    peak = monthly.idxmax()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    ax.plot(monthly.index, monthly, marker="o", color="#0072B2")
    ax.axhline(monthly.mean(), color="#6B7280", linestyle="--", label="Monthly average")
    ax.scatter([peak], [monthly.loc[peak]], color="#D55E00", zorder=3, label="Peak month")
    ax.set(title="Monthly Revenue Trend", xlabel="Month", ylabel="Total revenue (USD)")
    ax.set_xticks(range(1, 13), list(calendar.month_abbr)[1:])
    ax.yaxis.set_major_formatter(DOLLARS)
    ax.legend(frameon=True)
    save_chart(fig, "q2_monthly_trend.png")

    month_above_average = (monthly.loc[peak] / monthly.mean() - 1) * 100
    print(f"{calendar.month_name[peak]} peaked at ${monthly.loc[peak]:,.2f}, "
          f"{month_above_average:.1f}% above the monthly average of ${monthly.mean():,.2f}.")

    # Q3. What does a typical order bring in, and how spread out are order values?
    # Exercise 5. Seaborn's histplot accepts the DataFrame and column name directly.
    # Its default bar edges also make the bin boundaries easy to see.
    revenue = sales["revenue"]
    median = revenue.median()
    median_dollars = Decimal(str(median)).quantize(Decimal("0.01"), rounding=ROUND_HALF_UP)
    mean = revenue.mean()
    fig, ax = plt.subplots(figsize=(9, 4.5))
    sns.histplot(data=sales, x="revenue", bins=20, color="#0072B2", ax=ax)
    ax.axvline(median, color="#D55E00", linewidth=2, label=f"Median ${median_dollars:,.2f}")
    ax.axvline(mean, color="#202A38", linewidth=2, linestyle="--", label=f"Mean ${mean:,.2f}")
    ax.set(title="Distribution of Order Revenue", xlabel="Revenue per order (USD)",
           ylabel="Order count")
    ax.xaxis.set_major_formatter(DOLLARS)
    ax.legend(frameon=True)
    save_chart(fig, "q3_order_distribution.png")

    print(f"Median order revenue: ${median_dollars:,.2f}. Mean order revenue: ${mean:,.2f}.")
    print("The distribution is right-skewed, so the median better represents a "
          "typical order because a small number of high-value orders pull the mean up.")

    # Q4. Which product category generates the most revenue per order on average?
    # Horizontal bars rank categories on a common scale and leave room for long labels.
    categories = sales.groupby("product_category")["revenue"].mean().sort_values()
    fig, ax = plt.subplots(figsize=(8, 5))
    bars = ax.barh(categories.index, categories,
                   color=["#0072B2" if category == categories.idxmax() else "#83B9D6"
                          for category in categories.index])
    ax.bar_label(bars, labels=[f"${value:,.0f}" for value in categories], padding=4)
    ax.set(title="Average Order Revenue by Product Category",
           xlabel="Average revenue per order (USD)", ylabel="Product category")
    ax.xaxis.set_major_formatter(DOLLARS)
    ax.margins(x=0.15)
    save_chart(fig, "q4_custom.png")
    print(f"{categories.idxmax()} had the highest category average at ${categories.max():,.2f} per order.")

    # Exercise 6. South had the most orders (1,457) and North had the highest
    # average order value ($423.03).
    by_region = sales.groupby("region").agg(
        total_revenue=("revenue", "sum"),
        order_count=("order_id", "size"),
    )
    by_region["average_order_value"] = by_region["total_revenue"] / by_region["order_count"]
    print("\nRegional revenue, order count, and average order value")
    print(by_region.round(2).to_string())
    print(f"Most orders: {by_region['order_count'].idxmax()}. "
          f"Highest average order value: {by_region['average_order_value'].idxmax()}.")

    # Self-assessment
    # 1. The highlighted bars make South and Electronics easy to find, and the peak
    #    marker calls out December. The histogram needed separate mean and median lines
    #    so a reader could see how far apart those measures are.
    # 2. South earned $575,322.98, 29.0% above the regional average. December earned
    #    $198,798.23, 31.2% above a typical month measured by the mean. Mean order
    #    revenue was $388.99, 172.0% above the median of $143.00.
    # 3. The hardest part was deciding what counted as a fair comparison. For the
    #    monthly chart I used the average of all 12 months. For the order-size chart
    #    I used the median to describe a typical order because the distribution is skewed.


if __name__ == "__main__":
    main()


