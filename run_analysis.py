import os
os.environ.setdefault("MPLCONFIGDIR", "/tmp/mplconfig")

import json
import math
import re
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib import font_manager

ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data"
SQL_PATH = ROOT / "sql" / "01_business_metrics_and_pareto.sql"
CHART_DIR = ROOT / "charts"
OUT_DIR = ROOT / "outputs"
DB_PATH = DATA_DIR / "olist.db"

CHART_DIR.mkdir(parents=True, exist_ok=True)
OUT_DIR.mkdir(parents=True, exist_ok=True)


def configure_chinese_font():
    preferred = [
        "/System/Library/Fonts/Hiragino Sans GB.ttc",
        "/System/Library/Fonts/STHeiti Medium.ttc",
        "/System/Library/Fonts/STHeiti Light.ttc",
        "/System/Library/Fonts/Supplemental/Arial Unicode.ttf",
    ]
    chosen_name = None
    for fp in preferred:
        if Path(fp).exists():
            font_manager.fontManager.addfont(fp)
            prop = font_manager.FontProperties(fname=fp)
            chosen_name = prop.get_name()
            break
    if chosen_name:
        plt.rcParams["font.sans-serif"] = [chosen_name, "DejaVu Sans"]
    plt.rcParams["axes.unicode_minus"] = False


TABLE_MAP = {
    "orders": "olist_orders_dataset.csv",
    "customers": "olist_customers_dataset.csv",
    "order_items": "olist_order_items_dataset.csv",
    "products": "olist_products_dataset.csv",
    "order_payments": "olist_order_payments_dataset.csv",
    "order_reviews": "olist_order_reviews_dataset.csv",
    "sellers": "olist_sellers_dataset.csv",
    "category_translation": "product_category_name_translation.csv",
}


def build_sqlite_db() -> sqlite3.Connection:
    if DB_PATH.exists():
        DB_PATH.unlink()
    conn = sqlite3.connect(str(DB_PATH))
    for tbl, csv_name in TABLE_MAP.items():
        df = pd.read_csv(DATA_DIR / csv_name)
        df.to_sql(tbl, conn, index=False, if_exists="replace")
        print(f"[DB] Loaded {tbl}: {len(df):,} rows")

    cur = conn.cursor()
    cur.executescript(
        """
        CREATE INDEX idx_orders_id ON orders(order_id);
        CREATE INDEX idx_orders_cust ON orders(customer_id);
        CREATE INDEX idx_orders_status ON orders(order_status);
        CREATE INDEX idx_cust_id ON customers(customer_id);
        CREATE INDEX idx_cust_uid ON customers(customer_unique_id);
        CREATE INDEX idx_items_order ON order_items(order_id);
        CREATE INDEX idx_items_prod ON order_items(product_id);
        CREATE INDEX idx_prod_id ON products(product_id);
        CREATE INDEX idx_rev_order ON order_reviews(order_id);
        """
    )
    conn.commit()
    return conn


def run_named_sql_queries(conn: sqlite3.Connection) -> dict:
    raw_sql = SQL_PATH.read_text(encoding="utf-8")
    parts = re.split(r"--\s*@name:\s*(\w+)", raw_sql)
    results = {}
    for i in range(1, len(parts), 2):
        name = parts[i].strip()
        stmt = parts[i + 1].strip()
        # Trim trailing comment headers belonging to the next block
        stmt = re.sub(r"(--\s*-{10,}[\s\S]*)$", "", stmt).strip()
        df = pd.read_sql_query(stmt, conn)
        df.to_csv(OUT_DIR / f"{name}.csv", index=False)
        results[name] = df
        print(f"[SQL] {name}: {len(df):,} rows")
    return results


def run_rfm_segmentation(rfm_df: pd.DataFrame):
    df = rfm_df.copy()
    total_users = len(df)
    repeat_mask = df["frequency"] >= 2

    # Hybrid RFM + K-Means addressing extreme F=1 skew (~97% single-order buyers)
    single_df = df.loc[~repeat_mask].copy()
    feats = np.column_stack([
        single_df["recency_days"].values.astype(float),
        np.log1p(single_df["monetary"].values.astype(float)),
    ])
    scaler = StandardScaler()
    feats_scaled = scaler.fit_transform(feats)

    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    clusters = km.fit_predict(feats_scaled)
    single_df["cluster"] = clusters

    # Map clusters deterministically by centroid characteristics:
    # 1) Highest log_monetary centroid -> 高客单潜力单次客
    # 2) Among remaining two, smaller recency -> 新近常规单次客, larger recency -> 沉睡流失单次客
    c_stats = (
        single_df.groupby("cluster")
        .agg(mean_r=("recency_days", "mean"), mean_m=("monetary", "mean"))
    )
    high_m_cluster = int(c_stats["mean_m"].idxmax())
    rem = [c for c in c_stats.index if c != high_m_cluster]
    if c_stats.loc[rem[0], "mean_r"] < c_stats.loc[rem[1], "mean_r"]:
        recent_cluster, dormant_cluster = int(rem[0]), int(rem[1])
    else:
        recent_cluster, dormant_cluster = int(rem[1]), int(rem[0])

    cmap = {
        high_m_cluster: "高客单潜力单次客",
        recent_cluster: "新近活跃单次客",
        dormant_cluster: "沉睡流失单次客",
    }
    df["segment"] = "复购核心价值客(F>=2)"
    df.loc[~repeat_mask, "segment"] = single_df["cluster"].map(cmap).values

    order_seg = ["复购核心价值客(F>=2)", "高客单潜力单次客", "新近活跃单次客", "沉睡流失单次客"]
    seg_summary = (
        df.groupby("segment")
        .agg(
            user_cnt=("customer_unique_id", "count"),
            avg_recency=("recency_days", "mean"),
            avg_freq=("frequency", "mean"),
            avg_monetary=("monetary", "mean"),
            total_gmv=("monetary", "sum"),
        )
        .reindex(order_seg)
        .reset_index()
    )
    seg_summary["user_share_pct"] = (seg_summary["user_cnt"] * 100.0 / total_users).round(2)
    seg_summary["gmv_share_pct"] = (seg_summary["total_gmv"] * 100.0 / seg_summary["total_gmv"].sum()).round(2)
    seg_summary.to_csv(OUT_DIR / "rfm_segments_summary.csv", index=False)
    return df, seg_summary


def run_logistics_logit_regression(conn: sqlite3.Connection) -> dict:
    query = """
    WITH order_gmv AS (
        SELECT
            order_id,
            COUNT(order_item_id) AS item_cnt,
            SUM(price) AS price_sum,
            SUM(freight_value) AS freight_sum,
            SUM(price + freight_value) AS total_gmv
        FROM order_items
        GROUP BY order_id
    ),
    dedup_rev AS (
        SELECT
            order_id,
            CAST(review_score AS INTEGER) AS review_score,
            ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY review_answer_timestamp DESC) AS rn
        FROM order_reviews
        WHERE review_score IS NOT NULL
    )
    SELECT
        o.order_id,
        r.review_score,
        CASE WHEN r.review_score <= 2 THEN 1 ELSE 0 END AS is_bad_review,
        julianday(o.order_delivered_customer_date) - julianday(o.order_estimated_delivery_date) AS delay_days,
        g.item_cnt,
        g.total_gmv,
        g.freight_sum * 1.0 / NULLIF(g.total_gmv, 0) AS freight_ratio
    FROM orders o
    INNER JOIN order_gmv g ON o.order_id = g.order_id
    INNER JOIN dedup_rev r ON o.order_id = r.order_id AND r.rn = 1
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
      AND o.order_estimated_delivery_date IS NOT NULL
      AND g.total_gmv > 0
    """
    df = pd.read_sql_query(query, conn).dropna()
    df["is_delayed"] = (df["delay_days"] > 0).astype(int)
    df["delay_days_pos"] = np.clip(df["delay_days"], 0, 60)
    df["log_gmv"] = np.log1p(df["total_gmv"])

    # Model 1: Binary delay indicator controlling for order GMV, freight share, and item count
    X1 = sm.add_constant(df[["is_delayed", "log_gmv", "freight_ratio", "item_cnt"]])
    y = df["is_bad_review"]
    m1 = sm.Logit(y, X1).fit(disp=False)

    # Model 2: Positive delay days controlling for same confounders
    X2 = sm.add_constant(df[["delay_days_pos", "log_gmv", "freight_ratio", "item_cnt"]])
    m2 = sm.Logit(y, X2).fit(disp=False)

    ontime_bad = df.loc[df["is_delayed"] == 0, "is_bad_review"].mean() * 100.0
    delayed_bad = df.loc[df["is_delayed"] == 1, "is_bad_review"].mean() * 100.0
    severe_bad = df.loc[df["delay_days"] > 7, "is_bad_review"].mean() * 100.0

    or_delayed = float(np.exp(m1.params["is_delayed"]))
    ci_low, ci_high = np.exp(m1.conf_int().loc["is_delayed"])
    or_per_day = float(np.exp(m2.params["delay_days_pos"]))

    reg_table = pd.DataFrame({
        "variable": m1.params.index,
        "coef": m1.params.values,
        "std_err": m1.bse.values,
        "z_stat": m1.tvalues.values,
        "p_value": m1.pvalues.values,
        "odds_ratio": np.exp(m1.params.values),
    })
    reg_table.to_csv(OUT_DIR / "logit_regression_results.csv", index=False)

    return {
        "n_obs": int(len(df)),
        "delayed_order_share_pct": round(float(df["is_delayed"].mean() * 100.0), 2),
        "ontime_bad_review_pct": round(float(ontime_bad), 2),
        "delayed_bad_review_pct": round(float(delayed_bad), 2),
        "severe_gt7d_bad_review_pct": round(float(severe_bad), 2),
        "adj_odds_ratio_delayed": round(or_delayed, 2),
        "adj_or_95ci": [round(float(ci_low), 2), round(float(ci_high), 2)],
        "adj_odds_ratio_per_delay_day": round(or_per_day, 3),
        "z_stat_delayed": round(float(m1.tvalues["is_delayed"]), 2),
        "p_value_delayed": float(m1.pvalues["is_delayed"]),
        "pseudo_r2_m1": round(float(m1.prsquared), 4),
    }


def design_ab_test(baseline_rate: float, target_abs_lift: float, alpha: float = 0.05, power: float = 0.80) -> dict:
    p1 = baseline_rate
    p2 = baseline_rate + target_abs_lift
    p_bar = 0.5 * (p1 + p2)
    z_alpha = stats.norm.ppf(1 - alpha / 2)
    z_beta = stats.norm.ppf(power)
    num = (
        z_alpha * math.sqrt(2 * p_bar * (1 - p_bar))
        + z_beta * math.sqrt(p1 * (1 - p1) + p2 * (1 - p2))
    ) ** 2
    n_per_group = math.ceil(num / ((p2 - p1) ** 2))
    return {
        "baseline_repeat_rate_pct": round(p1 * 100, 2),
        "target_repeat_rate_pct": round(p2 * 100, 2),
        "mde_abs_pct": round(target_abs_lift * 100, 2),
        "alpha": alpha,
        "power": power,
        "n_per_group": int(n_per_group),
        "total_sample_needed": int(n_per_group * 2),
    }


def plot_charts(sql_res: dict, seg_summary: pd.DataFrame):
    # Chart 1: Monthly GMV & Orders Dual-Axis Trend
    m_df = sql_res["monthly_kpis"].copy()
    fig, ax1 = plt.subplots(figsize=(10, 4.8), dpi=300)
    x = np.arange(len(m_df))
    bars = ax1.bar(x, m_df["gmv"] / 1e4, width=0.58, color="#3b82f6", alpha=0.85, label="月度 GMV (万 BRL)")
    ax1.set_ylabel("月度 GMV（万雷亚尔 BRL）", fontsize=10.5, color="#1d4ed8")
    ax1.set_xticks(x)
    ax1.set_xticklabels(m_df["order_month"], rotation=38, ha="right", fontsize=8.8)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(x, m_df["total_orders"], color="#ef4444", marker="o", linewidth=2.1, markersize=5, label="已履约订单量")
    ax2.set_ylabel("月度订单量（单）", fontsize=10.5, color="#b91c1c")

    peak_idx = int(m_df["gmv"].idxmax())
    ax1.annotate(
        f"黑五大促峰值 ({m_df.loc[peak_idx, 'order_month']})\nGMV {m_df.loc[peak_idx, 'gmv']/1e4:.1f}万 / {m_df.loc[peak_idx, 'total_orders']:,}单",
        xy=(peak_idx, m_df.loc[peak_idx, "gmv"] / 1e4),
        xytext=(max(0, peak_idx - 5.2), m_df.loc[peak_idx, "gmv"] / 1e4 * 0.92),
        arrowprops=dict(arrowstyle="->", color="#1e3a8a", lw=1.2),
        fontsize=8.8,
        bbox=dict(boxstyle="round,pad=0.3", fc="#eff6ff", ec="#3b82f6", lw=0.8),
    )

    plt.title("Olist 平台月度 GMV 与订单量增长趋势（2017.01 - 2018.08）", fontsize=12.5, fontweight="bold", pad=12)
    lines1, labels1 = ax1.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax1.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "01_monthly_gmv_orders_trend.png")
    plt.close(fig)

    # Chart 2: Category Pareto 80/20
    c_df = sql_res["category_pareto"].head(20).copy()
    all_cat = sql_res["category_pareto"]
    top80_cnt = int((all_cat["cum_gmv_share_pct"] <= 80.0).sum() + 1)

    fig, ax1 = plt.subplots(figsize=(10.5, 5.0), dpi=300)
    x = np.arange(len(c_df))
    ax1.bar(x, c_df["category_gmv"] / 1e4, color="#2563eb", alpha=0.86, width=0.62, label="品类 GMV (万 BRL)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(c_df["category_en"], rotation=42, ha="right", fontsize=8.5)
    ax1.set_ylabel("品类累计 GMV（万 BRL）", fontsize=10.5, color="#1e40af")
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    ax2 = ax1.twinx()
    ax2.plot(x, c_df["cum_gmv_share_pct"], color="#f59e0b", marker="s", linewidth=2.2, markersize=4.8, label="全站累计 GMV 占比 (%)")
    ax2.axhline(80, color="#dc2626", linestyle="--", linewidth=1.2, label=f"80% 帕累托线 (Top {top80_cnt}/{len(all_cat)} 品类)")
    ax2.set_ylabel("全站累计 GMV 占比 (%)", fontsize=10.5, color="#b45309")
    ax2.set_ylim(0, 100)

    plt.title(f"Top 20 核心商品品类 GMV 帕累托分布（前 {top80_cnt} 个品类贡献全站 80% GMV）", fontsize=12, fontweight="bold", pad=12)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center right", frameon=True, fontsize=8.8)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "02_category_pareto_80_20.png")
    plt.close(fig)

    # Chart 3: RFM User Segments — User Share vs GMV Share
    fig, ax = plt.subplots(figsize=(9.2, 4.8), dpi=300)
    x = np.arange(len(seg_summary))
    w = 0.35
    b1 = ax.bar(x - w / 2, seg_summary["user_share_pct"], width=w, color="#60a5fa", label="用户规模占比 (%)")
    b2 = ax.bar(x + w / 2, seg_summary["gmv_share_pct"], width=w, color="#1d4ed8", label="GMV 贡献占比 (%)")
    ax.set_xticks(x)
    ax.set_xticklabels(seg_summary["segment"], fontsize=9.5)
    ax.set_ylabel("占比 (%)", fontsize=10.5)
    ax.set_ylim(0, max(seg_summary["user_share_pct"].max(), seg_summary["gmv_share_pct"].max()) * 1.18)
    ax.grid(axis="y", linestyle="--", alpha=0.35)

    for bars in (b1, b2):
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width() / 2, h + 0.8, f"{h:.1f}%", ha="center", va="bottom", fontsize=8.5)

    plt.title("RFM + K-Means 精细化用户分层：人群规模与 GMV 贡献对比", fontsize=12, fontweight="bold", pad=12)
    ax.legend(frameon=True, fontsize=9.5)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "03_rfm_user_segments.png")
    plt.close(fig)

    # Chart 4: Delivery Delay Impact on Bad Review Rate & Avg Score
    d_df = sql_res["delivery_review_impact"].copy()
    labels = [s.split("_", 1)[1] for s in d_df["delay_bucket"]]
    fig, ax1 = plt.subplots(figsize=(9.5, 4.8), dpi=300)
    x = np.arange(len(d_df))
    colors = ["#10b981", "#34d399", "#fbbf24", "#f97316", "#dc2626"]
    bars = ax1.bar(x, d_df["bad_review_rate_pct"], width=0.52, color=colors, alpha=0.9, label="1-2星差评率 (%)")
    ax1.set_xticks(x)
    ax1.set_xticklabels(labels, fontsize=9.2)
    ax1.set_ylabel("1-2星差评率 (%)", fontsize=10.5, color="#b91c1c")
    ax1.set_ylim(0, d_df["bad_review_rate_pct"].max() * 1.2)
    ax1.grid(axis="y", linestyle="--", alpha=0.35)

    for bar in bars:
        h = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, h + 1.2, f"{h:.1f}%", ha="center", va="bottom", fontsize=9, fontweight="bold")

    ax2 = ax1.twinx()
    ax2.plot(x, d_df["avg_review_score"], color="#1e3a8a", marker="o", linewidth=2.2, markersize=6, label="平均评价得分 (1-5分)")
    ax2.set_ylabel("平均评价星级（分）", fontsize=10.5, color="#1e3a8a")
    ax2.set_ylim(1.0, 5.0)

    plt.title("物流履约时效对客户差评率（1-2星）与满意度的非线性冲击", fontsize=12, fontweight="bold", pad=12)
    l1, lb1 = ax1.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax1.legend(l1 + l2, lb1 + lb2, loc="center left", frameon=True, fontsize=9)
    fig.tight_layout()
    fig.savefig(CHART_DIR / "04_delivery_delay_bad_review_impact.png")
    plt.close(fig)


def main():
    configure_chinese_font()
    conn = build_sqlite_db()
    sql_res = run_named_sql_queries(conn)

    rfm_full, seg_summary = run_rfm_segmentation(sql_res["rfm_base"])
    logit_stats = run_logistics_logit_regression(conn)
    plot_charts(sql_res, seg_summary)

    total_users = len(rfm_full)
    repeat_users = int((rfm_full["frequency"] >= 2).sum())
    repeat_rate = repeat_users / total_users
    single_rate_pct = round((1 - repeat_rate) * 100.0, 2)

    all_cat = sql_res["category_pareto"]
    top80_cnt = int((all_cat["cum_gmv_share_pct"] <= 80.0).sum() + 1)

    ab_plan = design_ab_test(baseline_rate=round(repeat_rate, 4), target_abs_lift=0.015)

    summary = {
        "total_delivered_orders": int(rfm_full["frequency"].sum()),
        "total_unique_buyers": int(total_users),
        "total_delivered_gmv_brl": round(float(rfm_full["monetary"].sum()), 2),
        "overall_aov_brl": round(float(rfm_full["monetary"].sum() / rfm_full["frequency"].sum()), 2),
        "repeat_buyers_cnt": repeat_users,
        "repeat_rate_pct": round(repeat_rate * 100.0, 2),
        "single_purchase_user_pct": single_rate_pct,
        "total_categories": int(len(all_cat)),
        "top80_gmv_category_cnt": top80_cnt,
        "top80_category_share_pct": round(top80_cnt * 100.0 / len(all_cat), 1),
        "top5_categories": all_cat.head(5)[["category_en", "category_gmv", "gmv_share_pct"]].to_dict(orient="records"),
        "rfm_segments": seg_summary.to_dict(orient="records"),
        "delivery_buckets": sql_res["delivery_review_impact"].to_dict(orient="records"),
        "logit_regression": logit_stats,
        "ab_test_design": ab_plan,
    }
    (OUT_DIR / "metrics_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print("[DONE] Full analysis completed. Summary written to outputs/metrics_summary.json")
    conn.close()


if __name__ == "__main__":
    main()
