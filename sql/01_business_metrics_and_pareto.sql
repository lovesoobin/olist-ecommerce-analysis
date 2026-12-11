-- ============================================================================
-- Olist 巴西电商全链路商业诊断核心 SQL 脚本 (SQLite 语法兼容)
-- 涵盖技能点：多表关联防膨胀 (1:N Pre-Aggregation)、CTE、窗口函数 (LAG / SUM OVER / ROW_NUMBER / NTILE)
-- ============================================================================

-- ----------------------------------------------------------------------------
-- [Query 1] 月度大盘核心指标监控：GMV、已履约订单数、活跃买家数、客单价 (AOV) 与环比增速 (MoM)
-- 技术细节：先将 order_items 按 order_id 预聚合，再关联 orders 与 customers，避免一对多 JOIN 导致订单数翻倍
-- ----------------------------------------------------------------------------
-- @name: monthly_kpis
WITH order_level_gmv AS (
    SELECT
        order_id,
        COUNT(order_item_id) AS item_cnt,
        SUM(price) AS item_amount,
        SUM(freight_value) AS freight_amount,
        SUM(price + freight_value) AS order_gmv
    FROM order_items
    GROUP BY order_id
),
monthly_agg AS (
    SELECT
        strftime('%Y-%m', o.order_purchase_timestamp) AS order_month,
        COUNT(DISTINCT o.order_id) AS total_orders,
        COUNT(DISTINCT c.customer_unique_id) AS active_buyers,
        ROUND(SUM(g.order_gmv), 2) AS gmv,
        ROUND(AVG(g.order_gmv), 2) AS aov
    FROM orders o
    INNER JOIN order_level_gmv g ON o.order_id = g.order_id
    INNER JOIN customers c ON o.customer_id = c.customer_id
    WHERE o.order_status = 'delivered'
      AND o.order_purchase_timestamp >= '2017-01-01'
      AND o.order_purchase_timestamp < '2018-09-01'
    GROUP BY strftime('%Y-%m', o.order_purchase_timestamp)
)
SELECT
    order_month,
    total_orders,
    active_buyers,
    gmv,
    aov,
    ROUND(
        (gmv - LAG(gmv) OVER (ORDER BY order_month)) * 100.0
        / NULLIF(LAG(gmv) OVER (ORDER BY order_month), 0),
        2
    ) AS gmv_mom_pct
FROM monthly_agg
ORDER BY order_month;


-- ----------------------------------------------------------------------------
-- [Query 2] 商品品类帕累托（二八效应）分析
-- 技术细节：4 表关联 + 开窗累计占比 SUM() OVER (ORDER BY ...)，锁定贡献 80% GMV 的核心品类
-- ----------------------------------------------------------------------------
-- @name: category_pareto
WITH cat_sales AS (
    SELECT
        COALESCE(t.product_category_name_english, p.product_category_name, 'unknown') AS category_en,
        COUNT(DISTINCT oi.order_id) AS order_cnt,
        COUNT(oi.order_item_id) AS item_sold_cnt,
        ROUND(SUM(oi.price + oi.freight_value), 2) AS category_gmv,
        ROUND(AVG(oi.price), 2) AS avg_item_price
    FROM orders o
    INNER JOIN order_items oi ON o.order_id = oi.order_id
    LEFT JOIN products p ON oi.product_id = p.product_id
    LEFT JOIN category_translation t ON p.product_category_name = t.product_category_name
    WHERE o.order_status = 'delivered'
    GROUP BY COALESCE(t.product_category_name_english, p.product_category_name, 'unknown')
),
ranked AS (
    SELECT
        ROW_NUMBER() OVER (ORDER BY category_gmv DESC) AS rk,
        category_en,
        order_cnt,
        item_sold_cnt,
        category_gmv,
        avg_item_price,
        SUM(category_gmv) OVER (ORDER BY category_gmv DESC ROWS BETWEEN UNBOUNDED PRECEDING AND CURRENT ROW) AS cum_gmv,
        SUM(category_gmv) OVER () AS total_gmv
    FROM cat_sales
)
SELECT
    rk,
    category_en,
    order_cnt,
    item_sold_cnt,
    category_gmv,
    avg_item_price,
    ROUND(category_gmv * 100.0 / total_gmv, 2) AS gmv_share_pct,
    ROUND(cum_gmv * 100.0 / total_gmv, 2) AS cum_gmv_share_pct
FROM ranked
ORDER BY rk;


-- ----------------------------------------------------------------------------
-- [Query 3] 基于真实用户唯一标识 (customer_unique_id) 的 RFM 底层特征提取与复购统计
-- 技术细节：Olist 中 customer_id 为单次订单级键，必须归并至 customer_unique_id 才能准确计算复购率
-- ----------------------------------------------------------------------------
-- @name: rfm_base
WITH order_gmv AS (
    SELECT
        order_id,
        SUM(price + freight_value) AS order_gmv
    FROM order_items
    GROUP BY order_id
),
snapshot AS (
    SELECT MAX(date(order_purchase_timestamp)) AS max_dt
    FROM orders
    WHERE order_status = 'delivered'
),
user_rfm AS (
    SELECT
        c.customer_unique_id,
        CAST(julianday((SELECT max_dt FROM snapshot)) - julianday(MAX(date(o.order_purchase_timestamp))) AS INTEGER) AS recency_days,
        COUNT(DISTINCT o.order_id) AS frequency,
        ROUND(SUM(g.order_gmv), 2) AS monetary
    FROM orders o
    INNER JOIN customers c ON o.customer_id = c.customer_id
    INNER JOIN order_gmv g ON o.order_id = g.order_id
    WHERE o.order_status = 'delivered'
    GROUP BY c.customer_unique_id
)
SELECT
    customer_unique_id,
    recency_days,
    frequency,
    monetary,
    NTILE(5) OVER (ORDER BY recency_days DESC) AS r_score,
    CASE WHEN frequency >= 3 THEN 5 WHEN frequency = 2 THEN 4 ELSE 1 END AS f_score,
    NTILE(5) OVER (ORDER BY monetary ASC) AS m_score
FROM user_rfm;


-- ----------------------------------------------------------------------------
-- [Query 4] 物流履约时效（延误天数分桶）对用户差评率 (1-2星) 与评分的交叉分析
-- 技术细节：利用 ROW_NUMBER() 对同一订单多条评价记录去重，取最新一条有效评价
-- ----------------------------------------------------------------------------
-- @name: delivery_review_impact
WITH dedup_reviews AS (
    SELECT
        order_id,
        CAST(review_score AS INTEGER) AS review_score,
        ROW_NUMBER() OVER (PARTITION BY order_id ORDER BY review_answer_timestamp DESC) AS rn
    FROM order_reviews
    WHERE review_score IS NOT NULL
),
delivery_calc AS (
    SELECT
        o.order_id,
        r.review_score,
        CASE WHEN r.review_score <= 2 THEN 1 ELSE 0 END AS is_bad_review,
        ROUND(julianday(o.order_delivered_customer_date) - julianday(o.order_estimated_delivery_date), 2) AS delay_days,
        ROUND(julianday(o.order_delivered_customer_date) - julianday(o.order_purchase_timestamp), 2) AS actual_lead_days
    FROM orders o
    INNER JOIN dedup_reviews r ON o.order_id = r.order_id AND r.rn = 1
    WHERE o.order_status = 'delivered'
      AND o.order_delivered_customer_date IS NOT NULL
      AND o.order_estimated_delivery_date IS NOT NULL
)
SELECT
    CASE
        WHEN delay_days <= -7 THEN '1_提前7天以上送达'
        WHEN delay_days <= 0 THEN '2_按时或提前0-7天送达'
        WHEN delay_days <= 3 THEN '3_轻微延误(1-3天)'
        WHEN delay_days <= 7 THEN '4_中度延误(4-7天)'
        ELSE '5_严重延误(>7天)'
    END AS delay_bucket,
    COUNT(*) AS order_cnt,
    ROUND(AVG(actual_lead_days), 1) AS avg_lead_days,
    ROUND(AVG(review_score), 2) AS avg_review_score,
    ROUND(AVG(is_bad_review) * 100.0, 2) AS bad_review_rate_pct
FROM delivery_calc
GROUP BY delay_bucket
ORDER BY delay_bucket;
