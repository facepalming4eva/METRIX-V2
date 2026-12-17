from __future__ import annotations

import sqlite3
from typing import Any

import pandas as pd


def _quote_identifier(value: str) -> str:
    """Safely quote a SQLite identifier originating from a workbook header."""
    return '"' + str(value).replace('"', '""') + '"'


def sqlite_snapshot_bytes(tables: dict[str, pd.DataFrame]) -> bytes:
    """Create an in-memory SQLite database from named dataframes and return .db bytes."""
    connection = sqlite3.connect(":memory:")
    try:
        for name, frame in tables.items():
            safe_name = "".join(ch if ch.isalnum() or ch == "_" else "_" for ch in name)[:60]
            if not safe_name:
                continue
            frame.to_sql(safe_name, connection, if_exists="replace", index=False)
        return connection.serialize()
    finally:
        connection.close()


def sql_analytics_tables(
    sales: pd.DataFrame,
    customer_col: str = "Customer",
    product_col: str = "Product",
    date_col: str = "Date",
    quantity_col: str = "Quantity",
    revenue_col: str = "Revenue",
) -> dict[str, pd.DataFrame]:
    """Run transparent SQLite GROUP BY queries for monthly, customer and product summaries."""
    required = {date_col, quantity_col, revenue_col}
    missing = required - set(sales.columns)
    if missing:
        raise ValueError(f"Sales data is missing SQL summary columns: {', '.join(sorted(missing))}")

    connection = sqlite3.connect(":memory:")
    try:
        work = sales.copy()
        work[date_col] = pd.to_datetime(work[date_col], errors="coerce")
        work[quantity_col] = pd.to_numeric(work[quantity_col], errors="coerce")
        work[revenue_col] = pd.to_numeric(work[revenue_col], errors="coerce")
        work.to_sql("sales", connection, if_exists="replace", index=False)

        q_date, q_revenue, q_quantity = map(_quote_identifier, (date_col, revenue_col, quantity_col))
        monthly_sql = f"""
            SELECT strftime('%Y-%m-01', {q_date}) AS Month,
                   SUM({q_revenue}) AS Revenue,
                   SUM({q_quantity}) AS Quantity,
                   COUNT(*) AS Transactions
            FROM sales
            WHERE {q_date} IS NOT NULL
            GROUP BY strftime('%Y-%m-01', {q_date})
            ORDER BY Month
        """
        monthly = pd.read_sql_query(monthly_sql, connection, parse_dates=["Month"])

        customer = pd.DataFrame()
        if customer_col in work.columns:
            q_customer = _quote_identifier(customer_col)
            customer_sql = f"""
                SELECT CAST({q_customer} AS TEXT) AS Customer,
                       SUM({q_revenue}) AS Revenue,
                       SUM({q_quantity}) AS Quantity,
                       COUNT(*) AS Transactions
                FROM sales
                WHERE {q_customer} IS NOT NULL
                  AND TRIM(CAST({q_customer} AS TEXT)) <> ''
                  AND LOWER(TRIM(CAST({q_customer} AS TEXT))) <> 'unspecified'
                GROUP BY CAST({q_customer} AS TEXT)
                ORDER BY Revenue DESC
            """
            customer = pd.read_sql_query(customer_sql, connection)

        product = pd.DataFrame()
        if product_col in work.columns:
            q_product = _quote_identifier(product_col)
            product_sql = f"""
                SELECT CAST({q_product} AS TEXT) AS Product,
                       SUM({q_revenue}) AS Revenue,
                       SUM({q_quantity}) AS Quantity,
                       COUNT(*) AS Transactions
                FROM sales
                WHERE {q_product} IS NOT NULL
                  AND TRIM(CAST({q_product} AS TEXT)) <> ''
                  AND LOWER(TRIM(CAST({q_product} AS TEXT))) <> 'unspecified'
                GROUP BY CAST({q_product} AS TEXT)
                ORDER BY Revenue DESC
            """
            product = pd.read_sql_query(product_sql, connection)

        return {"monthly": monthly, "customers": customer, "products": product}
    finally:
        connection.close()
