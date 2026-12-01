# Local Shop Management + ML Dataset

IMPORTANT: All records are synthetic sample data, not real shop transactions.
Currency is Pakistani Rupees (PKR). Sales contains exactly 10,000 line-item records
from 2025-01-01 through 2025-12-31.

## Files
- products.csv: 50 products, categories, costs, selling prices, opening stock and supplier links.
- sales.csv: 10,000 sales line items, quantities, discounts, revenue, cost and gross profit.
- inventory_daily.csv: daily per-product opening stock, units sold, restocks and closing stock.
- suppliers.csv: 8 fictional supplier records.
- expenses.csv: synthetic electricity estimates, weekly transport and monthly rent.

## ML starting point
Aggregate sales by date and product_id for demand forecasting. Create lag and rolling-average
features, plus weekday/month features. Use a chronological train/test split. Predict quantity
as the target and compare a simple baseline with RandomForestRegressor.

## Limitations
This dataset is generated for learning and software development. It does not represent measured
local demand, real supplier contacts, or verified retail prices. Validate decisions with real
shop data before relying on predictions.
