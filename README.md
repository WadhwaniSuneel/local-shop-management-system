# Local Shop Management System with Machine Learning

## Project Overview

The **Local Shop Management System** is a Python-based application for managing common shop operations and exploring how Machine Learning can support daily product-demand forecasting and inventory planning.

The project uses **synthetic data** representing one year of shop activity, from January 1, 2025 to December 31, 2025. The data is intended for educational and demonstration purposes; it is not real shop transaction data.

The Streamlit application provides shop-management pages and an ML demand-prediction page. The trained model uses historical inventory and sales-demand patterns to estimate product demand.

## Project Features

### Shop Management
- Dashboard with an overview of shop activity.
- View and add products.
- Record and review sales.
- View inventory information.
- Manage supplier information.
- Track shop expenses.

### Machine Learning
- Explore and validate the shop datasets.
- Engineer historical demand features.
- Train and compare regression models.
- Predict demand for products using historical inventory records.
- Display the raw model prediction, rounded predicted demand, and a 7-day average baseline.

> **Note:** The current ML model was trained using the 2025 synthetic dataset. Its predictions are experimental estimates, not validated real-world forecasts. Newly added products are not automatically learned by the existing model; the model must be retrained with suitable historical data before it can make learned predictions for them.

## Dataset Description

The project contains five synthetic CSV datasets in the `data/` folder.

| Dataset | Description | Records |
|---|---|---:|
| `products.csv` | Product details, prices, opening stock, and reorder levels | 50 |
| `sales.csv` | Sales transaction line items | 10,000 |
| `inventory_daily.csv` | Daily stock movement and units sold for each product | 18,250 |
| `suppliers.csv` | Supplier information | 8 |
| `expenses.csv` | Shop expense records | 429 |

The data covers **January 1, 2025 – December 31, 2025**. All records are synthetic.

## Data Exploration and Validation

Exploratory Data Analysis (EDA) includes:
- Monthly revenue and gross-profit analysis.
- Top-selling products by quantity.
- Payment-method distribution.
- Dataset structure and statistical summaries.
- Missing-value and duplicate checks.

Validation checks include:
- Sales calculation consistency.
- Inventory stock calculations and stock continuity.
- Negative closing stock.
- Invalid product IDs.
- Consistency between sales and daily inventory demand.
- Expense amount validation.

The completed validation checks reported zero errors for the tested consistency rules.

## Machine Learning: Daily Demand Prediction

The target variable is `units_sold`, representing daily demand for an individual product.

### Feature Engineering

The model uses these features:

- `product_id`
- `day_of_week`
- `month`
- `day`
- `lag_1`
- `lag_7`
- `rolling_7_mean`
- `product_avg_demand`

Historical demand features are used to represent recent and longer-term product sales patterns. A chronological train-test split is used so that later observations are evaluated after earlier observations.

### Models Evaluated

The project compares regression models including:
- Random Forest Regressor.
- Improved Random Forest Regressor.
- Decision Tree Regressor.
- Gradient Boosting Regressor.
- Extra Trees Regressor.
- HistGradientBoosting Regressor.

Baseline methods are also used for comparison.

### Latest Model Comparison

The latest saved model is **Improved Gradient Boosting**. Its test results and the baseline comparison are:

| Method | MAE | RMSE |
|---|---:|---:|
| Improved Gradient Boosting | 1.1007 | **1.6125** |
| Product Average Baseline | 1.2461 | 1.6555 |
| Zero Demand Baseline | **0.9258** | 1.9199 |

The selected Gradient Boosting model has the lowest RMSE of these three methods and improves RMSE by approximately 2.6% compared with the Product Average Baseline. The Zero Demand Baseline has a lower MAE, so Gradient Boosting does **not** win on every metric.

The saved model's reported R² score is approximately **0.0808**. This is a low score, which indicates that the model explains only a small portion of the variation in daily demand. Predictions should therefore be treated as estimates and interpreted with care.

### Saved Model

The trained model is saved as:

`best_demand_model.pkl`

The model bundle contains the trained estimator, product ID encoder, required feature names, model name, and evaluation metrics. The Streamlit application loads this file to make predictions.

## Project Structure

```text
local-shop-management-system/
│
├── data/
│   ├── products.csv
│   ├── sales.csv
│   ├── inventory_daily.csv
│   ├── suppliers.csv
│   └── expenses.csv
│
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   └── 02_machine_learning.ipynb
│
├── app.py
├── best_demand_model.pkl
├── requirements.txt
├── README.md
└── .gitignore
```

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- Joblib
- Streamlit
- Jupyter Notebook
- Git and GitHub

## Installation and Local Setup

### 1. Clone the repository

```bash
git clone https://github.com/WadhwaniSuneel/local-shop-management-system.git
```

### 2. Open the project folder

```bash
cd local-shop-management-system
```

### 3. Create a virtual environment

```bash
python -m venv venv
```

### 4. Activate the virtual environment

On Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

On Windows Command Prompt:

```bat
venv\Scripts\activate
```

### 5. Install dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Streamlit application

From the project root folder:

```bash
streamlit run app.py
```

Streamlit will display a local URL in the terminal. Open that URL in your browser.

## Deploy on Streamlit Community Cloud

1. Push the project to a GitHub repository.
2. Sign in to [Streamlit Community Cloud](https://share.streamlit.io/).
3. Select **Create app** and connect the GitHub repository.
4. Choose the `main` branch.
5. Set the main file path to `app.py`.
6. Deploy the application.

Make sure the repository contains `app.py`, `requirements.txt`, the required files in `data/`, and `best_demand_model.pkl`. The application needs these files to run.

## Current Project Status

- [x] Synthetic dataset creation.
- [x] Data loading and exploration.
- [x] Exploratory Data Analysis.
- [x] Data validation.
- [x] Machine Learning feature engineering.
- [x] Chronological train-test split.
- [x] Baseline and regression model comparison.
- [x] Best model selection and saving.
- [x] Streamlit shop-management application.
- [x] ML prediction page integration.
- [x] Manual prediction tested with multiple products.
- [ ] Final deployment verification.

## Limitations and Future Improvements

- The datasets are synthetic and cover only one year.
- The current model has a low R² score and limited predictive strength.
- The model is trained on 2025 data; current real-world forecasts require updated historical data and retraining.
- New products require suitable training data and model retraining before the model can make learned predictions for them.
- Future work could add more realistic sales history, improve demand features, compare additional forecasting approaches, and refine inventory-reorder recommendations.

## Author

**Suneel Kumar**

GitHub: [WadhwaniSuneel](https://github.com/WadhwaniSuneel)

## Disclaimer

This project is developed for educational purposes. The datasets are synthetic, and the Machine Learning predictions are experimental estimates, not validated real-world demand forecasts.
