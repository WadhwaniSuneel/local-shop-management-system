
# Local Shop Management System with Machine Learning

## Project Overview

The Local Shop Management System is a data-driven project designed to manage shop operations and explore how Machine Learning can help predict daily product demand.

The project uses a synthetic dataset representing one year of local shop operations (January 1, 2025 – December 31, 2025).

The main Machine Learning objective is to predict the daily demand of individual products to support better inventory planning and stock management.

## Project Objectives

- Manage product and sales-related data.
- Analyze daily sales and inventory records.
- Perform Exploratory Data Analysis (EDA).
- Validate dataset consistency and accuracy.
- Predict daily product demand using Machine Learning.
- Compare different regression models.
- Identify the best-performing model for demand prediction.

## Dataset Description

The project uses five synthetic CSV datasets.

| Dataset | Description |
|---|---|
| products.csv | Product information |
| sales.csv | Sales transaction records |
| inventory_daily.csv | Daily inventory and product demand |
| suppliers.csv | Supplier information |
| expenses.csv | Shop expenses |

### Dataset Statistics

| Dataset | Records |
|---|---:|
| Products | 50 |
| Sales | 10,000 |
| Daily Inventory | 18,250 |
| Suppliers | 8 |
| Expenses | 429 |

**Note:** The datasets are synthetic and created for educational and project development purposes. They do not contain actual shop transaction records.

## Exploratory Data Analysis (EDA)

Exploratory Data Analysis was performed to understand the shop's sales, revenue, profit, and payment patterns.

The analysis included:

- Monthly revenue analysis.
- Monthly gross profit analysis.
- Top-selling products by quantity.
- Payment method distribution.
- Dataset structure and statistical summaries.
- Missing value and duplicate checks.

## Data Validation

Data validation was performed to ensure the consistency and reliability of the datasets.

Validation checks included:

- Missing values and duplicate records.
- Sales calculation consistency.
- Inventory stock calculations.
- Negative closing stock.
- Invalid product IDs.
- Daily inventory continuity.
- Sales and inventory demand consistency.
- Expense amount validation.

All the performed validation checks passed with zero reported errors.

## Machine Learning: Daily Demand Prediction

The Machine Learning component predicts daily demand (`units_sold`) for individual products.

### Feature Engineering

The following features were created:

- `product_id`
- `day_of_week`
- `month`
- `day`
- `lag_1`
- `lag_7`
- `rolling_7_mean`
- `product_avg_demand`

Historical demand features were used to capture previous sales patterns.

A chronological train-test split was used to preserve the time order of the data and avoid using future observations to predict the past.

### Models Evaluated

The following regression models were trained and evaluated:

1. Random Forest Regressor
2. Improved Random Forest Regressor
3. Decision Tree Regressor
4. Gradient Boosting Regressor
5. Extra Trees Regressor
6. HistGradientBoosting Regressor

Baseline approaches were also evaluated for comparison.

### Model Evaluation Results

The models were evaluated using:

- Mean Absolute Error (MAE)
- Root Mean Squared Error (RMSE)
- R² Score

| Model | MAE | RMSE | R² Score |
|---|---:|---:|---:|
| Gradient Boosting | 1.167 | 1.621 | 0.071 |
| HistGradientBoosting | 1.172 | 1.645 | 0.043 |
| Extra Trees | 1.196 | 1.660 | 0.026 |
| Product Average Baseline | 1.246 | 1.656 | 0.031 |
| Improved Random Forest | 1.232 | 1.685 | -0.004 |
| Original Random Forest | 1.315 | 1.754 | -0.087 |
| Decision Tree | 1.248 | 1.792 | -0.136 |
| Zero Demand Baseline | 0.926 | 1.920 | -0.303 |

### Best Performing Model

**Gradient Boosting Regressor** achieved the best overall performance among the evaluated models.

- MAE: 1.167
- RMSE: 1.621
- R² Score: 0.071

The model performed better than the product-average baseline across all three evaluation metrics.

However, the R² score is relatively low, indicating that the model explains only a small portion of demand variation. Its results should therefore be treated as an experimental prediction rather than a highly accurate real-world forecast.

## Model Saving

The best-performing Gradient Boosting model was saved using Joblib.

The saved model package contains:

- Trained Gradient Boosting model.
- Product ID encoder.
- Required feature names.
- Model name.
- Evaluation metrics.

Saved model file:

`best_demand_model.pkl`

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
│   └── 01_data_exploration.ipynb
│
├── 02_machine_learning.ipynb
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
- Jupyter Notebook
- Git and GitHub

## Installation and Setup

### 1. Clone the Repository

```bash
git clone https://github.com/WadhwaniSuneel/local-shop-management-system.git
```

### 2. Open the Project Folder

```bash
cd local-shop-management-system
```

### 3. Create a Virtual Environment

```bash
python -m venv venv
```

### 4. Activate the Environment

Windows:

```bash
venv\Scripts\activate
```

### 5. Install Dependencies

```bash
pip install -r requirements.txt
```

### 6. Run the Notebooks

Open the project in VS Code or Jupyter Notebook.

Run:

- `notebooks/01_data_exploration.ipynb`
- `02_machine_learning.ipynb`

## Current Project Progress

- [x] Synthetic dataset creation.
- [x] Data loading and exploration.
- [x] Exploratory Data Analysis.
- [x] Data validation.
- [x] Machine Learning feature engineering.
- [x] Train-test splitting.
- [x] Baseline model evaluation.
- [x] Regression model training and comparison.
- [x] Best model selection.
- [x] Model saving using Joblib.
- [ ] Reusable demand prediction function.
- [ ] Streamlit application integration.
- [ ] Final testing and documentation.

## Future Improvements

- Develop a reusable product demand prediction function.
- Integrate Machine Learning predictions into a Streamlit application.
- Build an interactive inventory management dashboard.
- Provide demand-based stock recommendations.
- Improve model performance using more realistic and diverse data.

## Author

**Suneel Kumar**

GitHub: [WadhwaniSuneel](https://github.com/WadhwaniSuneel)

## Disclaimer

This project is developed for educational purposes. The datasets are synthetic, and the Machine Learning results should not be interpreted as validated real-world shop demand forecasts.
