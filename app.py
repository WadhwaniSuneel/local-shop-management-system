
import streamlit as st
import pandas as pd
import numpy as np
import joblib
from pathlib import Path


# ============================================================
# 1. PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Local Shop Management System",
    page_icon="🏪",
    layout="wide"
)


# ============================================================
# 2. FILE PATHS
# ============================================================

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"

PRODUCTS_FILE = DATA_DIR / "products.csv"
SALES_FILE = DATA_DIR / "sales.csv"
INVENTORY_FILE = DATA_DIR / "inventory_daily.csv"
SUPPLIERS_FILE = DATA_DIR / "suppliers.csv"
EXPENSES_FILE = DATA_DIR / "expenses.csv"

MODEL_FILE = BASE_DIR / "best_demand_model.pkl"


# ============================================================
# 3. LOAD MACHINE LEARNING MODEL
# ============================================================

@st.cache_resource
def load_ml_model():

    if not MODEL_FILE.exists():
        raise FileNotFoundError(
            f"Model file not found: {MODEL_FILE}"
        )

    bundle = joblib.load(MODEL_FILE)

    required_keys = ["model", "encoder", "features"]

    for key in required_keys:
        if key not in bundle:
            raise ValueError(
                f"Model file is missing required key: {key}"
            )

    model = bundle["model"]
    encoder = bundle["encoder"]
    features = bundle["features"]

    model_name = bundle.get(
        "model_name",
        "Trained ML Model"
    )

    # Support both the old and new model bundle formats
    metrics = bundle.get("metrics", {})

    if not metrics:
        metrics = {
            "mae": bundle.get("mae"),
            "rmse": bundle.get("rmse"),
            "r2_score": bundle.get("r2_score")
        }

    return model, encoder, features, model_name, metrics


try:

    model, encoder, features, model_name, metrics = load_ml_model()

except Exception as e:

    st.error(f"Machine learning model loading failed: {e}")
    st.stop()


# ============================================================
# 4. LOAD DATASETS
# ============================================================

@st.cache_data
def load_data():

    required_files = [
        PRODUCTS_FILE,
        SALES_FILE,
        INVENTORY_FILE,
        SUPPLIERS_FILE,
        EXPENSES_FILE
    ]

    for file in required_files:

        if not file.exists():
            raise FileNotFoundError(
                f"Dataset file not found: {file}"
            )

    products = pd.read_csv(PRODUCTS_FILE)
    sales = pd.read_csv(SALES_FILE)
    inventory = pd.read_csv(INVENTORY_FILE)
    suppliers = pd.read_csv(SUPPLIERS_FILE)
    expenses = pd.read_csv(EXPENSES_FILE)

    # Convert date columns
    sales["date"] = pd.to_datetime(
        sales["date"],
        errors="coerce"
    )

    inventory["date"] = pd.to_datetime(
        inventory["date"],
        errors="coerce"
    )

    expenses["date"] = pd.to_datetime(
        expenses["date"],
        errors="coerce"
    )

    # Validate required columns
    required_columns = {
        "products": ["product_id", "product_name"],
        "sales": ["date", "product_id", "quantity", "total_revenue_pkr",
                  "gross_profit_pkr"],
        "inventory": ["date", "product_id", "units_sold"],
        "suppliers": ["supplier_id", "supplier_name"],
        "expenses": ["date", "amount_pkr"]
    }

    datasets = {
        "products": products,
        "sales": sales,
        "inventory": inventory,
        "suppliers": suppliers,
        "expenses": expenses
    }

    for dataset_name, columns in required_columns.items():

        missing = [
            column
            for column in columns
            if column not in datasets[dataset_name].columns
        ]

        if missing:
            raise ValueError(
                f"{dataset_name}.csv is missing columns: {missing}"
            )

    return products, sales, inventory, suppliers, expenses


try:

    products, sales, inventory, suppliers, expenses = load_data()

except Exception as e:

    st.error(f"Dataset loading failed: {e}")
    st.stop()


# ============================================================
# 5. MACHINE LEARNING PREDICTION FUNCTIONS
# ============================================================

def prepare_prediction_input(
    product_id,
    prediction_date,
    inventory_data
):

    # Check model support
    if product_id not in encoder.classes_:

        raise ValueError(
            f"{product_id} is not supported by the trained model. "
            "Retrain the model after collecting historical data "
            "for this product."
        )

    prediction_date = pd.Timestamp(prediction_date).normalize()

    # Get historical records strictly before prediction date
    history = inventory_data[
        (inventory_data["product_id"] == product_id) &
        (inventory_data["date"] < prediction_date)
    ].copy()

    history = history.sort_values("date")

    if history.empty:

        raise ValueError(
            "No historical inventory records exist before this date."
        )

    # Require seven previous records
    if len(history) < 7:

        raise ValueError(
            "At least seven historical days are required."
        )

    # Get the seven most recent records
    last_7_records = history.tail(7)

    last_7_days = (
        last_7_records["units_sold"]
        .astype(float)
        .tolist()
    )

    # Calculate historical average using all previous records
    average_demand = float(
        history["units_sold"].mean()
    )

    # Encode product ID using the saved encoder
    encoded_product_id = encoder.transform(
        [product_id]
    )[0]

    # Create features exactly as in model training
    input_row = {

        "product_id": encoded_product_id,

        "day_of_week": prediction_date.dayofweek,

        "month": prediction_date.month,

        "day": prediction_date.day,

        "lag_1": last_7_days[-1],

        "lag_7": last_7_days[0],

        "rolling_7_mean": np.mean(last_7_days),

        "product_avg_demand": average_demand
    }

    input_data = pd.DataFrame([input_row])

    # Maintain the exact feature order saved in the model
    input_data = input_data[features]

    return input_data, last_7_records, average_demand


def predict_demand(input_data):

    raw_prediction = float(
        model.predict(input_data)[0]
    )

    # Demand cannot be negative
    nonnegative_prediction = max(
        0.0,
        raw_prediction
    )

    # Round to nearest whole unit
    rounded_prediction = int(
        np.floor(nonnegative_prediction + 0.5)
    )

    return (
        raw_prediction,
        nonnegative_prediction,
        rounded_prediction
    )


# ============================================================
# 6. SIDEBAR NAVIGATION
# ============================================================

st.sidebar.title("🏪 Local Shop")
st.sidebar.write("Management System")

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Products",
        "Add Product",
        "Sales",
        "Inventory",
        "Suppliers",
        "Expenses",
        "ML Predictions"
    ]
)

st.sidebar.divider()

st.sidebar.caption(
    "Local Shop Management System | Machine Learning Project"
)


# ============================================================
# 7. DASHBOARD
# ============================================================

if page == "Dashboard":

    st.title("🏪 Local Shop Management System")

    st.subheader("Business Overview")

    col1, col2, col3, col4 = st.columns(4)

    total_revenue = sales["total_revenue_pkr"].sum()
    total_profit = sales["gross_profit_pkr"].sum()
    total_expenses = expenses["amount_pkr"].sum()
    total_products = len(products)

    col1.metric(
        "Total Revenue",
        f"PKR {total_revenue:,.0f}"
    )

    col2.metric(
        "Gross Profit",
        f"PKR {total_profit:,.0f}"
    )

    col3.metric(
        "Total Expenses",
        f"PKR {total_expenses:,.0f}"
    )

    col4.metric(
        "Total Products",
        total_products
    )

    st.divider()

    # Monthly revenue
    st.subheader("📈 Monthly Sales Revenue")

    monthly_sales = (
        sales.groupby(
            sales["date"].dt.to_period("M")
        )["total_revenue_pkr"].sum()
    )

    monthly_sales.index = monthly_sales.index.astype(str)

    st.bar_chart(monthly_sales)

    # Top selling products
    st.subheader("🏆 Top 10 Selling Products")

    top_products = (
        sales.groupby("product_id")["quantity"]
        .sum()
        .sort_values(ascending=False)
        .head(10)
        .reset_index()
    )

    top_products = top_products.merge(
        products[["product_id", "product_name"]],
        on="product_id",
        how="left"
    )

    st.bar_chart(
        top_products.set_index("product_name")["quantity"]
    )

    # Recent sales
    st.subheader("🛒 Recent Sales")

    st.dataframe(
        sales.sort_values(
            "date",
            ascending=False
        ).head(10),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 8. PRODUCTS
# ============================================================

elif page == "Products":

    st.title("📦 Products Management")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Products",
        len(products)
    )

    col2.metric(
        "Product Categories",
        products["category"].nunique()
        if "category" in products.columns else 0
    )

    st.dataframe(
        products,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 9. ADD PRODUCT
# ============================================================

elif page == "Add Product":

    st.title("➕ Add New Product")

    st.info(
        "New products are saved in products.csv. "
        "The current ML model supports only the products "
        "included in its training encoder."
    )

    with st.form("add_product_form"):

        product_name = st.text_input(
            "Product Name"
        )

        category = st.text_input(
            "Category"
        )

        cost_price = st.number_input(
            "Cost Price (PKR)",
            min_value=0.0,
            step=10.0
        )

        selling_price = st.number_input(
            "Selling Price (PKR)",
            min_value=0.0,
            step=10.0
        )

        opening_stock = st.number_input(
            "Opening Stock",
            min_value=0,
            step=1
        )

        reorder_level = st.number_input(
            "Reorder Level",
            min_value=0,
            step=1
        )

        if suppliers.empty:

            supplier_id = None

            st.warning(
                "Add a supplier before adding a product."
            )

        else:

            supplier_id = st.selectbox(
                "Supplier",
                suppliers["supplier_id"].tolist()
            )

        submitted = st.form_submit_button(
            "Save Product"
        )

        if submitted:

            if not product_name.strip():

                st.error("Enter a product name.")

            elif not category.strip():

                st.error("Enter a category.")

            elif selling_price < cost_price:

                st.error(
                    "Selling price cannot be lower than cost price."
                )

            elif supplier_id is None:

                st.error(
                    "A supplier is required."
                )

            elif products["product_name"].astype(str).str.lower().eq(
                product_name.strip().lower()
            ).any():

                st.error(
                    "This product already exists."
                )

            else:

                product_numbers = pd.to_numeric(
                    products["product_id"]
                    .astype(str)
                    .str.extract(r"(\d+)$")[0],
                    errors="coerce"
                )

                next_number = (
                    1
                    if product_numbers.dropna().empty
                    else int(product_numbers.max()) + 1
                )

                new_product_id = f"P{next_number:03d}"

                new_product = pd.DataFrame([{

                    "product_id": new_product_id,

                    "product_name": product_name.strip(),

                    "category": category.strip(),

                    "cost_price_pkr": cost_price,

                    "selling_price_pkr": selling_price,

                    "opening_stock": opening_stock,

                    "reorder_level": reorder_level,

                    "supplier_id": supplier_id,

                    "unit_margin_pkr": selling_price - cost_price

                }])

                updated_products = pd.concat(
                    [products, new_product],
                    ignore_index=True
                )

                try:

                    updated_products.to_csv(
                        PRODUCTS_FILE,
                        index=False
                    )

                    load_data.clear()

                    st.success(
                        f"Product {new_product_id} added successfully!"
                    )

                    st.info(
                        "The product is saved. It will not be available "
                        "for ML prediction until the model is retrained "
                        "with historical data for this product."
                    )

                    st.rerun()

                except Exception as e:

                    st.error(
                        f"Could not save product: {e}"
                    )


# ============================================================
# 10. SALES
# ============================================================

elif page == "Sales":

    st.title("🛒 Sales Management")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Sales Records",
        len(sales)
    )

    col2.metric(
        "Total Sales Revenue",
        f"PKR {sales['total_revenue_pkr'].sum():,.0f}"
    )

    st.dataframe(
        sales.sort_values(
            "date",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 11. INVENTORY
# ============================================================

elif page == "Inventory":

    st.title("📊 Inventory Management")

    latest_inventory = (
        inventory.sort_values("date")
        .groupby("product_id")
        .tail(1)
        .copy()
    )

    latest_inventory = latest_inventory.merge(
        products[["product_id", "product_name"]],
        on="product_id",
        how="left"
    )

    col1, col2 = st.columns(2)

    col1.metric(
        "Products in Inventory",
        latest_inventory["product_id"].nunique()
    )

    if "closing_stock" in latest_inventory.columns:

        low_stock = latest_inventory[
            latest_inventory["closing_stock"]
            <= latest_inventory["reorder_level"]
        ]

        col2.metric(
            "Products at or Below Reorder Level",
            len(low_stock)
        )

    st.subheader("Latest Inventory Records")

    st.dataframe(
        latest_inventory,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 12. SUPPLIERS
# ============================================================

elif page == "Suppliers":

    st.title("🚚 Suppliers Management")

    st.metric(
        "Total Suppliers",
        len(suppliers)
    )

    st.dataframe(
        suppliers,
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 13. EXPENSES
# ============================================================

elif page == "Expenses":

    st.title("💰 Expenses Management")

    col1, col2 = st.columns(2)

    col1.metric(
        "Total Expenses",
        f"PKR {expenses['amount_pkr'].sum():,.0f}"
    )

    col2.metric(
        "Expense Records",
        len(expenses)
    )

    st.subheader("Expenses by Category")

    if "expense_type" in expenses.columns:

        expense_summary = (
            expenses.groupby("expense_type")["amount_pkr"]
            .sum()
            .sort_values(ascending=False)
        )

        st.bar_chart(expense_summary)

    st.subheader("All Expenses")

    st.dataframe(
        expenses.sort_values(
            "date",
            ascending=False
        ),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# 14. ML PREDICTIONS
# ============================================================

elif page == "ML Predictions":

    st.title("🤖 Machine Learning Demand Prediction")

    st.write(
        "Predict product demand using historical inventory data "
        "and the trained machine learning model."
    )

    st.info(
        "Historical demand features are calculated automatically. "
        "You do not need to enter previous sales manually."
    )

    # Model information
    with st.expander("View Model Information"):

        st.write(
            f"**Selected Model:** {model_name}"
        )

        if metrics:

            col1, col2, col3 = st.columns(3)

            if metrics.get("mae") is not None:

                col1.metric(
                    "Test MAE",
                    f"{metrics['mae']:.4f}"
                )

            if metrics.get("rmse") is not None:

                col2.metric(
                    "Test RMSE",
                    f"{metrics['rmse']:.4f}"
                )

            if metrics.get("r2_score") is not None:

                col3.metric(
                    "Test R²",
                    f"{metrics['r2_score']:.4f}"
                )

        st.caption(
            "These are saved evaluation metrics from model training, "
            "not a guarantee of accuracy for every prediction."
        )

    # Supported products
    supported_products = [
        product_id
        for product_id in products["product_id"].tolist()
        if product_id in encoder.classes_
    ]

    if not supported_products:

        st.error(
            "No products supported by the trained model were found."
        )

    elif inventory.empty:

        st.error(
            "Inventory history is empty. Historical data is required."
        )

    else:

        product_id = st.selectbox(
            "Select Product",
            supported_products
        )

        # Default date: one day after latest inventory date
        latest_date = inventory["date"].max()

        default_prediction_date = (
            latest_date + pd.Timedelta(days=1)
        ).date()

        prediction_date = st.date_input(
            "Prediction Date",
            value=default_prediction_date,
            max_value=default_prediction_date
        )

        st.caption(
            f"Latest available inventory date: "
            f"{latest_date.strftime('%Y-%m-%d')}"
        )

        st.divider()

        if st.button(
            "🔮 Predict Demand",
            type="primary"
        ):

            try:

                # Prepare actual historical features
                (
                    input_data,
                    last_7_records,
                    average_demand
                ) = prepare_prediction_input(
                    product_id,
                    prediction_date,
                    inventory
                )

                # Generate prediction
                raw, nonnegative, rounded = predict_demand(
                    input_data
                )

                seven_day_average = float(
                    last_7_records["units_sold"].mean()
                )

                st.success(
                    "Demand prediction generated successfully!"
                )

                # ------------------------------------------------
                # PREDICTION RESULTS
                # ------------------------------------------------

                st.subheader("📊 Prediction Results")

                col1, col2, col3 = st.columns(3)

                col1.metric(
                    "Raw ML Prediction",
                    f"{raw:.3f} units"
                )

                col2.metric(
                    "Predicted Demand",
                    f"{rounded} units"
                )

                col3.metric(
                    "7-Day Average Baseline",
                    f"{seven_day_average:.2f} units"
                )

                st.divider()

                # ------------------------------------------------
                # HISTORICAL INFORMATION
                # ------------------------------------------------

                st.subheader(
                    "📅 Historical Demand Information"
                )

                col1, col2 = st.columns(2)

                col1.metric(
                    "Historical Average Demand",
                    f"{average_demand:.2f} units/day"
                )

                col2.metric(
                    "Last 7 Days Average",
                    f"{seven_day_average:.2f} units/day"
                )

                st.write(
                    f"**Product ID:** {product_id}"
                )

                st.write(
                    f"**Prediction Date:** {prediction_date}"
                )

                st.subheader("Previous Seven Days")

                historical_display = last_7_records[
                    ["date", "units_sold"]
                ].copy()

                historical_display["date"] = (
                    historical_display["date"].dt.strftime(
                        "%Y-%m-%d"
                    )
                )

                historical_display = historical_display.rename(
                    columns={
                        "date": "Date",
                        "units_sold": "Units Sold"
                    }
                )

                st.dataframe(
                    historical_display,
                    use_container_width=True,
                    hide_index=True
                )

                # ------------------------------------------------
                # MODEL INPUT FEATURES
                # ------------------------------------------------

                st.subheader(
                    "⚙️ Features Sent to the ML Model"
                )

                st.dataframe(
                    input_data,
                    use_container_width=True,
                    hide_index=True
                )

                # ------------------------------------------------
                # COMPARISON WITH BASELINE
                # ------------------------------------------------

                st.subheader(
                    "📈 ML Prediction vs Historical Baseline"
                )

                difference = abs(
                    nonnegative - seven_day_average
                )

                if difference > 2:

                    st.warning(
                        "The ML prediction differs considerably "
                        "from the seven-day average. Review the "
                        "historical data and model performance."
                    )

                else:

                    st.success(
                        "The ML prediction is close to the "
                        "seven-day average."
                    )

                st.caption(
                    "The seven-day average is only a comparison "
                    "baseline. The ML forecast is generated by "
                    "the trained model."
                )

                st.caption(
                    f"Model used: {model_name}"
                )

            except Exception as e:

                st.error(
                    f"Prediction failed: {e}"
                )
