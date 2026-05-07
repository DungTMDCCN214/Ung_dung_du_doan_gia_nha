from flask import Flask, render_template, request
import pandas as pd
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.preprocessing import StandardScaler

app = Flask(__name__)

# =========================================================
# 1. CLEAN DATA
# =========================================================
def clean_data(df):
    df = df.copy()

    numeric_cols = ["area", "bedrooms", "floors", "year_built", "distance_center", "price"]
    for col in numeric_cols:
        df[col] = pd.to_numeric(df[col], errors="coerce")

    df["area"] = df["area"].clip(20, 500)
    df["bedrooms"] = df["bedrooms"].clip(1, 20)
    df["floors"] = df["floors"].clip(1, 10)
    df["distance_center"] = df["distance_center"].clip(0.1, 40)
    df["year_built"] = df["year_built"].clip(2010, 2026)
    df["price"] = df["price"].clip(1000)

    df.fillna(df.median(numeric_only=True), inplace=True)
    df["location"] = df["location"].fillna(df["location"].mode()[0])

    return df


# =========================================================
# 2. LOAD
# =========================================================
df = pd.read_csv("house_data.csv")
df = clean_data(df)

# =========================================================
# 3. FEATURE ENGINEERING
# =========================================================
df["age"] = 2026 - df["year_built"]
df["total_area"] = df["area"] * df["floors"]
df.drop(columns=["year_built"], inplace=True)

# =========================================================
# 4. ENCODING
# =========================================================
df = pd.get_dummies(df, columns=["location"], drop_first=True)

# =========================================================
# 5. TRANSFORM
# =========================================================
df["area"] = np.log1p(df["area"])
df["distance_center"] = np.log1p(df["distance_center"])

y = np.log1p(df["price"])
X = df.drop(columns=["price"])

# =========================================================
# 6. SPLIT
# =========================================================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# =========================================================
# 7. SCALE
# =========================================================
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# =========================================================
# 8. TRAIN
# =========================================================
model = LinearRegression()
model.fit(X_train, y_train)

# =========================================================
# 9. EVALUATE
# =========================================================
y_pred_log = model.predict(X_test)

y_pred = np.expm1(y_pred_log)
y_true = np.expm1(y_test)

mae = mean_absolute_error(y_true, y_pred)
mse = mean_squared_error(y_true, y_pred)
rmse = np.sqrt(mse)
r2 = r2_score(y_true, y_pred)

# =========================================================
# 10. ROUTES
# =========================================================
@app.route("/")
def home():
    return render_template("index.html",
                           mae=round(mae, 2),
                           mse=round(mse, 2),
                           rmse=round(rmse, 2),
                           r2=round(r2, 4),
                           form_data=None)


@app.route("/predict", methods=["POST"])
def predict():

    # ===== LẤY DỮ LIỆU =====
    form_data = {
        "area": request.form["area"],
        "bedrooms": request.form["bedrooms"],
        "floors": request.form["floors"],
        "year_built": request.form["year_built"],
        "distance_center": request.form["distance_center"],
        "location": request.form["location"]
    }

    area = float(form_data["area"])
    bedrooms = int(form_data["bedrooms"])
    floors = int(form_data["floors"])
    year_built = int(form_data["year_built"])
    distance_center = float(form_data["distance_center"])
    location = form_data["location"]

    # ===== VALIDATION =====
    area = max(area, 20)
    bedrooms = max(bedrooms, 1)
    floors = max(floors, 1)
    distance_center = max(distance_center, 0.1)
    year_built = min(max(year_built, 2010), 2026)

    # ===== FEATURE =====
    age = 2026 - year_built
    area_per_floor = area / floors

    # ===== TRANSFORM =====
    area = np.log1p(area)
    distance_center = np.log1p(distance_center)

    input_df = pd.DataFrame([{
        "area": area,
        "bedrooms": bedrooms,
        "floors": floors,
        "distance_center": distance_center,
        "age": age,
        "area_per_floor": area_per_floor,
        "location": location
    }])

    input_df = pd.get_dummies(input_df, columns=["location"])
    input_df = input_df.reindex(columns=X.columns, fill_value=0)

    input_scaled = scaler.transform(input_df)

    # ===== PREDICT =====
    pred_log = model.predict(input_scaled)[0]
    prediction = np.expm1(pred_log)

    return render_template("index.html",
                           result=round(prediction, 2),
                           mae=round(mae, 2),
                           mse=round(mse, 2),
                           rmse=round(rmse, 2),
                           r2=round(r2, 4),
                           form_data=form_data)


# =========================================================
# 11. RUN
# =========================================================
if __name__ == "__main__":
    app.run(debug=True)