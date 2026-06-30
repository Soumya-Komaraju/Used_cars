import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score
import pickle

def train(df):

    # Select required columns
    df = df[["brand", "year", "km_driven", "fuel_type", "price"]].copy()

    # Convert categorical columns to numeric
    df["brand"] = df["brand"].astype("category").cat.codes
    df["fuel_type"] = df["fuel_type"].astype("category").cat.codes

    X = df[["brand", "year", "km_driven", "fuel_type"]]
    y = df["price"]

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Models
    models = {
        "Linear Regression": LinearRegression(),
        "Decision Tree": DecisionTreeRegressor(random_state=42),
        "Random Forest": RandomForestRegressor(random_state=42)
    }

    scores = {}

    # Train and evaluate
    for name, model in models.items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)
        scores[name] = r2_score(y_test, y_pred)

    # Best model
    best_model_name = max(scores, key=scores.get)
    best_score = scores[best_model_name]

    best_model = models[best_model_name]

    # Save model
    with open("model.pkl", "wb") as f:
        pickle.dump(best_model, f)

    return scores, best_model_name