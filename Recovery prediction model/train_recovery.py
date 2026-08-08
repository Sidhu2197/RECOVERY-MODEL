"""
Training script for the Recovery Prediction model.
Run this during the build step to generate recovery_model.pkl.
"""
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib
import os

def train_and_save():
    csv_path = os.path.join(os.path.dirname(__file__), "recovery_score_dataset.csv")
    model_path = os.path.join(os.path.dirname(__file__), "recovery_model.pkl")

    print("Loading dataset...")
    df = pd.read_csv(csv_path)

    x = df.drop(["recovery_score"], axis=1)
    y = df["recovery_score"]

    x_train, x_temp, y_train, y_temp = train_test_split(
        x, y, test_size=0.2, random_state=42
    )
    x_valid, x_test, y_valid, y_test = train_test_split(
        x_temp, y_temp, test_size=0.5, random_state=42
    )

    print("Training Random Forest Regressor...")
    rf = RandomForestRegressor(n_estimators=50, random_state=42)
    rf.fit(x_train, y_train)

    # Evaluate
    rfpred = rf.predict(x_test)
    print(f"  MAE : {np.round(mean_absolute_error(y_test, rfpred), 2)}")
    print(f"  MSE : {np.round(mean_squared_error(y_test, rfpred), 2)}")
    print(f"  RMSE: {np.round(np.sqrt(mean_squared_error(y_test, rfpred)), 2)}")
    print(f"  R²  : {np.round(r2_score(y_test, rfpred), 2)}")

    # Save model
    joblib.dump(rf, model_path)
    print(f"Model saved to {model_path}")

if __name__ == "__main__":
    train_and_save()
