import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.metrics import classification_report, roc_auc_score
from sklearn.utils import resample
import os

def train_and_save_model():
    try:
        # Load dataset
        if not os.path.exists("Airlines.csv"):
            raise FileNotFoundError("Airlines.csv not found in current directory")
            
        df = pd.read_csv("Airlines.csv")

        # Data validation
        required_columns = {'Airline', 'AirportFrom', 'AirportTo', 'DayOfWeek', 'Time', 'Length', 'Delay'}
        if not required_columns.issubset(df.columns):
            missing = required_columns - set(df.columns)
            raise ValueError(f"Missing required columns: {missing}")

        # Data preparation
        df = df.drop(columns=["id", "Flight"])
        df["DayOfWeek"] = df["DayOfWeek"].astype("category")

        # Check class balance
        print("Original class distribution:")
        print(df["Delay"].value_counts())

        # One-hot encode
        df_encoded = pd.get_dummies(df, columns=["Airline", "AirportFrom", "AirportTo", "DayOfWeek"])
        X = df_encoded.drop(columns=["Delay"])
        y = df_encoded["Delay"]

        # Save columns first
        joblib.dump(X.columns.tolist(), "model_columns.pkl")
        print(f"Saved {len(X.columns)} feature columns")

        # Balance classes
        df_resample = df_encoded.copy()
        df_minority = df_resample[df_resample["Delay"] == 1]
        df_majority = df_resample[df_resample["Delay"] == 0]
        
        df_minority_upsampled = resample(
            df_minority,
            replace=True,
            n_samples=len(df_majority),
            random_state=42
        )
        df_balanced = pd.concat([df_majority, df_minority_upsampled]).sample(frac=1, random_state=42)
        X = df_balanced.drop(columns=["Delay"])
        y = df_balanced["Delay"]

        # Train/test split
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

        # Model training
        model = RandomForestClassifier(
            n_estimators=200,
            max_depth=20,
            min_samples_split=5,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        # Evaluation
        print("\nModel Performance:")
        print(classification_report(y_test, model.predict(X_test)))
        print(f"ROC AUC: {roc_auc_score(y_test, model.predict_proba(X_test)[:, 1]):.4f}")

        # Save model
        joblib.dump(model, "flight_delay_model.pkl")
        print(" Model successfully trained and saved")
        
        return True
        
    except Exception as e:
        print(f" Training failed: {str(e)}")
        if os.path.exists("model_columns.pkl"):
            os.remove("model_columns.pkl")
        return False

if __name__ == "__main__":
    if train_and_save_model():
        print("You can now run 'streamlit run app.py' to use the prediction interface")
    else:
        print("Please fix the errors and try again")