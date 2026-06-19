"""
Feature Engineering & Preprocessing
=====================================
Prepares raw network traffic data for ML model training.

Steps:
  1. Encode categorical features (protocol, service, flag)
  2. Scale numerical features (StandardScaler)
  3. Handle class imbalance with SMOTE-like oversampling
  4. Split into train/test sets
  5. Generate feature importance report
"""

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.utils import resample
import joblib
import os

CATEGORICAL_COLS = ["protocol", "service", "flag"]
DROP_COLS        = ["label", "attack_type", "timestamp"]
TARGET_COL       = "label"
BINARY_TARGET    = "is_attack"   # 0=normal, 1=any attack

FEATURE_DESCRIPTIONS = {
    "duration":           "Length of connection in seconds",
    "src_bytes":          "Bytes sent from source to destination",
    "dst_bytes":          "Bytes sent from destination to source",
    "land":               "1 if source and destination are same host/port",
    "wrong_fragments":    "Number of wrong fragments",
    "urgent":             "Number of urgent packets",
    "hot":                "Number of hot indicators",
    "num_failed_logins":  "Number of failed login attempts",
    "logged_in":          "1 if successfully logged in",
    "num_compromised":    "Number of compromised conditions",
    "count":              "Connections to same host in past 2 seconds",
    "srv_count":          "Connections to same service in past 2 seconds",
    "serror_rate":        "% connections with SYN errors",
    "rerror_rate":        "% connections with REJ errors",
    "same_srv_rate":      "% connections to same service",
    "diff_srv_rate":      "% connections to different services",
    "dst_host_count":     "Connections to same destination host",
    "dst_host_srv_count": "Connections to same destination service",
    "packets_per_sec":    "Network packets per second",
    "bytes_per_packet":   "Average bytes per packet",
}


class IDSPreprocessor:
    """
    Handles all data preprocessing for the IDS model.
    Fits on training data and transforms both train and test sets.
    """

    def __init__(self):
        self.scaler          = StandardScaler()
        self.label_encoders  = {}   # One per categorical column
        self.feature_names   = []
        self.target_encoder  = LabelEncoder()
        self.is_fitted       = False

    def load_data(self, filepath: str) -> pd.DataFrame:
        """Load and validate the network traffic CSV."""
        print(f"[Preprocessor] Loading data from: {filepath}")
        df = pd.read_csv(filepath)
        print(f"[Preprocessor] Loaded {len(df):,} records, {len(df.columns)} columns")
        print(f"[Preprocessor] Class distribution:")
        for label, count in df[TARGET_COL].value_counts().items():
            pct = count / len(df) * 100
            bar = "█" * int(pct / 2)
            print(f"  {label:<20} {count:>5,}  ({pct:5.1f}%) {bar}")
        return df

    def encode_categoricals(self, df: pd.DataFrame, fit: bool = True) -> pd.DataFrame:
        """
        Label-encode categorical columns (protocol, service, flag).

        Args:
            df: Input DataFrame
            fit: If True, fit encoders on this data (training). If False, use existing.
        """
        df = df.copy()
        for col in CATEGORICAL_COLS:
            if col not in df.columns:
                continue
            if fit:
                le = LabelEncoder()
                df[col] = le.fit_transform(df[col].astype(str))
                self.label_encoders[col] = le
            else:
                le = self.label_encoders[col]
                # Handle unseen categories gracefully
                known = set(le.classes_)
                df[col] = df[col].astype(str).apply(
                    lambda x: x if x in known else le.classes_[0]
                )
                df[col] = le.transform(df[col])
        return df

    def balance_classes(self, X: pd.DataFrame, y: pd.Series) -> tuple:
        """
        Balance class distribution by oversampling minority attack classes.

        This prevents the model from being biased toward predicting 'normal'
        just because normal traffic is the majority class.
        """
        df = X.copy()
        df["_label"] = y.values

        normal_df  = df[df["_label"] == "normal"]
        attack_df  = df[df["_label"] != "normal"]

        # Oversample attack classes to 40% of normal count
        target_n = int(len(normal_df) * 0.4)
        if len(attack_df) < target_n:
            attack_df = resample(attack_df, replace=True, n_samples=target_n, random_state=42)

        balanced = pd.concat([normal_df, attack_df]).sample(frac=1, random_state=42)
        y_bal = balanced.pop("_label")
        return balanced, y_bal

    def fit_transform(self, df: pd.DataFrame) -> tuple:
        """
        Full preprocessing pipeline for training data.

        Returns:
            X_train, X_test, y_train, y_test, feature_names
        """
        print("\n[Preprocessor] Starting preprocessing pipeline...")

        # 1. Encode categoricals
        df = self.encode_categoricals(df, fit=True)

        # 2. Separate features and target
        feature_cols = [c for c in df.columns if c not in DROP_COLS and c != TARGET_COL and c != "timestamp"]
        X = df[feature_cols].fillna(0)
        y = df[TARGET_COL]
        self.feature_names = list(X.columns)

        print(f"[Preprocessor] Features: {len(self.feature_names)}")

        # 3. Train/test split BEFORE balancing (test stays realistic)
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )

        # 4. Balance training set only
        X_train, y_train = self.balance_classes(X_train, y_train)
        print(f"[Preprocessor] After balancing - Train: {len(X_train):,}, Test: {len(X_test):,}")

        # 5. Scale features
        X_train_scaled = pd.DataFrame(
            self.scaler.fit_transform(X_train),
            columns=self.feature_names
        )
        X_test_scaled = pd.DataFrame(
            self.scaler.transform(X_test),
            columns=self.feature_names
        )

        self.is_fitted = True
        print("[Preprocessor] Pipeline complete!")
        return X_train_scaled, X_test_scaled, y_train, y_test

    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        """Transform new data using fitted preprocessor (for prediction)."""
        if not self.is_fitted:
            raise RuntimeError("Preprocessor not fitted. Call fit_transform() first.")
        df = self.encode_categoricals(df, fit=False)
        feature_cols = [c for c in self.feature_names if c in df.columns]
        X = df[feature_cols].fillna(0)
        # Add missing columns as 0
        for col in self.feature_names:
            if col not in X.columns:
                X[col] = 0
        X = X[self.feature_names]
        return pd.DataFrame(self.scaler.transform(X), columns=self.feature_names)

    def save(self, path: str):
        """Save fitted preprocessor to disk."""
        joblib.dump(self, path)
        print(f"[Preprocessor] Saved to: {path}")

    @staticmethod
    def load(path: str):
        """Load a previously fitted preprocessor."""
        return joblib.load(path)
