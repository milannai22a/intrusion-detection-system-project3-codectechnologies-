"""
IDS Machine Learning Models
=============================
Implements and compares multiple ML algorithms for intrusion detection:

  1. Random Forest     — Ensemble of decision trees (best overall)
  2. Decision Tree     — Single tree, highly interpretable
  3. Logistic Regression — Linear baseline model

Each model is:
  - Trained on balanced network traffic data
  - Evaluated with precision, recall, F1-score, confusion matrix
  - Saved to disk for use in the live detector
"""

import os
import numpy as np
import pandas as pd
import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    classification_report, confusion_matrix,
    accuracy_score, f1_score, precision_score, recall_score
)

MODEL_DIR = "../models"

# Attack type labels
LABELS = ["normal", "dos", "port_scan", "brute_force", "data_exfiltration"]


class IDSModel:
    """
    Wrapper around a scikit-learn classifier with IDS-specific utilities.
    """

    def __init__(self, name: str, model):
        self.name     = name
        self.model    = model
        self.is_trained = False
        self.feature_names = []
        self.metrics  = {}

    def train(self, X_train: pd.DataFrame, y_train: pd.Series):
        """Train the model and store feature names."""
        print(f"\n[{self.name}] Training...")
        self.feature_names = list(X_train.columns)
        self.model.fit(X_train, y_train)
        self.is_trained = True
        print(f"[{self.name}] Training complete!")

    def evaluate(self, X_test: pd.DataFrame, y_test: pd.Series) -> dict:
        """
        Evaluate model performance on test data.

        Key metrics for IDS:
          - Precision: Of all alerts raised, how many were real attacks?
            (Low precision = too many false alarms)
          - Recall: Of all real attacks, how many did we catch?
            (Low recall = missed attacks — dangerous!)
          - F1-Score: Harmonic mean of precision and recall
        """
        y_pred = self.model.predict(X_test)

        acc  = accuracy_score(y_test, y_pred)
        f1   = f1_score(y_test, y_pred, average="weighted", zero_division=0)
        prec = precision_score(y_test, y_pred, average="weighted", zero_division=0)
        rec  = recall_score(y_test, y_pred, average="weighted", zero_division=0)

        self.metrics = {
            "accuracy":  acc,
            "f1_score":  f1,
            "precision": prec,
            "recall":    rec,
            "y_pred":    y_pred,
            "y_test":    y_test,
            "conf_matrix": confusion_matrix(y_test, y_pred, labels=LABELS),
            "class_report": classification_report(y_test, y_pred, zero_division=0),
        }

        print(f"\n[{self.name}] Evaluation Results:")
        print(f"  Accuracy  : {acc:.4f} ({acc*100:.2f}%)")
        print(f"  Precision : {prec:.4f}")
        print(f"  Recall    : {rec:.4f}")
        print(f"  F1-Score  : {f1:.4f}")

        return self.metrics

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        """Predict attack labels for new traffic records."""
        if not self.is_trained:
            raise RuntimeError(f"Model '{self.name}' is not trained yet.")
        return self.model.predict(X)

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        """Return class probabilities (confidence scores)."""
        if hasattr(self.model, "predict_proba"):
            return self.model.predict_proba(X)
        return None

    def get_feature_importance(self) -> pd.DataFrame:
        """
        Get feature importance scores (for tree-based models).
        Shows which network features matter most for detection.
        """
        if not hasattr(self.model, "feature_importances_"):
            return None
        importance = pd.DataFrame({
            "feature":    self.feature_names,
            "importance": self.model.feature_importances_,
        }).sort_values("importance", ascending=False)
        return importance

    def save(self, directory: str = MODEL_DIR):
        """Save trained model to disk."""
        os.makedirs(directory, exist_ok=True)
        path = os.path.join(directory, f"{self.name.lower().replace(' ', '_')}.pkl")
        joblib.dump(self, path)
        print(f"[{self.name}] Model saved to: {path}")
        return path

    @staticmethod
    def load(path: str):
        """Load a saved model."""
        return joblib.load(path)


def build_models() -> list:
    """
    Create all IDS model instances with their configurations.

    Returns:
        List of IDSModel objects ready to train
    """
    return [
        IDSModel("Random Forest", RandomForestClassifier(
            n_estimators=100,       # 100 decision trees in the ensemble
            max_depth=20,           # Prevent overfitting
            min_samples_split=5,
            class_weight="balanced",# Handle class imbalance
            random_state=42,
            n_jobs=-1               # Use all CPU cores
        )),

        IDSModel("Decision Tree", DecisionTreeClassifier(
            max_depth=15,
            min_samples_split=10,
            class_weight="balanced",
            random_state=42,
            criterion="gini"        # Gini impurity for splits
        )),

        IDSModel("Logistic Regression", LogisticRegression(
            max_iter=1000,
            class_weight="balanced",
            random_state=42,
            solver="lbfgs",
            
            C=1.0                   # Regularization strength
        )),
    ]


def train_and_evaluate(X_train, X_test, y_train, y_test,
                       model_dir: str = MODEL_DIR) -> tuple:
    """
    Train all models, evaluate them, and save the best one.

    Returns:
        best_model, all_results
    """
    models  = build_models()
    results = {}

    print("\n" + "="*60)
    print("  TRAINING ALL IDS MODELS")
    print("="*60)

    for model in models:
        model.train(X_train, y_train)
        metrics = model.evaluate(X_test, y_test)
        results[model.name] = metrics
        model.save(model_dir)

    # Pick best model by F1-score
    best_name  = max(results, key=lambda k: results[k]["f1_score"])
    best_model = next(m for m in models if m.name == best_name)

    print(f"\n{'='*60}")
    print(f"  BEST MODEL: {best_name}")
    print(f"  F1-Score:   {results[best_name]['f1_score']:.4f}")
    print(f"{'='*60}")

    # Summary comparison
    print("\n  MODEL COMPARISON:")
    print(f"  {'Model':<25} {'Accuracy':>10} {'Precision':>10} {'Recall':>8} {'F1':>8}")
    print("  " + "-"*65)
    for name, m in results.items():
        marker = " ★" if name == best_name else ""
        print(f"  {name:<25} {m['accuracy']:>10.4f} {m['precision']:>10.4f} "
              f"{m['recall']:>8.4f} {m['f1_score']:>8.4f}{marker}")

    return best_model, results
