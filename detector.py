"""
Live Intrusion Detector
========================
Uses trained ML model to analyze network traffic in real-time.

Features:
  - Single packet analysis
  - Batch file analysis
  - Alert severity levels (LOW / MEDIUM / HIGH / CRITICAL)
  - Alert log with timestamps
  - Confidence scores
"""

import os
import json
import numpy as np
import pandas as pd
from datetime import datetime
from preprocessor import IDSPreprocessor
from model import IDSModel

SEVERITY = {
    "normal":            ("INFO",     "✅", "#00d4aa"),
    "dos":               ("CRITICAL", "🚨", "#ef4444"),
    "port_scan":         ("HIGH",     "⚠️ ", "#f59e0b"),
    "brute_force":       ("HIGH",     "🔒", "#8b5cf6"),
    "data_exfiltration": ("CRITICAL", "📤", "#ec4899"),
}

ATTACK_DESCRIPTIONS = {
    "normal":            "Legitimate network traffic. No action needed.",
    "dos":               "Denial of Service attack detected! Source is flooding the network. Block source IP immediately.",
    "port_scan":         "Port scan detected. Attacker is mapping your network. Investigate source IP.",
    "brute_force":       "Brute force login attempt detected. Multiple failed logins. Block source or add CAPTCHA.",
    "data_exfiltration": "Data exfiltration detected! Unusual outbound data volume. Isolate affected system.",
}

RECOMMENDATIONS = {
    "normal":            ["Continue monitoring", "No action required"],
    "dos":               ["Block source IP at firewall", "Enable rate limiting", "Contact ISP if volumetric", "Activate DDoS protection"],
    "port_scan":         ["Log source IP", "Review firewall rules", "Check for subsequent attacks", "Consider honeypot deployment"],
    "brute_force":       ["Block source IP temporarily", "Enable account lockout policy", "Implement MFA", "Review authentication logs"],
    "data_exfiltration": ["Isolate affected system", "Preserve forensic evidence", "Review user activity logs", "Notify security team immediately"],
}


class Alert:
    """Represents a single IDS alert."""

    def __init__(self, traffic_record: dict, prediction: str, confidence: float):
        self.timestamp   = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        self.prediction  = prediction
        self.confidence  = confidence
        sev = SEVERITY.get(prediction, ("UNKNOWN", "❓", "#888"))
        self.severity    = sev[0]
        self.icon        = sev[1]
        self.description = ATTACK_DESCRIPTIONS.get(prediction, "Unknown traffic type.")
        self.recommendations = RECOMMENDATIONS.get(prediction, [])
        self.record      = traffic_record

    def to_dict(self) -> dict:
        return {
            "timestamp":       self.timestamp,
            "severity":        self.severity,
            "prediction":      self.prediction,
            "confidence":      f"{self.confidence:.2%}",
            "description":     self.description,
            "recommendations": self.recommendations,
        }

    def display(self):
        """Print formatted alert to console."""
        sev_colors = {"INFO": "\033[92m", "HIGH": "\033[93m",
                      "CRITICAL": "\033[91m", "UNKNOWN": "\033[90m"}
        reset = "\033[0m"
        color = sev_colors.get(self.severity, reset)

        print(f"\n  {self.icon} {color}[{self.severity}]{reset} {self.timestamp}")
        print(f"  Traffic Type : {self.prediction.upper()}")
        print(f"  Confidence   : {self.confidence:.2%}")
        print(f"  Description  : {self.description}")
        if self.severity != "INFO":
            print(f"  Actions      :")
            for rec in self.recommendations:
                print(f"    → {rec}")


class LiveDetector:
    """
    Real-time network intrusion detector using trained ML model.
    """

    def __init__(self, model_path: str, preprocessor_path: str):
        print(f"[Detector] Loading model from: {model_path}")
        self.model        = IDSModel.load(model_path)
        print(f"[Detector] Loading preprocessor from: {preprocessor_path}")
        self.preprocessor = IDSPreprocessor.load(preprocessor_path)
        self.alert_log    = []
        self.stats        = {l: 0 for l in SEVERITY}
        print(f"[Detector] Ready! Using model: {self.model.name}")

    def analyze(self, traffic_record: dict) -> Alert:
        """
        Analyze a single network traffic record.

        Args:
            traffic_record: dict with network feature values

        Returns:
            Alert object with prediction and recommendations
        """
        df = pd.DataFrame([traffic_record])
        X  = self.preprocessor.transform(df)

        prediction = self.model.predict(X)[0]
        probas     = self.model.predict_proba(X)
        confidence = float(np.max(probas)) if probas is not None else 1.0

        alert = Alert(traffic_record, prediction, confidence)
        self.alert_log.append(alert.to_dict())
        self.stats[prediction] = self.stats.get(prediction, 0) + 1
        return alert

    def analyze_batch(self, filepath: str) -> list:
        """
        Analyze a CSV file of traffic records.

        Args:
            filepath: Path to CSV with network traffic features

        Returns:
            List of Alert objects
        """
        print(f"\n[Detector] Analyzing file: {filepath}")
        df     = pd.read_csv(filepath)
        alerts = []

        # Remove label columns if present (real traffic won't have these)
        for col in ["label", "attack_type", "timestamp"]:
            if col in df.columns:
                df = df.drop(columns=[col])

        print(f"[Detector] Processing {len(df):,} traffic records...")

        for _, row in df.iterrows():
            alert = self.analyze(row.to_dict())
            alerts.append(alert)

        # Summary
        attack_alerts = [a for a in alerts if a.prediction != "normal"]
        print(f"\n[Detector] Analysis complete:")
        print(f"  Total records : {len(alerts):,}")
        print(f"  Normal        : {len(alerts) - len(attack_alerts):,}")
        print(f"  Attacks found : {len(attack_alerts):,}")

        by_type = {}
        for a in attack_alerts:
            by_type[a.prediction] = by_type.get(a.prediction, 0) + 1
        for atype, count in by_type.items():
            sev = SEVERITY.get(atype, ("?","?",""))[0]
            print(f"    {atype:<25} {count:>4} [{sev}]")

        return alerts

    def save_alert_log(self, path: str = "../reports/alert_log.json"):
        """Save all alerts to JSON file."""
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.alert_log, f, indent=2)
        print(f"[Detector] Alert log saved: {path} ({len(self.alert_log)} alerts)")

    def get_stats(self) -> dict:
        """Return detection statistics."""
        total = sum(self.stats.values())
        return {
            "total_analyzed": total,
            "by_type":        self.stats,
            "attack_rate":    (total - self.stats.get("normal", 0)) / max(total, 1),
        }
