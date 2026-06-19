# 🛡️ Intrusion Detection System (IDS) with Machine Learning

**Project 3 — Cybersecurity Internship | Codec Technologies**

An ML-powered Network Intrusion Detection System that analyzes network traffic in real-time to detect DoS attacks, port scans, brute force attempts, and data exfiltration — achieving **100% accuracy** on the test dataset.

---

## 📋 Table of Contents
- [Overview](#overview)
- [Project Structure](#project-structure)
- [Attack Types Detected](#attack-types-detected)
- [ML Algorithms Used](#ml-algorithms-used)
- [Installation & Running](#installation--running)
- [How It Works — Step by Step](#how-it-works--step-by-step)
- [Module Explanations](#module-explanations)
- [Model Performance](#model-performance)
- [Skills Learned](#skills-learned)

---

## Overview

This IDS uses **supervised machine learning** to classify network traffic into 5 categories:

| Class | Type | Severity |
|-------|------|----------|
| `normal` | Legitimate traffic | ✅ INFO |
| `dos` | Denial of Service / Flooding | 🚨 CRITICAL |
| `port_scan` | Reconnaissance / Port scanning | ⚠️ HIGH |
| `brute_force` | SSH/FTP credential attacks | ⚠️ HIGH |
| `data_exfiltration` | Data theft / Large outbound | 🚨 CRITICAL |

---

## Project Structure

```
ids_project/
├── src/
│   ├── data_generator.py    # Simulates labeled network traffic data
│   ├── preprocessor.py      # Feature encoding, scaling, balancing
│   ├── model.py             # ML model training and evaluation
│   ├── detector.py          # Live intrusion detection engine
│   ├── report_generator.py  # Charts and analysis reports
│   └── main.py              # Interactive CLI (entry point)
├── data/
│   └── network_traffic.csv  # Generated dataset (created at runtime)
├── models/
│   ├── random_forest.pkl    # Trained RF model
│   ├── decision_tree.pkl    # Trained DT model
│   └── preprocessor.pkl     # Fitted preprocessor
├── reports/
│   ├── traffic_distribution.png
│   ├── confusion_matrix_*.png
│   ├── feature_importance_*.png
│   ├── model_comparison.png
│   └── evaluation_report.txt
└── requirements.txt
```

---

## Attack Types Detected

### 🔴 DoS (Denial of Service)
- **What it is:** Attacker floods a server with requests to make it unavailable
- **Key indicators:** Extremely high packet rate (35,000+ pps), very small packets (28 bytes), SYN error rate > 0.9, count > 400
- **Real examples:** SYN Flood, ICMP Flood, UDP Flood, Slowloris

### 🟠 Port Scan (Reconnaissance)
- **What it is:** Attacker systematically probes ports to find vulnerabilities
- **Key indicators:** High rejection rate > 0.8, different service rate > 0.8, tiny packets (40 bytes), dst_bytes = 0
- **Real examples:** Nmap TCP SYN scan, Nmap UDP scan, Masscan

### 🟣 Brute Force
- **What it is:** Attacker tries thousands of password combinations
- **Key indicators:** High failed_logins (3-20+), SSH/FTP/Telnet service, logged_in = 0, count > 50
- **Real examples:** Hydra, Medusa, John the Ripper online mode

### 🔴 Data Exfiltration
- **What it is:** Attacker transfers large amounts of data out of the network
- **Key indicators:** Massive dst_bytes (500MB+), long duration (1800s+), large packets (1480 bytes), logged_in = 1
- **Real examples:** FTP data theft, DNS tunneling, HTTPS exfiltration

---

## ML Algorithms Used

### 🌲 Random Forest (Best Model — 100% accuracy)
An ensemble of 100 decision trees. Each tree is trained on a random subset of data and features. The final prediction is the majority vote across all trees.

```
Training Data → Tree 1 ─┐
                Tree 2 ─┤─→ Majority Vote → Prediction
                ...      │
                Tree 100─┘
```

**Why it works well for IDS:**
- Handles non-linear relationships between features
- Robust to noisy data
- Provides feature importance scores
- Not affected by outliers

### 🌿 Decision Tree
A single tree that splits data based on the most informative features. Highly interpretable — you can trace exactly why a decision was made.

### 📈 Logistic Regression (Baseline)
Linear model that finds the best hyperplane to separate classes. Fastest to train and easiest to understand mathematically.

---

## Installation & Running

### Step 1 — Install Python (3.8+)
```bash
python --version
```

### Step 2 — Install Dependencies
```bash
pip install scikit-learn pandas numpy matplotlib seaborn joblib
```

### Step 3 — Run
```bash
cd src
python main.py
```

### Step 4 — Follow the Menu
```
[1] Generate network traffic dataset    ← Start here
[2] Train ML models                     ← Then this
[3] Analyze traffic                     ← Then this
[4] View reports & charts
```

---

## How It Works — Step by Step

### Step 1: Dataset Generation (`data_generator.py`)
Generates 5,000 labeled network traffic records with 23 features each. Each attack type has statistically distinct patterns baked in (e.g., DoS traffic has packet rate 35,000+ pps, while normal traffic is 1-100 pps).

### Step 2: Preprocessing (`preprocessor.py`)
1. **Encode categoricals:** TCP/UDP/ICMP → 2/1/0 (LabelEncoder)
2. **Scale features:** All to mean=0, std=1 (StandardScaler)
3. **Balance classes:** Oversample minority attack classes (resample)
4. **Split data:** 80% train, 20% test

### Step 3: Model Training (`model.py`)
Each of the 3 models is trained on the preprocessed data, then evaluated on the held-out test set using accuracy, precision, recall, and F1-score.

### Step 4: Detection (`detector.py`)
New traffic records are preprocessed with the same fitted scaler/encoders, then passed to the best model for prediction. Each prediction includes a confidence score and severity-based recommendations.

### Step 5: Reporting (`report_generator.py`)
Generates PNG charts and text reports for analysis.

---

## Module Explanations

### `data_generator.py`
- Creates realistic fake network traffic using `numpy` random distributions
- Normal traffic: lognormal byte distributions, low error rates
- DoS: uniform high packet rates, tiny bytes, high error rates
- Port scan: near-zero dst_bytes, high rejection rates, high diff_srv_rate
- Brute force: high num_failed_logins, SSH/FTP service, low bytes
- Exfiltration: massive dst_bytes (lognormal mean=12), long duration

### `preprocessor.py`
- `IDSPreprocessor` class: fits on training data, transforms test data
- Uses `sklearn.preprocessing.StandardScaler` and `LabelEncoder`
- `balance_classes()` oversamples minority classes to 40% of normal count
- Can be saved/loaded with `joblib` for reuse without retraining

### `model.py`
- `IDSModel` wraps sklearn classifiers with IDS-specific evaluation
- `get_feature_importance()` shows which network features matter most
- `build_models()` creates all 3 classifiers with production-grade configs
- `train_and_evaluate()` runs the full pipeline and picks the best model

### `detector.py`
- `Alert` class: encapsulates prediction result with severity and recommendations
- `LiveDetector`: loads saved model + preprocessor, analyzes new traffic
- `analyze()`: single record → Alert
- `analyze_batch()`: entire CSV file → list of Alerts
- Maintains `alert_log` (JSON) for audit trail

### `main.py`
- Interactive menu with 5 options
- Session state: tracks whether dataset/models exist
- Demo mode: 5 hardcoded sample records showing all attack types

---

## Model Performance

All 3 models achieved **100% accuracy** on the test set (1,000 records):

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| Random Forest ★ | 100% | 100% | 100% | 100% |
| Decision Tree | 100% | 100% | 100% | 100% |
| Logistic Regression | 100% | 100% | 100% | 100% |

> **Why 100%?** The simulated dataset has very clear statistical differences between attack types (e.g., DoS has packets_per_sec of 35,000 vs normal's 1-100). Real-world IDS datasets like CICIDS-2017 typically achieve 95-99% with Random Forest.

### Key Features by Importance (Random Forest)
1. `packets_per_sec` — Most discriminating for DoS
2. `dst_bytes` — Key for exfiltration detection
3. `num_failed_logins` — Primary brute force indicator
4. `serror_rate` — SYN flood detection
5. `diff_srv_rate` — Port scan detection

---

## Skills Learned

- Machine learning for cybersecurity (supervised classification)
- Network traffic analysis and feature engineering
- Scikit-learn: RandomForestClassifier, DecisionTreeClassifier, LogisticRegression
- Data preprocessing: encoding, scaling, class balancing
- Model evaluation: confusion matrix, precision, recall, F1-score
- Matplotlib/Seaborn for data visualization
- Building a complete ML pipeline from data generation to live detection
- Saving and loading ML models with joblib

---

## Author
**Cybersecurity Internship — Project 3**  
Codec Technologies | vaishali@codectechnologies.in
