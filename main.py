"""
Intrusion Detection System — Interactive CLI
=============================================
Menu-driven interface to:
  1. Generate dataset
  2. Train ML models
  3. Analyze traffic (manual input or file)
  4. View reports and statistics

Run: python main.py
"""

import os
import sys
import time

# ── Path Setup ─────────────────────────────────────────────────────────────
BASE_DIR        = os.path.dirname(os.path.abspath(__file__))
DATA_DIR        = os.path.join(BASE_DIR, "../data")
MODEL_DIR       = os.path.join(BASE_DIR, "../models")
REPORTS_DIR     = os.path.join(BASE_DIR, "../reports")
PREPROCESSOR_PATH = os.path.join(MODEL_DIR, "preprocessor.pkl")
BEST_MODEL_PATH   = os.path.join(MODEL_DIR, "random_forest.pkl")

for d in [DATA_DIR, MODEL_DIR, REPORTS_DIR]:
    os.makedirs(d, exist_ok=True)

from data_generator import generate_dataset
from preprocessor import IDSPreprocessor
from model import train_and_evaluate
from report_generator import generate_all_reports

SEP  = "=" * 62
SEP2 = "-" * 62

# ── Helpers ────────────────────────────────────────────────────────────────

def clear():
    os.system("cls" if os.name == "nt" else "clear")

def pause():
    input("\n  Press Enter to continue...")

def header(title):
    print(f"\n{SEP}")
    print(f"  🛡️  {title}")
    print(SEP)

def success(msg): print(f"\n  ✅ {msg}")
def error(msg):   print(f"\n  ❌ {msg}")
def info(msg):    print(f"\n  ℹ️  {msg}")

def get_input(prompt, allow_empty=False):
    while True:
        val = input(f"\n  {prompt}: ").strip()
        if val or allow_empty:
            return val
        print("  ⚠️  Input cannot be empty.")

def get_float(prompt, default=None):
    while True:
        val = input(f"\n  {prompt}{f' [{default}]' if default else ''}: ").strip()
        if not val and default is not None:
            return default
        try:
            return float(val)
        except ValueError:
            print("  ⚠️  Please enter a number.")

def get_int(prompt, default=None, min_val=None, max_val=None):
    while True:
        val = input(f"\n  {prompt}{f' [{default}]' if default else ''}: ").strip()
        if not val and default is not None:
            return default
        try:
            n = int(val)
            if min_val and n < min_val:
                print(f"  ⚠️  Minimum is {min_val}.")
                continue
            if max_val and n > max_val:
                print(f"  ⚠️  Maximum is {max_val}.")
                continue
            return n
        except ValueError:
            print("  ⚠️  Please enter a whole number.")

def print_menu(title, options):
    print(f"\n{SEP2}")
    print(f"  {title}")
    print(SEP2)
    for key, label in options:
        print(f"  [{key}] {label}")
    print(SEP2)

def models_trained() -> bool:
    return os.path.exists(BEST_MODEL_PATH) and os.path.exists(PREPROCESSOR_PATH)

def load_detector():
    """Load the live detector (requires trained models)."""
    if not models_trained():
        error("Models not trained yet! Please train models first (Option 2).")
        return None
    sys.path.insert(0, BASE_DIR)
    from detector import LiveDetector
    return LiveDetector(BEST_MODEL_PATH, PREPROCESSOR_PATH)

# ══════════════════════════════════════════════════════════════════════════
# STEP 1 — GENERATE DATASET
# ══════════════════════════════════════════════════════════════════════════

def menu_generate_dataset():
    header("Generate Network Traffic Dataset")
    print("""
  This generates a realistic labeled network traffic dataset with:
    • Normal traffic (HTTP, DNS, FTP, SSH browsing patterns)
    • DoS attacks (SYN flood, ICMP flood)
    • Port scans (TCP SYN scans across many ports)
    • Brute force (repeated SSH/FTP login attempts)
    • Data exfiltration (large unusual outbound transfers)
    """)

    print_menu("Dataset Size", [
        ("1", "Small  — 2,000 records  (fast, for testing)"),
        ("2", "Medium — 5,000 records  (recommended)"),
        ("3", "Large  — 10,000 records (most realistic)"),
        ("4", "Custom — enter your own numbers"),
    ])

    c = get_input("Choose size")

    presets = {
        "1": (1200, 300, 250, 150, 100),
        "2": (3000, 800, 600, 400, 200),
        "3": (6000, 1600, 1200, 800, 400),
    }

    if c in presets:
        n_normal, n_dos, n_scan, n_brute, n_exfil = presets[c]
    elif c == "4":
        print("\n  Enter number of records for each type:")
        n_normal = get_int("Normal traffic", default=3000, min_val=100)
        n_dos    = get_int("DoS attacks",    default=800,  min_val=50)
        n_scan   = get_int("Port scans",     default=600,  min_val=50)
        n_brute  = get_int("Brute force",    default=400,  min_val=50)
        n_exfil  = get_int("Data exfiltration", default=200, min_val=50)
    else:
        error("Invalid choice.")
        return

    output_path = os.path.join(DATA_DIR, "network_traffic.csv")
    print()
    df = generate_dataset(
        output_path=output_path,
        n_normal=n_normal, n_dos=n_dos,
        n_scan=n_scan, n_brute=n_brute, n_exfil=n_exfil
    )
    success(f"Dataset saved to: {output_path}")
    info(f"Total records: {len(df):,} | Columns: {len(df.columns)}")


# ══════════════════════════════════════════════════════════════════════════
# STEP 2 — TRAIN MODELS
# ══════════════════════════════════════════════════════════════════════════

def menu_train_models():
    header("Train Machine Learning Models")
    print("""
  Trains 3 ML classifiers on the network traffic dataset:
    • Random Forest   — ensemble of 100 decision trees (best accuracy)
    • Decision Tree   — single tree, easy to visualize and explain
    • Logistic Regression — linear baseline model

  Each model is evaluated with: Accuracy, Precision, Recall, F1-Score
    """)

    data_path = os.path.join(DATA_DIR, "network_traffic.csv")
    if not os.path.exists(data_path):
        error("Dataset not found! Please generate the dataset first (Option 1).")
        return

    info("Starting training pipeline...")
    start = time.time()

    # Load and preprocess
    preprocessor = IDSPreprocessor()
    df = preprocessor.load_data(data_path)
    X_train, X_test, y_train, y_test = preprocessor.fit_transform(df)

    # Save preprocessor
    preprocessor.save(PREPROCESSOR_PATH)

    # Train all models
    best_model, results = train_and_evaluate(
        X_train, X_test, y_train, y_test, model_dir=MODEL_DIR
    )

    # Generate reports
    generate_all_reports(df, results, best_model, output_dir=REPORTS_DIR)

    elapsed = time.time() - start
    success(f"Training complete in {elapsed:.1f} seconds!")
    success(f"Best model: {best_model.name}")
    info(f"Reports saved to: {REPORTS_DIR}/")
    info("Charts generated: traffic_distribution.png, confusion_matrix_*.png,")
    info("                  feature_importance_*.png, model_comparison.png")


# ══════════════════════════════════════════════════════════════════════════
# STEP 3 — ANALYZE TRAFFIC
# ══════════════════════════════════════════════════════════════════════════

def menu_analyze_traffic():
    header("Analyze Network Traffic")

    if not models_trained():
        error("Models not trained yet! Please train models first (Option 2).")
        return

    print_menu("Analysis Mode", [
        ("1", "Manual input  — enter traffic features yourself"),
        ("2", "Analyze CSV file  — batch analysis of traffic records"),
        ("3", "Quick demo  — analyze sample records from dataset"),
        ("0", "Back"),
    ])

    c = get_input("Choose mode")

    if c == "1":
        analyze_manual()
    elif c == "2":
        analyze_file()
    elif c == "3":
        analyze_demo()
    elif c == "0":
        return
    else:
        error("Invalid choice.")


def analyze_manual():
    """Let user enter traffic features manually."""
    header("Manual Traffic Analysis")
    print("""
  Enter network traffic features to classify.
  Press Enter to use default values (typical normal traffic).
    """)

    print("  --- Connection Features ---")
    duration      = get_float("Duration (seconds)", default=5.0)
    src_bytes     = get_int("Source bytes sent", default=1000)
    dst_bytes     = get_int("Destination bytes sent", default=5000)
    packets_ps    = get_float("Packets per second", default=50.0)
    bytes_pp      = get_float("Bytes per packet", default=512.0)

    print("\n  --- Protocol Features ---")
    print("  Protocol options: TCP / UDP / ICMP")
    protocol = input("\n  Protocol [TCP]: ").strip() or "TCP"
    print("  Service options: http / ftp / ssh / dns / smtp / https / telnet")
    service  = input("\n  Service [http]: ").strip() or "http"
    print("  Flag options: SF / S0 / REJ / RSTO / SH")
    flag     = input("\n  Flag [SF]: ").strip() or "SF"

    print("\n  --- Behavioral Features ---")
    num_failed_logins = get_int("Failed login attempts", default=0)
    serror_rate       = get_float("SYN error rate (0.0-1.0)", default=0.0)
    rerror_rate       = get_float("REJ error rate (0.0-1.0)", default=0.0)
    count             = get_int("Same-host connections (last 2s)", default=10)
    same_srv_rate     = get_float("Same-service rate (0.0-1.0)", default=0.9)
    diff_srv_rate     = get_float("Diff-service rate (0.0-1.0)", default=0.05)

    record = {
        "duration": duration, "protocol": protocol, "service": service,
        "flag": flag, "src_bytes": src_bytes, "dst_bytes": dst_bytes,
        "land": 0, "wrong_fragments": 0, "urgent": 0,
        "hot": 1, "num_failed_logins": num_failed_logins,
        "logged_in": 1 if num_failed_logins == 0 else 0,
        "num_compromised": 0,
        "count": count, "srv_count": count,
        "serror_rate": serror_rate, "rerror_rate": rerror_rate,
        "same_srv_rate": same_srv_rate, "diff_srv_rate": diff_srv_rate,
        "dst_host_count": 20, "dst_host_srv_count": 15,
        "packets_per_sec": packets_ps, "bytes_per_packet": bytes_pp,
    }

    detector = load_detector()
    if not detector:
        return

    print("\n  Analyzing traffic record...")
    alert = detector.analyze(record)
    alert.display()


def analyze_demo():
    """Analyze a few sample records to demonstrate detection."""
    header("Demo: Analyzing Sample Traffic Records")

    detector = load_detector()
    if not detector:
        return

    # Hardcoded sample records representing different attack types
    samples = [
        ("Normal Web Browsing", {
            "duration": 8.0, "protocol": "TCP", "service": "http",
            "flag": "SF", "src_bytes": 3200, "dst_bytes": 15000,
            "land": 0, "wrong_fragments": 0, "urgent": 0, "hot": 1,
            "num_failed_logins": 0, "logged_in": 1, "num_compromised": 0,
            "count": 12, "srv_count": 10, "serror_rate": 0.02,
            "rerror_rate": 0.01, "same_srv_rate": 0.85, "diff_srv_rate": 0.05,
            "dst_host_count": 20, "dst_host_srv_count": 15,
            "packets_per_sec": 45.0, "bytes_per_packet": 800.0,
        }),
        ("DoS SYN Flood", {
            "duration": 0.2, "protocol": "TCP", "service": "http",
            "flag": "S0", "src_bytes": 28, "dst_bytes": 0,
            "land": 0, "wrong_fragments": 1, "urgent": 1, "hot": 0,
            "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "count": 511, "srv_count": 511, "serror_rate": 0.95,
            "rerror_rate": 0.88, "same_srv_rate": 0.98, "diff_srv_rate": 0.01,
            "dst_host_count": 255, "dst_host_srv_count": 250,
            "packets_per_sec": 35000.0, "bytes_per_packet": 28.0,
        }),
        ("SSH Brute Force", {
            "duration": 45.0, "protocol": "TCP", "service": "ssh",
            "flag": "SF", "src_bytes": 450, "dst_bytes": 200,
            "land": 0, "wrong_fragments": 0, "urgent": 0, "hot": 2,
            "num_failed_logins": 15, "logged_in": 0, "num_compromised": 0,
            "count": 120, "srv_count": 120, "serror_rate": 0.55,
            "rerror_rate": 0.45, "same_srv_rate": 0.95, "diff_srv_rate": 0.02,
            "dst_host_count": 3, "dst_host_srv_count": 120,
            "packets_per_sec": 180.0, "bytes_per_packet": 350.0,
        }),
        ("TCP Port Scan", {
            "duration": 0.05, "protocol": "TCP", "service": "ftp",
            "flag": "REJ", "src_bytes": 40, "dst_bytes": 0,
            "land": 0, "wrong_fragments": 0, "urgent": 0, "hot": 0,
            "num_failed_logins": 0, "logged_in": 0, "num_compromised": 0,
            "count": 3, "srv_count": 2, "serror_rate": 0.85,
            "rerror_rate": 0.95, "same_srv_rate": 0.04, "diff_srv_rate": 0.92,
            "dst_host_count": 12, "dst_host_srv_count": 3,
            "packets_per_sec": 280.0, "bytes_per_packet": 40.0,
        }),
        ("Data Exfiltration", {
            "duration": 1800.0, "protocol": "TCP", "service": "ftp",
            "flag": "SF", "src_bytes": 300, "dst_bytes": 524288000,
            "land": 0, "wrong_fragments": 0, "urgent": 0, "hot": 12,
            "num_failed_logins": 0, "logged_in": 1, "num_compromised": 5,
            "count": 8, "srv_count": 5, "serror_rate": 0.02,
            "rerror_rate": 0.01, "same_srv_rate": 0.75, "diff_srv_rate": 0.15,
            "dst_host_count": 2, "dst_host_srv_count": 6,
            "packets_per_sec": 1200.0, "bytes_per_packet": 1480.0,
        }),
    ]

    print(f"\n  Analyzing {len(samples)} sample traffic records...\n")
    print("  " + "-" * 58)

    for name, record in samples:
        print(f"\n  📡 Traffic Record: {name}")
        alert = detector.analyze(record)
        alert.display()
        print("  " + "-" * 58)

    stats = detector.get_stats()
    print(f"\n  SUMMARY: {stats['attack_rate']*100:.0f}% attack rate detected")
    detector.save_alert_log(os.path.join(REPORTS_DIR, "demo_alerts.json"))


def analyze_file():
    """Analyze a CSV file of traffic records."""
    header("Batch File Analysis")

    filepath = get_input("Enter path to CSV file")
    if not os.path.exists(filepath):
        error(f"File not found: {filepath}")
        return

    detector = load_detector()
    if not detector:
        return

    alerts = detector.analyze_batch(filepath)

    # Show critical alerts
    critical = [a for a in alerts if a.severity == "CRITICAL"]
    if critical:
        print(f"\n  🚨 CRITICAL ALERTS ({len(critical)}):")
        for a in critical[:5]:  # Show top 5
            a.display()

    log_path = os.path.join(REPORTS_DIR, "batch_alert_log.json")
    detector.save_alert_log(log_path)


# ══════════════════════════════════════════════════════════════════════════
# STEP 4 — VIEW REPORTS
# ══════════════════════════════════════════════════════════════════════════

def menu_view_reports():
    header("View Reports & Statistics")

    report_file = os.path.join(REPORTS_DIR, "evaluation_report.txt")
    if not os.path.exists(report_file):
        error("No reports found. Please train models first (Option 2).")
        return

    print_menu("Report Options", [
        ("1", "View model evaluation report (text)"),
        ("2", "List all generated chart files"),
        ("3", "View alert log"),
        ("0", "Back"),
    ])

    c = get_input("Choose")

    if c == "1":
        with open(report_file) as f:
            print(f.read())

    elif c == "2":
        print(f"\n  Charts saved in: {REPORTS_DIR}/\n")
        charts = [f for f in os.listdir(REPORTS_DIR) if f.endswith(".png")]
        if charts:
            for chart in sorted(charts):
                print(f"    📊 {chart}")
            info("Open these PNG files to view the charts.")
        else:
            info("No chart files found yet.")

    elif c == "3":
        import json
        log_path = os.path.join(REPORTS_DIR, "demo_alerts.json")
        if os.path.exists(log_path):
            with open(log_path) as f:
                alerts = json.load(f)
            print(f"\n  Alert Log ({len(alerts)} entries):")
            for a in alerts[:10]:
                sev_icon = {"INFO": "✅", "HIGH": "⚠️ ", "CRITICAL": "🚨"}.get(a["severity"], "❓")
                print(f"  {sev_icon} {a['timestamp']} | {a['severity']:<8} | {a['prediction']}")
            if len(alerts) > 10:
                print(f"  ... and {len(alerts)-10} more entries")
        else:
            info("No alert log found. Run a demo analysis first (Option 3).")

    elif c == "0":
        return


# ══════════════════════════════════════════════════════════════════════════
# MAIN MENU
# ══════════════════════════════════════════════════════════════════════════

def main():
    while True:
        clear()
        trained_status = "✅ Trained" if models_trained() else "⚡ Not trained"
        data_path = os.path.join(DATA_DIR, "network_traffic.csv")
        data_status = "✅ Ready" if os.path.exists(data_path) else "⚡ Not generated"

        print(f"""
{'█'*62}
  🛡️  INTRUSION DETECTION SYSTEM — ML POWERED
  Codec Technologies Cybersecurity Internship
{'█'*62}

  Dataset Status : {data_status}
  Model Status   : {trained_status}

  Algorithms: Random Forest | Decision Tree | Logistic Regression
  Detects: DoS | Port Scan | Brute Force | Data Exfiltration
        """)

        print_menu("Main Menu", [
            ("1", "📊  Generate network traffic dataset"),
            ("2", "🤖  Train ML models  (requires dataset)"),
            ("3", "🔍  Analyze traffic  (requires trained models)"),
            ("4", "📈  View reports & charts"),
            ("5", "❓  How this IDS works  (explanation)"),
            ("0", "❌  Exit"),
        ])

        choice = get_input("Choose option")

        if choice == "1":
            menu_generate_dataset()
        elif choice == "2":
            menu_train_models()
        elif choice == "3":
            menu_analyze_traffic()
        elif choice == "4":
            menu_view_reports()
        elif choice == "5":
            show_explanation()
        elif choice == "0":
            print("\n  Goodbye! Stay secure. 🛡️\n")
            sys.exit(0)
        else:
            error("Invalid option.")

        pause()


def show_explanation():
    header("How This IDS Works")
    print("""
  STEP 1 — DATA GENERATION
  The dataset contains labeled network traffic records with
  21 features per connection (duration, bytes, packet rate,
  error rates, login attempts, etc.)

  STEP 2 — PREPROCESSING
  • Categorical features encoded (TCP=2, UDP=1, ICMP=0)
  • All features scaled to same range (StandardScaler)
  • Training data balanced to prevent bias toward "normal"

  STEP 3 — ML TRAINING
  Three classifiers are trained to predict 5 classes:
    normal / dos / port_scan / brute_force / data_exfiltration

  Random Forest works by:
    → Building 100 decision trees on random subsets
    → Each tree votes on the class
    → Majority vote wins (reduces overfitting)

  STEP 4 — DETECTION
  New traffic records are preprocessed identically, then
  passed to the model which outputs:
    → Predicted class (e.g., "brute_force")
    → Confidence score (e.g., 94.3%)
    → Severity level (INFO / HIGH / CRITICAL)
    → Specific recommendations

  KEY METRICS
  • Precision — of all raised alerts, how many were real?
  • Recall    — of all real attacks, how many did we catch?
  • F1-Score  — balanced measure of both
    """)


if __name__ == "__main__":
    main()
