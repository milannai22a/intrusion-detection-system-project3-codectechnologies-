"""
Network Traffic Dataset Generator
===================================
Generates a realistic simulated network traffic dataset with:
  - Normal traffic patterns
  - Various attack types: DoS, Port Scan, Brute Force, Data Exfiltration

Features generated match real-world IDS datasets like KDD Cup / CICIDS.
"""

import numpy as np
import pandas as pd
from datetime import datetime, timedelta
import random

np.random.seed(42)
random.seed(42)

# ── Traffic Feature Definitions ────────────────────────────────────────────

PROTOCOLS  = ["TCP", "UDP", "ICMP"]
SERVICES   = ["http", "ftp", "ssh", "dns", "smtp", "https", "telnet"]
FLAGS      = ["SF", "S0", "REJ", "RSTO", "SH", "S1", "S2", "S3", "OTH"]

ATTACK_TYPES = {
    "normal":            0,
    "dos":               1,   # Denial of Service
    "port_scan":         2,   # Reconnaissance
    "brute_force":       3,   # Credential attack
    "data_exfiltration": 4,   # Data theft
}


def generate_normal_traffic(n: int) -> pd.DataFrame:
    """Generate realistic normal network traffic records."""
    records = []
    for _ in range(n):
        records.append({
            "duration":          np.random.exponential(5),
            "protocol":          np.random.choice(PROTOCOLS, p=[0.6, 0.3, 0.1]),
            "service":           np.random.choice(SERVICES, p=[0.4, 0.1, 0.1, 0.2, 0.05, 0.1, 0.05]),
            "flag":              np.random.choice(FLAGS, p=[0.75, 0.05, 0.05, 0.05, 0.02, 0.03, 0.02, 0.02, 0.01]),
            "src_bytes":         int(np.random.lognormal(7, 1.5)),
            "dst_bytes":         int(np.random.lognormal(8, 1.5)),
            "land":              0,
            "wrong_fragments":   np.random.choice([0, 1, 2], p=[0.97, 0.02, 0.01]),
            "urgent":            0,
            "hot":               int(np.random.poisson(1)),
            "num_failed_logins": 0,
            "logged_in":         np.random.choice([0, 1], p=[0.3, 0.7]),
            "num_compromised":   0,
            "count":             int(np.random.uniform(1, 50)),
            "srv_count":         int(np.random.uniform(1, 30)),
            "serror_rate":       np.random.uniform(0, 0.05),
            "rerror_rate":       np.random.uniform(0, 0.05),
            "same_srv_rate":     np.random.uniform(0.7, 1.0),
            "diff_srv_rate":     np.random.uniform(0, 0.1),
            "dst_host_count":    int(np.random.uniform(1, 255)),
            "dst_host_srv_count":int(np.random.uniform(1, 100)),
            "packets_per_sec":   np.random.uniform(1, 100),
            "bytes_per_packet":  np.random.uniform(64, 1500),
            "label":             "normal",
            "attack_type":       ATTACK_TYPES["normal"],
        })
    return pd.DataFrame(records)


def generate_dos_attack(n: int) -> pd.DataFrame:
    """
    DoS (Denial of Service) Attack Traffic.
    Characteristics: very high packet rate, small packets, many connections,
    high error rates, same destination, short duration.
    """
    records = []
    for _ in range(n):
        records.append({
            "duration":          np.random.exponential(0.5),       # Short connections
            "protocol":          np.random.choice(PROTOCOLS, p=[0.5, 0.1, 0.4]),  # ICMP flood
            "service":           np.random.choice(SERVICES, p=[0.5, 0.1, 0.05, 0.2, 0.05, 0.05, 0.05]),
            "flag":              np.random.choice(FLAGS, p=[0.1, 0.6, 0.15, 0.05, 0.02, 0.03, 0.02, 0.02, 0.01]),
            "src_bytes":         int(np.random.uniform(0, 100)),    # Very small packets
            "dst_bytes":         int(np.random.uniform(0, 50)),
            "land":              np.random.choice([0, 1], p=[0.9, 0.1]),
            "wrong_fragments":   int(np.random.uniform(0, 3)),
            "urgent":            np.random.choice([0, 1], p=[0.8, 0.2]),
            "hot":               0,
            "num_failed_logins": 0,
            "logged_in":         0,
            "num_compromised":   0,
            "count":             int(np.random.uniform(400, 512)),  # Very high connection count
            "srv_count":         int(np.random.uniform(400, 512)),
            "serror_rate":       np.random.uniform(0.7, 1.0),       # High error rate
            "rerror_rate":       np.random.uniform(0.6, 1.0),
            "same_srv_rate":     np.random.uniform(0.9, 1.0),       # Flood to same service
            "diff_srv_rate":     np.random.uniform(0, 0.05),
            "dst_host_count":    int(np.random.uniform(200, 255)),
            "dst_host_srv_count":int(np.random.uniform(200, 255)),
            "packets_per_sec":   np.random.uniform(5000, 50000),    # Very high packet rate
            "bytes_per_packet":  np.random.uniform(20, 64),
            "label":             "dos",
            "attack_type":       ATTACK_TYPES["dos"],
        })
    return pd.DataFrame(records)


def generate_port_scan(n: int) -> pd.DataFrame:
    """
    Port Scan / Reconnaissance Traffic.
    Characteristics: many different destination ports, low bytes,
    many rejected connections, sequential or random ports.
    """
    records = []
    for _ in range(n):
        records.append({
            "duration":          np.random.uniform(0, 1),
            "protocol":          "TCP",
            "service":           np.random.choice(SERVICES),        # Trying many services
            "flag":              np.random.choice(FLAGS, p=[0.05, 0.3, 0.5, 0.05, 0.02, 0.03, 0.02, 0.02, 0.01]),
            "src_bytes":         int(np.random.uniform(0, 50)),      # Tiny packets (SYN only)
            "dst_bytes":         0,
            "land":              0,
            "wrong_fragments":   0,
            "urgent":            0,
            "hot":               0,
            "num_failed_logins": 0,
            "logged_in":         0,
            "num_compromised":   0,
            "count":             int(np.random.uniform(1, 10)),
            "srv_count":         int(np.random.uniform(1, 5)),
            "serror_rate":       np.random.uniform(0.6, 1.0),
            "rerror_rate":       np.random.uniform(0.8, 1.0),       # High rejection rate
            "same_srv_rate":     np.random.uniform(0, 0.1),         # Different services each time
            "diff_srv_rate":     np.random.uniform(0.8, 1.0),       # Very different services
            "dst_host_count":    int(np.random.uniform(1, 30)),
            "dst_host_srv_count":int(np.random.uniform(1, 10)),
            "packets_per_sec":   np.random.uniform(10, 500),
            "bytes_per_packet":  np.random.uniform(20, 60),
            "label":             "port_scan",
            "attack_type":       ATTACK_TYPES["port_scan"],
        })
    return pd.DataFrame(records)


def generate_brute_force(n: int) -> pd.DataFrame:
    """
    Brute Force / Credential Attack Traffic.
    Characteristics: repeated login attempts, many failed logins,
    SSH/FTP/Telnet service, persistent connections.
    """
    records = []
    for _ in range(n):
        records.append({
            "duration":          np.random.uniform(10, 60),         # Longer sessions
            "protocol":          "TCP",
            "service":           np.random.choice(["ssh", "ftp", "telnet"], p=[0.6, 0.3, 0.1]),
            "flag":              np.random.choice(["SF", "S1", "S2"], p=[0.6, 0.3, 0.1]),
            "src_bytes":         int(np.random.uniform(200, 1000)),
            "dst_bytes":         int(np.random.uniform(100, 500)),
            "land":              0,
            "wrong_fragments":   0,
            "urgent":            0,
            "hot":               int(np.random.uniform(1, 5)),
            "num_failed_logins": int(np.random.uniform(3, 20)),     # KEY indicator
            "logged_in":         0,                                  # Never succeeds
            "num_compromised":   0,
            "count":             int(np.random.uniform(50, 200)),   # Many attempts
            "srv_count":         int(np.random.uniform(50, 200)),
            "serror_rate":       np.random.uniform(0.3, 0.8),
            "rerror_rate":       np.random.uniform(0.2, 0.6),
            "same_srv_rate":     np.random.uniform(0.8, 1.0),       # Same service repeated
            "diff_srv_rate":     np.random.uniform(0, 0.1),
            "dst_host_count":    int(np.random.uniform(1, 10)),
            "dst_host_srv_count":int(np.random.uniform(50, 200)),
            "packets_per_sec":   np.random.uniform(50, 500),
            "bytes_per_packet":  np.random.uniform(100, 800),
            "label":             "brute_force",
            "attack_type":       ATTACK_TYPES["brute_force"],
        })
    return pd.DataFrame(records)


def generate_data_exfiltration(n: int) -> pd.DataFrame:
    """
    Data Exfiltration Traffic.
    Characteristics: large outbound data, unusual hours, uncommon ports,
    long sessions, high destination bytes.
    """
    records = []
    for _ in range(n):
        records.append({
            "duration":          np.random.uniform(60, 3600),       # Long sessions
            "protocol":          np.random.choice(["TCP", "UDP"], p=[0.7, 0.3]),
            "service":           np.random.choice(["ftp", "http", "https", "smtp"], p=[0.3, 0.3, 0.2, 0.2]),
            "flag":              "SF",
            "src_bytes":         int(np.random.uniform(100, 500)),
            "dst_bytes":         int(np.random.lognormal(12, 1)),   # HUGE outbound data
            "land":              0,
            "wrong_fragments":   0,
            "urgent":            0,
            "hot":               int(np.random.uniform(5, 20)),
            "num_failed_logins": 0,
            "logged_in":         1,                                  # Already authenticated
            "num_compromised":   int(np.random.uniform(1, 10)),
            "count":             int(np.random.uniform(1, 20)),
            "srv_count":         int(np.random.uniform(1, 10)),
            "serror_rate":       np.random.uniform(0, 0.1),
            "rerror_rate":       np.random.uniform(0, 0.1),
            "same_srv_rate":     np.random.uniform(0.5, 1.0),
            "diff_srv_rate":     np.random.uniform(0, 0.3),
            "dst_host_count":    int(np.random.uniform(1, 5)),       # Few destinations
            "dst_host_srv_count":int(np.random.uniform(1, 10)),
            "packets_per_sec":   np.random.uniform(100, 2000),
            "bytes_per_packet":  np.random.uniform(1000, 1500),     # Max size packets
            "label":             "data_exfiltration",
            "attack_type":       ATTACK_TYPES["data_exfiltration"],
        })
    return pd.DataFrame(records)


def generate_dataset(output_path: str = "../data/network_traffic.csv",
                     n_normal: int = 3000,
                     n_dos: int = 800,
                     n_scan: int = 600,
                     n_brute: int = 400,
                     n_exfil: int = 200) -> pd.DataFrame:
    """
    Generate complete labeled network traffic dataset.

    Args:
        output_path: Where to save the CSV
        n_normal: Number of normal traffic records
        n_dos: Number of DoS attack records
        n_scan: Number of port scan records
        n_brute: Number of brute force records
        n_exfil: Number of data exfiltration records

    Returns:
        Combined DataFrame
    """
    print("[Dataset] Generating traffic records...")
    print(f"  Normal:            {n_normal:,} records")
    print(f"  DoS attacks:       {n_dos:,} records")
    print(f"  Port scans:        {n_scan:,} records")
    print(f"  Brute force:       {n_brute:,} records")
    print(f"  Data exfiltration: {n_exfil:,} records")

    df = pd.concat([
        generate_normal_traffic(n_normal),
        generate_dos_attack(n_dos),
        generate_port_scan(n_scan),
        generate_brute_force(n_brute),
        generate_data_exfiltration(n_exfil),
    ], ignore_index=True)

    # Shuffle
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Add timestamps
    base_time = datetime(2024, 1, 1, 0, 0, 0)
    df["timestamp"] = [
        (base_time + timedelta(seconds=i * 0.5)).strftime("%Y-%m-%d %H:%M:%S")
        for i in range(len(df))
    ]

    total = len(df)
    attack_count = (df["label"] != "normal").sum()
    print(f"\n[Dataset] Total: {total:,} records | "
          f"Normal: {total - attack_count:,} | Attack: {attack_count:,}")

    df.to_csv(output_path, index=False)
    print(f"[Dataset] Saved to: {output_path}")
    return df


if __name__ == "__main__":
    generate_dataset()
