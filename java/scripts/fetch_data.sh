#!/usr/bin/env bash
#
# Download the real IBM Telco Customer Churn dataset (7,043 customers) and clean
# the ~11 blank TotalCharges values (these are tenure-0 customers) so every row
# parses cleanly. This replaces the synthetic sample the app generates by default.
#
# Usage — run from the telco-churn/java directory:
#     bash scripts/fetch_data.sh
#
# Then retrain so all three models learn on the real data:
#     rm -f models/churn_model.ser && mvn -q clean compile exec:java
#
set -euo pipefail

OUT="data/WA_Fn-UseC_-Telco-Customer-Churn.csv"
PRIMARY="https://raw.githubusercontent.com/treselle-systems/customer_churn_analysis/master/WA_Fn-UseC_-Telco-Customer-Churn.csv"
FALLBACK="https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/Telco-Customer-Churn.csv"

mkdir -p data
echo "Downloading the real Telco dataset…"
curl -fsSL "$PRIMARY" -o "$OUT.raw" || curl -fsSL "$FALLBACK" -o "$OUT.raw"

# Impute blank TotalCharges (column 20) -> 0; leave every other field untouched.
# (The dataset has no commas inside fields, so a plain comma split is safe.)
awk 'BEGIN{FS=OFS=","}
     NR==1 {print; next}
     {gsub(/^[ \t]+|[ \t]+$/,"",$20); if ($20=="") $20="0"; print}' "$OUT.raw" > "$OUT"
rm -f "$OUT.raw"

rows=$(($(wc -l < "$OUT") - 1))
echo "Wrote $OUT  ($rows customers)."
if [ "$rows" -lt 7000 ]; then
  echo "WARNING: expected ~7043 rows — the download may be incomplete." >&2
fi
echo
echo "Next: retrain on the real data ->"
echo "    rm -f models/churn_model.ser && mvn -q clean compile exec:java"
