#!/usr/bin/env bash
#
# Download the Bank Customer Churn dataset (Churn_Modelling.csv, ~10,000 customers)
# used by BankChurnDemo to show the modelling pipeline generalises beyond Telco.
# Tries a few public mirrors and validates the header before keeping the file.
#
# Usage — run from the telco-churn/java directory:
#     bash scripts/fetch_bank_data.sh
# Then:
#     mvn -q clean package
#     java -cp target/telco-churn-java.jar com.example.churn.bank.BankChurnDemo
#
set -uo pipefail

OUT="data/Churn_Modelling.csv"
mkdir -p data

MIRRORS=(
  "https://raw.githubusercontent.com/krishnaik06/Churn-Modelling/master/Churn_Modelling.csv"
  "https://raw.githubusercontent.com/sharmaroshan/Churn-Modelling-Dataset/master/Churn_Modelling.csv"
  "https://raw.githubusercontent.com/albayraktaroglu/Datasets/master/Churn_Modelling.csv"
)

for url in "${MIRRORS[@]}"; do
  echo "Trying $url"
  if curl -fsSL "$url" -o "$OUT.tmp" 2>/dev/null && head -1 "$OUT.tmp" | grep -q "Exited"; then
    mv "$OUT.tmp" "$OUT"
    rows=$(($(wc -l < "$OUT") - 1))
    echo "Saved $OUT ($rows customers)."
    exit 0
  fi
  rm -f "$OUT.tmp"
done

echo ""
echo "Could not download automatically. Grab 'Churn_Modelling.csv' from Kaggle"
echo "(search: \"Bank Customer Churn\" / \"Churn Modelling\"), then save it to:"
echo "    telco-churn/java/$OUT"
exit 1
