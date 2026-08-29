#!/usr/bin/env bash
# Downloads the Kaggle "Credit Card Fraud Detection" dataset into data/raw/.
#
# Prerequisites:
#   pip install kaggle
#   Place your Kaggle API token at ~/.kaggle/kaggle.json
#   (Kaggle account -> Settings -> API -> Create New Token)
set -euo pipefail

DEST_DIR="data/raw"
mkdir -p "$DEST_DIR"

echo "Downloading mlg-ulb/creditcardfraud from Kaggle..."
kaggle datasets download -d mlg-ulb/creditcardfraud -p "$DEST_DIR" --unzip

echo "Done. Dataset saved to $DEST_DIR/creditcard.csv"
echo "Next: python src/data_processing.py"
