#!/usr/bin/env bash
set -e
cd "$(dirname "$0")"

cat models/rf_part_aa models/rf_part_ab > models/random_forest.pkl

cd backend
exec python -m uvicorn main:app --host 0.0.0.0 --port "${PORT:-8000}"
