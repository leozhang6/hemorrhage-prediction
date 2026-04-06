#!/usr/bin/env python3
import pandas as pd
from pathlib import Path

# Check what's in the data files
icu_dir = Path("data/icu")
hosp_dir = Path("data/hosp")

print("="*60)
print("DATETIMEEVENTS.CSV columns and sample")
print("="*60)
dt_events = pd.read_csv(icu_dir / "datetimeevents.csv")
print(f"Shape: {dt_events.shape}")
print(f"Columns: {dt_events.columns.tolist()}")
print(f"\nFirst row:")
for col in dt_events.columns:
    print(f"  {col}: {dt_events.iloc[0][col]}")

print("\n" + "="*60)
print("Sample itemids in datetimeevents")
print("="*60)
unique_itemids = sorted(dt_events['itemid'].unique())
print(f"Total unique itemids: {len(unique_itemids)}")
print(f"Itemid range: {min(unique_itemids)} to {max(unique_itemids)}")
print(f"First 30 itemids: {unique_itemids[:30]}")

# Check if our target itemids exist
target_itemids = [51, 442, 455, 6701, 211, 220045, 676, 677, 223761, 223762, 646, 220277]
print(f"\nChecking for vital sign itemids...")
for itemid in target_itemids[:5]:
    count = len(dt_events[dt_events['itemid'] == itemid])
    print(f"  Itemid {itemid}: {count} events")

print("\n" + "="*60)
print("ICUSTAYS check")
print("="*60)
icustays = pd.read_csv(icu_dir / "icustays.csv")
print(f"Number of stays: {len(icustays)}")
print(f"Sample stay_id: {icustays['stay_id'].iloc[0]}")

sample_stay_id = icustays['stay_id'].iloc[0]
matching = dt_events[dt_events['stay_id'] == sample_stay_id]
print(f"Events in datetimeevents for stay {sample_stay_id}: {len(matching)}")
if len(matching) > 0:
    print(f"Sample itemids for this stay: {matching['itemid'].unique()[:10]}")
