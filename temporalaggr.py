"""
Aggregates extracted metrics by year, normalizes Indian units (crore to numbers).
Takes most frequently reported value when multiple sources disagree. (code for this section created with the help of claude )
"""

import json
import os
import re
from collections import Counter, defaultdict

with open("final_metrics.json", encoding="utf-8") as f: 
    final_metrics = json.load(f)

variant_to_final = {}
for cm in final_metrics:
    for variant in cm["variants"]:
        variant_to_final[variant] = cm["final"]

UNIT_MULTIPLIERS = {
    'crore': 10000000,
    'lakh': 100000,
    'billion': 1000000000,
    'million': 1000000,
    'thousand': 1000,
}

def parse_and_normalize(value_str):
    if not value_str:
        return None, None
    
    text = str(value_str).lower().replace(',', '').replace('₹', '').replace('rs', '').strip()
    
    match = re.search(r'([\d.]+)\s*(crore|lakh|billion|million|thousand|percent|%)?', text)
    if not match:
        return None, None
    
    try:
        value = float(match.group(1))
        unit = match.group(2)
        
        normalized = value
        if unit in UNIT_MULTIPLIERS:
            normalized *= UNIT_MULTIPLIERS[unit]
        
        return value, normalized
    except ValueError:
        return None, None

metric_year_data = defaultdict(lambda: defaultdict(list))

for fname in os.listdir("extractions_bert"):
    if not fname.endswith('.json') or fname == "_statistics.json":
        continue
    
    with open(f"extractions_bert/{fname}", encoding="utf-8") as f:
        data = json.load(f)
    
    if not isinstance(data, list):
        continue
    
    for item in data:
        if not isinstance(item, dict):
            continue
        
        metric = item.get("metric", "").lower().strip()
        if metric not in variant_to_final:
            continue
        
        final = variant_to_final[metric]
        year = item.get("time")
        value_str = item.get("value")
        
        if not year:
            continue
        
        value, normalized = parse_and_normalize(value_str)
        if normalized is None:
            continue
        
        metric_year_data[final][year].append({
            "value": value,
            "normalized": normalized,
            "original": value_str,
            "sentence": item.get("sentence", "")
        })

time_series = []

for final, years_dict in metric_year_data.items():
    if len(years_dict) < 2:
        continue
    
    series = []
    
    for year in sorted(years_dict.keys()):
        values = years_dict[year]
        
        normalized_vals = [v["normalized"] for v in values]
        most_common_normalized = Counter(normalized_vals).most_common(1)[0][0]
        
        matching = [v for v in values if v["normalized"] == most_common_normalized][0]
        
        series.append({
            "year": int(year),
            "value": round(matching["value"], 2),
            "source_count": len(values),
            "sample": matching["sentence"][:200]
        })
    
    time_series.append({
        "metric": final,
        "data_points": len(series),
        "years": [series[0]["year"], series[-1]["year"]],
        "time_series": series
    })

time_series.sort(key=lambda x: (x["data_points"], len(x["time_series"])), reverse=True)

with open("time_series.json", "w", encoding="utf-8") as f:
    json.dump(time_series[:15], f, ensure_ascii=False, indent=2)

print(f"Built {len(time_series)} time series")

for ts in time_series[:10]:
    values = [p["value"] for p in ts["time_series"]]
    years = ts["years"]
    print(f"  {ts['metric']:40s} | {ts['data_points']} points | {years[0]}-{years[1]} | range {min(values):.0f}-{max(values):.0f}")