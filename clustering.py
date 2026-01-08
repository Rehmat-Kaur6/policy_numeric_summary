"""
Groups similar metric names using hierarchical clustering on string similarity.
Picks most frequent variant as the final name for each cluster.
(debugged and improved using claude)
"""

import json
import os
import numpy as np
from collections import defaultdict
from difflib import SequenceMatcher
from sklearn.cluster import AgglomerativeClustering

metric_occ = defaultdict(lambda: defaultdict(list))

for fname in os.listdir("extractions_bert"):
    if not fname.endswith(".json") or fname == "_statistics.json":
        continue

    with open(f"extractions_bert/{fname}", encoding="utf-8") as f:
        data = json.load(f)

    if not isinstance(data, list):
        continue

    for item in data:
        if not isinstance(item, dict):
            continue

        metric = item.get("metric", "")
        if not metric:
            continue

        metric = " ".join(metric.lower().strip().split())
        year = item.get("time")

        metric_occ[metric][year].append(item.get("value"))

metric_stats = []
for metric, years_dict in metric_occ.items():
    years_present = len(years_dict)
    total_count = sum(len(v) for v in years_dict.values())
    
    if years_present < 2:
        continue
    
    metric_stats.append({
        "metric": metric,
        "years_present": years_present,
        "total_count": total_count
    })

metric_stats.sort(key=lambda x: (x["years_present"], x["total_count"]), reverse=True)

print(f"Found {len(metric_stats)} metrics with 2+ years")

top_metrics = metric_stats[:100]

def string_similarity(a, b):
    return SequenceMatcher(None, a, b).ratio()

def distance_matrix(metrics):
    n = len(metrics)
    distance = np.zeros((n, n))
    
    for i in range(n):
        for j in range(n):
            if i == j:
                distance[i][j] = 0.0
            else:
                similarity = string_similarity(metrics[i]["metric"], metrics[j]["metric"])
                distance[i][j] = 1.0 - similarity
    
    return distance

print("Computing distance matrix...")
distance_matrix = distance_matrix(top_metrics)

print("Clustering metrics...")
clustering = AgglomerativeClustering(
    n_clusters=None,
    distance_threshold=0.3,
    metric="precomputed",
    linkage="average"
)

labels = clustering.fit_predict(distance_matrix)

print(f"Found {len(set(labels))} clusters")

clusters = defaultdict(list)
for idx, label in enumerate(labels):
    clusters[label].append(top_metrics[idx])

final_metrics = []

for members in clusters.values():
    final = max(members, key=lambda x: x["total_count"])["metric"]
    
    final_metrics.append({
        "final": final,
        "variants": sorted({m["metric"] for m in members}),
        "years_present": max(m["years_present"] for m in members),
        "total_count": sum(m["total_count"] for m in members),
        "cluster_size": len(members)
    })

final_metrics.sort(key=lambda x: (x["years_present"], x["total_count"]), reverse=True)

with open("final_metrics.json", "w", encoding="utf-8") as f:
    json.dump(final_metrics[:25], f, indent=2, ensure_ascii=False)

print(f"Created {len(final_metrics)} final metrics")

for i, cm in enumerate(final_metrics[:20], 1):
    print(f"{i:2d}. {cm['final']:40s} | {cm['cluster_size']:2d} variants | {cm['years_present']:2d} years")
    if cm["cluster_size"] > 1:
        print(f"    Variants: {', '.join(cm['variants'][:3])}")

print("\nSaved top 25")