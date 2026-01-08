"""
Loads raw news articles from CSVs, splits text into sentences using spaCy, saves as JSON files.
"""

import pandas as pd
import json
import os
import spacy

nlp = spacy.load("en_core_web_sm")
os.makedirs("articles_sentences", exist_ok=True)

b_files = ["Parsed_data_2019.csv", "Parsed_data_2020.csv", "Parsed_data_2021.csv", 
                "Parsed_data_2022.csv", "Parsed_data_2023.csv", "Parsed_data_2024.csv"]
f_files = ["Parsed_data_2022_with_summaries.csv", "Parsed_data_2020_with_summaries.csv", 
                "Parsed_data_2021_with_summaries.csv", "Parsed_data_2023_with_summaries.csv", 
                "Parsed_data_2024_with_summaries.csv"]

all_articles = []

for fname in b_files:
    if not os.path.exists(f"raw_data/{fname}"):
        continue
    df = pd.read_csv(f"raw_data/{fname}")
    for idx, row in df.iterrows():
        all_articles.append({
            "text": row.get("parsed_text", ""),
            "title": row.get("parsed_title", ""),
            "date": row.get("parsed_publish_date", ""),
            "url": row.get("url", ""),
            "source": fname
        })

for fname in f_files:
    if not os.path.exists(f"raw_data/{fname}"):
        continue
    df = pd.read_csv(f"raw_data/{fname}")
    for idx, row in df.iterrows():
        all_articles.append({
            "text": row.get("parsed_text", ""),
            "title": row.get("parsed_title", ""),
            "date": row.get("parsed_publish_date", ""),
            "url": row.get("url", ""),
            "source": fname
        })

for i, article in enumerate(all_articles):
    text = article["text"]
    if not text or pd.isna(text) or len(str(text).strip()) < 100:
        continue
    
    doc = nlp(str(text))
    sentences = [sent.text.strip() for sent in doc.sents if sent.text.strip()]
    
    if len(sentences) < 3:
        continue
    
    data = {
        "url": article["url"],
        "title": article["title"],
        "publish_date": article["date"],
        "source": article["source"],
        "sentences": sentences
    }
    
    with open(f"articles_sentences/article_{i}.json", "w", encoding="utf-8") as f:
        json.dump(data, f, ensure_ascii=False, indent=2)

print(f"Prepared {len(all_articles)} articles for annotation")