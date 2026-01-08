"""
Runs trained BERT model on articles to extract policy metrics (fiscal deficit, GDP) and their values.
Filters garbage extractions, matches metrics to values, normalizes Indian units, saves structured JSON.
(created with the help of Claude)
"""

import json
import os
import re
from transformers import AutoTokenizer, AutoModelForTokenClassification
import torch

with open("data/label_map.json") as f:
    label_map = json.load(f)

id2label = {int(k): v for k, v in label_map["id2label"].items()}

tokenizer = AutoTokenizer.from_pretrained("models/bert-ner-final")
model = AutoModelForTokenClassification.from_pretrained("models/bert-ner-final")
model.eval()

os.makedirs("extractions_bert", exist_ok=True)

class PrincipledMetricFilter:
    VERBS = {
        'said', 'says', 'stating', 'stated', 'announced', 'announces',
        'reported', 'reports', 'mentioned', 'mentions', 'told', 'tells',
        'revealed', 'reveals', 'claimed', 'claims', 'noted', 'notes',
        'added', 'adds', 'expected', 'expects', 'increased', 'decreased',
        'grew', 'fell', 'rose', 'dropped', 'reached', 'totaled'
    }
    
    STANDALONE_UNITS = {
        'crore', 'lakh', 'billion', 'million', 'thousand',
        'percent', 'percentage', '%', 'rupees', 'rupee', 'rs', 'inr'
    }
    
    FILLER_WORDS = {
        'the', 'a', 'an', 'of', 'in', 'on', 'at', 'to', 'for', 'with',
        'from', 'by', 'and', 'or', 'but', 'this', 'that', 'these', 'those'
    }
    
    def __init__(self):
        self.FORBIDDEN_SINGLE_WORDS = self.VERBS | self.STANDALONE_UNITS | {
            'year', 'years', 'respectively', 'government', 'ministry', 
            'budget', 'fiscal', 'revised', 'gross', 'rural'
        }
        
        self.stats = {
            'total_attempted': 0,
            'passed': 0,
            'filtered_verb': 0,
            'filtered_unit': 0,
            'filtered_single_word': 0,
            'filtered_no_value': 0,
            'filtered_no_number': 0,
            'filtered_all_filler': 0
        }
    
    def keep(self, metric_text, value_text):
        self.stats['total_attempted'] += 1
        
        if not metric_text or not isinstance(metric_text, str):
            self.stats['filtered_no_value'] += 1
            return False, "Empty metric"
        
        metric_lower = metric_text.lower().strip()
        words = metric_lower.split()
        
        if metric_lower in self.VERBS:
            self.stats['filtered_verb'] += 1
            return False, f"Verb, not metric: '{metric_text}'"
        
        if metric_lower in self.STANDALONE_UNITS:
            self.stats['filtered_unit'] += 1
            return False, f"Standalone unit: '{metric_text}'"
        
        if len(words) == 1 and metric_lower in self.FORBIDDEN_SINGLE_WORDS:
            self.stats['filtered_single_word'] += 1
            return False, f"Forbidden single word: '{metric_text}'"
        
        meaningful_words = [w for w in words if w not in self.FILLER_WORDS]
        if len(meaningful_words) == 0:
            self.stats['filtered_all_filler'] += 1
            return False, f"All filler words: '{metric_text}'"
        
        if not value_text or not isinstance(value_text, str):
            self.stats['filtered_no_value'] += 1
            return False, "Missing value"
        
        if not re.search(r'\d', value_text):
            self.stats['filtered_no_number'] += 1
            return False, f"Value has no numbers: '{value_text}'"
        
        self.stats['passed'] += 1
        return True
    
    def print_stats(self):
        total = self.stats['total_attempted']
        passed = self.stats['passed']
        
       
        print(f"Total extractions attempted: {total}")
        print(f"Passed: {passed} ({100*passed/max(1,total):.1f}%)")
        print(f"\nFiltered:")
        print(f"  Verbs: {self.stats['filtered_verb']}")
        print(f"  Standalone units: {self.stats['filtered_unit']}")
        print(f"  Forbidden single words: {self.stats['filtered_single_word']}")
        print(f"  No value: {self.stats['filtered_no_value']}")
        print(f"  No numbers in value: {self.stats['filtered_no_number']}")
        print(f"  All filler words: {self.stats['filtered_all_filler']}")
        

class IndianNumericNormalizer:
    INDIAN_UNITS = {'crore': 10000000, 'lakh': 100000, 'thousand': 1000}
    
    def normalize_value(self, value_text):
        text = value_text.replace('Rs', '').replace('₹', '').strip()
        num_match = re.search(r'(\d+(?:,\d+)*(?:\.\d+)?)', text)
        if not num_match:
            return None
        
        base_num = float(num_match.group(1).replace(',', ''))
        multiplier = 1
        
        for unit, mult in self.INDIAN_UNITS.items():
            if unit in text.lower():
                multiplier = mult
                break
        
        return {
            "original": value_text,
            "normalized": base_num * multiplier,
            "currency": "INR" if any(s in value_text for s in ['Rs', '₹']) else None
        }

normalizer = IndianNumericNormalizer()
quality_filter = PrincipledMetricFilter()

def extract_year(date_str):
    if not date_str or date_str == "None":
        return None
    match = re.search(r'(19|20)\d{2}', str(date_str))
    return int(match.group()) if match else None

def extract_entities(text):
    tokens = text.split()
    
    inputs = tokenizer(
        tokens,
        is_split_into_words=True,
        return_tensors="pt",
        truncation=True,
        max_length=512
    )
    
    with torch.no_grad():
        outputs = model(**inputs)
    
    predictions = torch.argmax(outputs.logits, dim=2)
    word_ids = inputs.word_ids()
    
    entities = []
    current_entity = None
    
    for idx, (word_id, pred_id) in enumerate(zip(word_ids, predictions[0].tolist())):
        if word_id is None:
            continue
        
        label = id2label[pred_id]
        
        if label.startswith("B-"):
            if current_entity:
                entities.append(current_entity)
            current_entity = {
                "label": label[2:],
                "tokens": [tokens[word_id]],
                "start": word_id
            }
        elif label.startswith("I-") and current_entity and label[2:] == current_entity["label"]:
            if word_id not in [t for t in range(current_entity["start"], current_entity["start"] + len(current_entity["tokens"]))]:
                current_entity["tokens"].append(tokens[word_id])
        else:
            if current_entity:
                entities.append(current_entity)
                current_entity = None
    
    if current_entity:
        entities.append(current_entity)
    
    for ent in entities:
        ent["text"] = " ".join(ent["tokens"])
    
    return entities

def match_entities(metrics, values, times):
    pairs = []
    used_values = set()
    
    for metric in metrics:
        best_value = None
        best_score = -999
        
        for value in values:
            if value["start"] in used_values:
                continue
            
            distance = abs(metric["start"] - value["start"])
            if distance > 15:
                continue
            
            direction_score = 1.0 if value["start"] > metric["start"] else 0.5
            score = direction_score / (distance + 1)
            
            if score > best_score:
                best_score = score
                best_value = value
        
        closest_time = None
        min_time_dist = 999
        for time_ent in times:
            dist = abs(metric["start"] - time_ent["start"])
            if dist < min_time_dist:
                min_time_dist = dist
                closest_time = time_ent
        
        if best_value:
            pairs.append({
                "metric": metric,
                "value": best_value,
                "time": closest_time,
                "confidence": best_score
            })
            used_values.add(best_value["start"])
    
    return pairs

total_extractions = 0
total_filtered = 0
statistics = {"total_files": 0, "by_label": {}}

for fname in sorted(os.listdir("articles_sentences")):
    if not fname.endswith('.json'):
        continue
    
    with open(f"articles_sentences/{fname}", encoding="utf-8") as f:
        data = json.load(f)
    
    year = extract_year(data.get("publish_date"))
    extractions = []
    
    for i in range(0, len(data["sentences"]), 2):
        window = data["sentences"][i:i+3]
        text = " ".join(window)
        
        if len(text) < 50:
            continue
        
        entities = extract_entities(text)
        
        for e in entities:
            statistics["by_label"][e["label"]] = statistics["by_label"].get(e["label"], 0) + 1
        
        metrics = [e for e in entities if e["label"] == "METRIC"]
        values = [e for e in entities if e["label"] == "VALUE"]
        times = [e for e in entities if e["label"] == "TIME"]
        
        pairs = match_entities(metrics, values, times)
        
        for pair in pairs:
            metric_text = pair["metric"]["text"]
            value_text = pair["value"]["text"] if pair["value"] else None
            
            keep, reason = quality_filter.should_keep(metric_text, value_text)
            
            if not keep:
                total_filtered += 1
                continue
            
            extraction_year = year
            if pair["time"]:
                time_match = re.search(r'(19|20)\d{2}', pair["time"]["text"])
                if time_match:
                    extraction_year = int(time_match.group())
            
            normalized_value = None
            if pair["value"]:
                normalized_value = normalizer.normalize_value(pair["value"]["text"])
            
            extraction = {
                "metric": metric_text,
                "value": value_text,
                "value_normalized": normalized_value,
                "time": extraction_year,
                "confidence": round(pair["confidence"], 3),
                "sentence": text[:300]
            }
            
            extractions.append(extraction)
    
    if extractions:
        with open(f"extractions_bert/{fname}", "w", encoding="utf-8") as out:
            json.dump(extractions, out, ensure_ascii=False, indent=2)
        
        total_extractions += len(extractions)
        statistics["total_files"] += 1

with open("extractions_bert/_statistics.json", "w") as f:
    json.dump(statistics, f, indent=2)


print(f"Total files processed: {statistics['total_files']}")
print(f"Total extractions: {total_extractions}")
print(f"Total filtered out: {total_filtered}")
print(f" BERT extracted: {statistics['by_label']}")

quality_filter.print_stats()