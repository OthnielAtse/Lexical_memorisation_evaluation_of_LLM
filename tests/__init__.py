
import requests
import json
import re
from typing import List, Dict


API_BATCH = "https://api.ngrams.dev/eng/batch"


def chunk_list(lst: List[str], size: int):
    """Découpe une liste en sous-listes de taille `size`."""
    for i in range(0, len(lst), size):
        yield lst[i:i + size]


def fetch_ngrams_batch_safe(words_json_path: str, batch_size: int = 150) -> List[Dict]:
    def clean(word: str) -> str | None:
        word = re.sub(r"[^a-zA-Z\- ]+", "", word).lower().strip()
        return word if word else None

    with open(words_json_path, "r", encoding="utf-8") as f:
        payload = json.load(f)

    word_tirets = []
    # Nettoyage + filtrage
    for w in payload["queries"]:
      if "-" in w:
        word_tirets.append(w)
        payload["queries"].remove(w)

    payload["queries"] = set(word for word in payload["queries"])
    payload["queries"] = list(payload["queries"])
    
    results = []

    for batch_idx, batch in enumerate(chunk_list(payload["queries"], batch_size), start=1):
        payload = {
            "flags": "cr",
            "queries": batch
        }

        try:
            r = requests.post(API_BATCH, json=payload, timeout=30)
            r.raise_for_status()
        except requests.HTTPError as e:
            print(f"Batch {batch_idx} failed ({len(batch)} queries): {e}")
            continue

        data = r.json()

        print(f"Batch {batch_idx}")

        for item in data.get("results", []):
            query = item.get("query")

            ngrams = item.get("ngrams", [])
            if not ngrams:
                results.append({
                    "word": query,
                    "normalized_ngram": None,
                    "abs_count": 0,
                    "rel_freq": 0.0,
                    "error": None
                })
                continue

            top = ngrams[0]
            results.append({
                "word": query,
                "normalized_ngram": " ".join(t["text"] for t in top["tokens"]),
                "abs_count": top.get("absTotalMatchCount", 0),
                "rel_freq": top.get("relTotalMatchCount", 0.0),
                "error": None
            })

    return results


rows = fetch_ngrams_batch_safe(
    "/content/words.json",
    100
)

with open("/content/wordnet_dataset_all__.json", "r", encoding="utf-8") as f:
        wordnet_dataset_all = json.load(f)
        
freq_map = {}
for item in rows:
    word = item.get('word')
    if word:
        freq_map[word] = {'abs_count': item.get('abs_count', 0), 'rel_freq': item.get('rel_freq', 0.0)}

for entry in wordnet_dataset_all:
    word = entry.get('word')
    if word and word in freq_map:
        entry['abs_count'] = freq_map[word]['abs_count']
        entry['rel_freq'] = freq_map[word]['rel_freq']
    else:
        # Set default values if the word is not found in freq_map or 'word' key is missing
        entry['abs_count'] = 0
        entry['rel_freq'] = 0.0