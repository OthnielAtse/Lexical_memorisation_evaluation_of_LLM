import requests
from omegaconf import DictConfig


def fetch_ngram_data_case_insensitive(cfg:DictConfig, word: str):
    def clean_for_ngrams(word: str) -> str:
        import re
        # garder uniquement lettres et espaces
        return re.sub(r"[^a-zA-Z ]+", "", word).lower()
    params = {
        "query": clean_for_ngrams(word),
        "flags": "cr"   # collapse case variants
    }

    API_BASE = cfg.get("freq_api_base_url")
    response = requests.get(API_BASE, params=params)
    response.raise_for_status()
    data = response.json()
    
    ngrams = data.get("ngrams", [])
    if not ngrams:
        print(f"ngram non trouvé : {word}")
        return {
            "word": word,
            "normalized_ngram": None,
            "abs_count": 0,
            "rel_freq": 0.0
        }

    item = ngrams[0]
    return {
        "word": word,
        "normalized_ngram": " ".join(tok["text"] for tok in item["tokens"]),
        "abs_count": item.get("absTotalMatchCount", 0),
        "rel_freq": item.get("relTotalMatchCount", 0)
    }
