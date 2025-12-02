import json
import requests
from typing import Optional

class OllamaModel:
    def __init__(self, base_url: str, model_name: str):
        self.base_url = base_url.rstrip("/")
        self.model_name = model_name

    def generate(self, prompt: str, max_new_tokens: Optional[int] = None) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
        }
        if max_new_tokens:
            payload["options"] = {"num_predict": max_new_tokens}

        response = requests.post(f"{self.base_url}/api/generate", json=payload)
        response.raise_for_status()

        
        full_text = ""
        for line in response.text.splitlines():
            data = line.strip()
            if not data:
                continue
            item = json.loads(data)
            if "response" in item:
                full_text += item["response"]

        return full_text

