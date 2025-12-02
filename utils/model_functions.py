from omegaconf import DictConfig
from utils.ollama_model import OllamaModel

def load_model(model_name : str, base_url: str) -> OllamaModel:
    model = OllamaModel(base_url=base_url, model_name=model_name)
    return model
