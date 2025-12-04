from omegaconf import DictConfig
from utils.ollama_model import OllamaModel
from strictjson import parse_yaml


def load_model(model_name : str, base_url: str) -> OllamaModel:
    model = OllamaModel(base_url=base_url, model_name=model_name)
    return model

    
def get_llm_response(cfg , system_prompt: str, user_prompt: str, output_format: dict) -> str :
    
    model_n = cfg.get('model_name')
    model_name = cfg.get(model_n).name # à gérer
    base_url = cfg.base_url

    def llm(system_prompt: str, user_prompt: str, **kwargs):
        model = load_model(model_name, base_url)
        prompt = system_prompt + '\n' + user_prompt
        gen = model.generate(prompt)
        return gen
    
    res = parse_yaml(system_prompt = system_prompt,
                user_prompt = user_prompt, 
                output_format= output_format,
                llm = llm,
                debug = False) 
    
    res = {'gen' : str(llm(system_prompt, user_prompt)).strip()} if not res else res
    

    return res['gen'] 