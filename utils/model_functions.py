from omegaconf import DictConfig
from utils.ollama_model import OllamaModel
from strictjson import parse_yaml


def load_model(model_name : str, base_url: str) -> OllamaModel:
    model = OllamaModel(base_url=base_url, model_name=model_name)
    return model

    
def get_llm_response(cfg , system_prompt: str, user_prompt: str) -> str :

    model_name = cfg.get('model').name
    base_url = cfg.base_url

    def llm(system_prompt: str, user_prompt: str, **kwargs):
        model = load_model(model_name, base_url)
        prompt = system_prompt + '\n' + user_prompt
        gen = model.generate(prompt)
        return gen
    
    task = cfg.get('task', 'w2d')
    desc = f"{task}_desc_template"

    res = parse_yaml(system_prompt = system_prompt,
                user_prompt = user_prompt, 
                output_format={"lexeme": desc},
                llm = llm,
                debug = False) 
    
    res = {'lexeme' : str(llm(system_prompt, user_prompt))} if not res else res

    return res['lexeme']