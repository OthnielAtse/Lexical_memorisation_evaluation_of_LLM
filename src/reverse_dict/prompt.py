from typing import List, Dict, Tuple

from omegaconf import DictConfig


def get_support_template(cfg: DictConfig) -> str:
    task = cfg.get("task", "d2w")

    if task in ["d2w", "w2w", "nw", "analogy"] :
        s_template     = f"{task}_s_template"
        s_template = cfg.get(s_template)
    else:
        raise ValueError(f"Task {task} not recognized.")
    
    return s_template


def get_templates(cfg: DictConfig) -> Tuple[str, str, str]:
    task = cfg.get("task", "d2w")

    if task in ["d2w", "w2w", "nw", "analogy"]:
        system_prompt  = f"{task}_system_prompt"
        q_template     = f"{task}_q_template"
        desc_template  = f"{task}_desc_template"

        system_prompt  = cfg.get(system_prompt)
        q_template     = cfg.get(q_template)
        desc_template  = cfg.get(desc_template)
        
        output_format = {'gen' : desc_template}

    else:
        raise ValueError(f"Task {task} not recognized.")
    
    

    return system_prompt, q_template, output_format




def fill_in_template(cfg: DictConfig, data: Dict, template: str) -> str:  # noqa
    task = cfg.get('task', 'd2w')
    if task in ["d2w", "w2w", "nw", "analogy"]:
        if task == "d2w" :
            word = data["word"]
            description = data["description"]
            result = template.replace("$word", word)
            result = result.replace("$description", description)
        elif task == "w2w" :
            word_1 = data["word_1"]
            word_2 = data["word_2"]
            answer = data["is_close"]
            result = template.replace("$word_1", word_1)
            result = template.replace("$word_2", word_2)
            result = template.replace("$answer", answer)
        elif task == "nw" :
            word = data["word"]
            answer = data["answer"] 
            result = template.replace("$word", word)
            result = template.replace("$answer", answer)
        elif task == "analogy" :
            pass
    else :
        raise ValueError(f"Task {task} not recognized.")
    return result


def prepare_support_prompt(cfg: DictConfig, support_dataset: List) -> str:
    s_template = get_support_template(cfg)
    prompt = ''
    for data in support_dataset:
        demo = fill_in_template(cfg, data, s_template)
        prompt = f"{prompt}\n{demo}" if prompt else f"{demo}"
    return prompt


def prepare_one_prompt(cfg: DictConfig, support_prompt: str, query_data: Dict) -> Tuple[str, str, str, str]:
    system_prompt, q_template, output_format = get_templates(cfg)
    q_prompt = fill_in_template(cfg, query_data, q_template)
    prompt = f"{support_prompt}\n{q_prompt}" if support_prompt else q_prompt
    return system_prompt, output_format, prompt