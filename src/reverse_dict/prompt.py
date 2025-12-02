from typing import List, Dict, Tuple

from omegaconf import DictConfig


def get_support_template(cfg: DictConfig) -> str:
    task = cfg.revdict.task
    if task == "d2w":
        support_template = cfg.d2w_s_template
    elif task == "eqanlgy":
        support_template = cfg.eqanlgy_s_template
    else:
        raise ValueError(f"Task {task} not recognized.")
    return support_template


def get_query_template(cfg: DictConfig) -> str:
    task = cfg.revdict.task
    if task == "d2w":
        query_template = cfg.d2w_q_template
    elif task == "eqanlgy":
        query_template = cfg.eqanlgy_q_template
    else:
        raise ValueError(f"Task {task} not recognized.")
    return query_template


def get_desc_tag(cfg: DictConfig) -> str:
    task = cfg.get("task", "d2w")
    if task == "d2w":
        desc_tag = cfg.t_nl_desc
    else:
        desc_tag = None
        
    return desc_tag


def fill_in_template(cfg: DictConfig, data: Dict, template: str) -> str:  # noqa
    word = data["word"]
    description = data["description"]
    result = template.replace("$word", word)
    result = result.replace("$description", description)
    return result


def prepare_support_prompt(cfg: DictConfig, support_dataset: List) -> str:
    template = get_support_template(cfg)
    prompt = ''
    for data in support_dataset:
        demo = fill_in_template(cfg, data, template)
        prompt = f"{prompt}\n{demo}" if prompt else f"{demo}"
    return prompt


def prepare_one_prompt(cfg: DictConfig, support_prompt: str, query_data: Dict) -> Tuple[str, str]:
    template = get_query_template(cfg)
    q_prompt = fill_in_template(cfg, query_data, template)
    prompt = f"{support_prompt}\n{q_prompt}" if support_prompt else q_prompt
    return prompt