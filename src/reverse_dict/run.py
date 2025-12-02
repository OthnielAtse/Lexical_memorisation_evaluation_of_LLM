import sys
from omegaconf import DictConfig


def run_reverse_dictionnary(cfg: DictConfig) -> None:
    lab_name = cfg.get("lab", "inference")
    getattr(sys.modules[__name__], lab_name)(cfg)


def inference(cfg: DictConfig) -> None:
    from .reverse_dict_inference import (
         run_gen_reverse_dict
    )
    from .eval_metrics import (
        show_accuracy_results
    )
    func = cfg.get("func", "match_results")
    if func == "init_inference":
        run_gen_reverse_dict(cfg)
    elif func == "match_results":
        show_accuracy_results(cfg)
    else:
        raise ValueError(f"Functionality {func} not supported")