import sys
from pathlib import Path
import fire
from omegaconf import DictConfig
from . import run_experiment, merge_config
from utils import CONFIG_FILE_PATH, CONFIG_FILE_NAME


def corpus(cfg: DictConfig) -> None:
    from .corpus.run import load_corpus
    load_corpus(cfg)


def reverse_dictonnary(cfg: DictConfig):
    from .reverse_dict.run import run_reverse_dictionnary
    run_reverse_dictionnary(cfg)

# def analogy(cfg: DictConfig):
#     from .analogy.run import run_reverse_analogy
#     run_reverse_analogy(cfg)

def start(cfg: DictConfig):
    # cfg = merge_config(str(Path(__file__).parent), "config.yaml", cfg)
    getattr(sys.modules[__name__], cfg.command)(cfg)


def main(command: str, config_path: str = None, config_file: str = None, **kwargs) -> None:
    run_experiment(
        command=command,
        config_path=config_path if config_path else CONFIG_FILE_PATH,
        config_file=config_file if config_file else CONFIG_FILE_NAME,
        callback=start,
        **kwargs
    )


if __name__ == "__main__":
    fire.Fire(main)