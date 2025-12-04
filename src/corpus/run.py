
from omegaconf import DictConfig
import sys


def load_corpus(cfg: DictConfig):
    corpus_name = cfg.get("name", "wordnet")
    getattr(sys.modules[__name__], corpus_name)(cfg)

def wordnet(cfg: DictConfig) -> None:
    from .wordnet import (
        wordnet_all_dataset
    )   
    from utils import CACHE, CORPUS, logger
    fmt = cfg.get("corpus")
    data_file = f"{fmt}_dataset_file" # ex. wordnet_dataset_file
    # root_path = CACHE  if fmt=="wordnet" else CORPUS
    # task_file = root_path 
    logger.info(f"config_file {data_file}")
    dataset = wordnet_all_dataset(cfg.cache_path, data_file, reload=True)
    n_with_examples = 0
    for data in dataset:
        # logger.info(f"{data['synset']}, {data['word']}, {data['lemmas']}")
        if data["examples"]:
            n_with_examples += 1
    logger.info(
        f"total {len(dataset)} samples, {n_with_examples} with examples"
    )