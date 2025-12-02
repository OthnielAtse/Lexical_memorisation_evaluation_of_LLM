
from omegaconf import DictConfig
from utils import logger
import sys


def load_corpus(cfg: DictConfig):
    corpus_name = cfg.get("name", "wordnet")
    getattr(sys.modules[__name__], corpus_name)(cfg)

def wordnet(cfg: DictConfig) -> None:
    from .wordnet import (
        wordnet_all_dataset
    )    

    dataset = wordnet_all_dataset(cfg.cache_path, reload=True)
    n_with_examples = 0
    for data in dataset:
        # logger.info(f"{data['synset']}, {data['word']}, {data['lemmas']}")
        if data["examples"]:
            n_with_examples += 1
    logger.info(
        f"total {len(dataset)} samples, {n_with_examples} with examples"
    )