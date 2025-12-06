
from omegaconf import DictConfig
import sys

from src.corpus.non_word import get_non_word_data_path


def load_corpus(cfg: DictConfig):
    corpus_name = cfg.get("name", "wordnet")
    getattr(sys.modules[__name__], corpus_name)(cfg)

def wordnet(cfg: DictConfig) -> None:
    from .wordnet import (
        wordnet_all_dataset
    )   
    from utils import logger
    fmt = cfg.get("corpus")
    data_file = f"{fmt}_dataset_file" # ex. wordnet_dataset_file
    # root_path = CACHE  if fmt=="wordnet" else CORPUS
    # task_file = root_path 
    dataset = wordnet_all_dataset(cfg.cache_path, data_file, reload=False)
    n_with_examples = 0
    for data in dataset:
        # logger.info(f"{data['synset']}, {data['word']}, {data['lemmas']}")
        if data["examples"]:
            n_with_examples += 1
    logger.info(
        f"total {len(dataset)} samples, {n_with_examples} with examples"
    )


def non_word(cfg: DictConfig) -> None:
    from .non_word import (
        non_word_all_dataset
    )   
    from utils import logger
    fmt = cfg.get("corpus")
    data_file = f"{fmt}_dataset_file" # ex. wordnet_dataset_file
    # root_path = CACHE  if fmt=="wordnet" else CORPUS
    # task_file = root_path 
    nw_data_path = get_non_word_data_path(fmt)
    dataset = non_word_all_dataset(nw_data_path, data_file)
    logger.info(
        f"total {len(dataset)} samples"
    )