from pathlib import Path
from typing import Dict, List
from omegaconf import DictConfig
import requests

from src.corpus.non_word import non_word_all_dataset
from src.corpus.word_2_word import word_2_word_all_dataset
from src.corpus.wordnet import wordnet_all_dataset
from utils import CACHE, CORPUS





def all_things_dataset(cfg: DictConfig, fmt: str = "wordnet") -> List[Dict]:
    """
    To retrieve data . `wordnet`, `analogy`  .
    """

    data_file = f"{fmt}_dataset_file" # ex. wordnet_dataset_file
    root_path = CACHE  if fmt=="wordnet" else CORPUS
    task_file = root_path 
    if fmt == "wordnet" :
        datasets = wordnet_all_dataset(str(task_file), data_file, reload=False)
    elif fmt == "non_word" :
        datasets = non_word_all_dataset(str(task_file), data_file)
    elif fmt == "word_2_word" :
        datasets = word_2_word_all_dataset(str(task_file), data_file)
    else :
        raise ValueError(f"dataset {fmt} not supported")
    return datasets