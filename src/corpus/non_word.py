

import json
from pathlib import Path
from typing import List
from src import init_config
from utils import CONFIG_FILE_NAME, CONFIG_FILE_PATH, CORPUS
from utils.log import progress_bar
from utils import logger

def get_non_word_data_path(corpus: str) -> Path:
    # CORPUS = DATA / "corpus"
    path = CORPUS / corpus
    return path

def _non_word_dataset_file(corpus_path: str, config_file_name: str) -> Path:
    file_stem = Path(config_file_name).stem
    file_ext = Path(config_file_name).suffix
    file = f"{file_stem}"
    file = f"{file}_all{file_ext}"
    corpus_path = Path(corpus_path) / "non_word"
    return corpus_path / file

def non_word_all_dataset(corpus_path: str, config_file: str) -> List:
    cfg = init_config(
        config_path=str(CONFIG_FILE_PATH),
        config_file=CONFIG_FILE_NAME
    ) 
    dataset_file = _non_word_dataset_file(corpus_path, cfg[config_file])
    if dataset_file.is_file():
        with open(dataset_file, mode='r', encoding="utf-8") as fp:
            dataset = json.load(fp) 
    return dataset
