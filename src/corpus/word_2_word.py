import json
from pathlib import Path
from typing import List
from src import init_config
from utils import CONFIG_FILE_NAME, CONFIG_FILE_PATH, CORPUS

def get_word_2_word_data_path(corpus: str) -> Path:
    # CORPUS = DATA / "corpus"
    path = CORPUS / corpus
    return path

def _word_2_word_dataset_file(corpus_path: str, config_file_name: str) -> Path:
    file_stem = Path(config_file_name).stem
    file_ext = Path(config_file_name).suffix
    file = f"{file_stem}"
    file = f"{file}_all{file_ext}"
    corpus_path = Path(corpus_path) / "word_2_word"
    return corpus_path / file

def word_2_word_all_dataset(corpus_path: str, config_file: str) -> List:
    cfg = init_config(
        config_path=str(CONFIG_FILE_PATH),
        config_file=CONFIG_FILE_NAME
    ) 
    dataset_file = _word_2_word_dataset_file(corpus_path, cfg[config_file])
    if dataset_file.is_file():
        with open(dataset_file, mode='r', encoding="utf-8") as fp:
            dataset = json.load(fp)  
    return dataset
