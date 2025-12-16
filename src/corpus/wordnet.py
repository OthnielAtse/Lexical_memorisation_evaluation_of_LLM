import json
from pathlib import Path

from omegaconf import DictConfig
from src import init_config
from src.corpus import fetch_ngram_data_case_insensitive
from utils.log import progress_bar
from utils import CACHE, CONFIG_FILE_NAME, CONFIG_FILE_PATH, CORPUS, logger

from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import Synset
from typing import Dict, List

# from wordfreq import word_frequency, zipf_frequency
# import nltk
# nltk.download('wordnet')

def _unify_wordnet_pos(pos: str) -> str:
    mapper = {
        'n': "NOUN",
        'v': "VERB",
        'a': "ADJ",
        'r': "ADV",
        's': "ADJ",
        'c': "CCONJ",
        'p': "ADP",  # preposition, postposition, etc.
        'x': "X",  # particle, classifier, exclamative, etc.
        'u': "X",  # unknown
    }
    return mapper.get(pos, 'X')

def _wordnet_dataset_file(cache_path: str, cache_file: str) -> Path:
    file_stem = Path(cache_file).stem
    file_ext = Path(cache_file).suffix
    file = f"{file_stem}"
    file = f"{file}_all{file_ext}"
    return Path(cache_path) / file


def format_wordnet_synset(cfg:DictConfig, synset: Synset) -> Dict:
    synset_name = synset.name()
    word = synset.name().split('.')[0].replace('_', ' ')
    pos = _unify_wordnet_pos(synset.pos())
    description = synset.definition()
    lemmas = synset.lemma_names()
    lemmas = [w.replace('_', ' ') for w in lemmas]
    lemmas = [word] + lemmas if word not in lemmas else lemmas
    examples = synset.examples()
    # word_abs_freq = fetch_ngram_data_case_insensitive(cfg, word)
    return {
        "synset": synset_name,
        "word": word,
        "pos": pos,
        "description": description,
        "lemmas": lemmas,
        "examples": examples,
        # "freq": word_abs_freq
    }


def wordnet_synset_data(synset_name: str) -> Dict:
    synset = wn.synset(synset_name)
    return format_wordnet_synset(synset)


def wordnet_word_dataset(word: str) -> List:
    synsets = wn.synsets(word.replace(' ', '_'))
    dataset = []
    for synset in synsets:
        dataset.append(format_wordnet_synset(synset))
    return dataset


def wordnet_all_dataset(cache_path: str, config_file: str, reload: bool = False) -> List:
    cfg = init_config(
        config_path=str(CONFIG_FILE_PATH),
        config_file=CONFIG_FILE_NAME
    ) 
    
    dataset_file = _wordnet_dataset_file(cache_path, cfg[config_file])
    if reload or not dataset_file.is_file():
        dataset = []
        for synset in progress_bar(
                logger=logger,
                iterator=wn.all_synsets(),
                desc="Loading wordnet corpus ..."
        ):
            dataset.append(format_wordnet_synset(cfg, synset))
        with open(dataset_file, mode='w', encoding="utf-8") as fp:
            json.dump(dataset, fp)
    else:
        with open(dataset_file, mode='r', encoding="utf-8") as fp:
            dataset = json.load(fp)
    return dataset







# def format_wordnet_dataset(wordnet_dataset: List[Dict], example_required: bool = False) -> List:
#     """
#     To convert wordnet dataset to concept format, which include `synset`,
#     `word`, `description`, `example` columns.
#     """
#     dataset = []
#     for data in wordnet_dataset:
#         concept = {
#             "synset": data["synset"],
#             "word": data["word"].replace('_', ' '),
#             "description": data["description"],
#             "synonyms": [s.replace('_', ' ') for s in data["lemmas"]],
#             "example": '' if not data["examples"] else data["examples"][0]
#         }
#         if example_required and not concept["example"]:
#             continue
#         dataset.append(concept)
#     return dataset