import json
from pathlib import Path

from calf.utils.log import progress_bar

from nltk.corpus import wordnet as wn
from nltk.corpus.reader.wordnet import Synset
from typing import Dict, List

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



def format_wordnet_synset(synset: Synset) -> Dict:
    synset_name = synset.name()
    word = synset.name().split('.')[0]
    pos = _unify_wordnet_pos(synset.pos())
    description = synset.definition()
    lemmas = synset.lemma_names()
    lemmas = [word] + lemmas if word not in lemmas else lemmas
    examples = synset.examples()
    return {
        "synset": synset_name,
        "word": word,
        "pos": pos,
        "description": description,
        "lemmas": lemmas,
        "examples": examples,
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


def wordnet_all_dataset(cache_path: str, reload: bool = False) -> List:
    cfg = init_config(
        config_path=str(Path(__file__).parent),
        config_file="config.yaml"
    )
    dataset_file = _wordnet_dataset_file(cache_path, cfg.wordnet_dataset_file)
    if reload or not dataset_file.is_file():
        dataset = []
        for synset in progress_bar(
                logger=logger,
                iterator=wn.all_synsets(),
                desc="Loading wordnet corpus ..."
        ):
            dataset.append(format_wordnet_synset(synset))
        with open(dataset_file, mode='w', encoding="utf-8") as fp:
            json.dump(dataset, fp)
    else:
        with open(dataset_file, mode='r', encoding="utf-8") as fp:
            dataset = json.load(fp)
    return dataset