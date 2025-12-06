import pickle
import random
from pathlib import Path
import string
from typing import List
from omegaconf import DictConfig

from src import merge_config
from utils import CONFIG_FILE_NAME, CONFIG_FILE_PATH, CORPUS, logger, OUTPUT
from utils.log import progress_bar
from utils.model_functions import  get_llm_response
from ..corpus.utils import all_things_dataset
from .prompt import prepare_support_prompt, prepare_one_prompt


# -------------------- Files Functions --------------------
def get_task_root(corpus: str) -> Path:
    # CORPUS = DATA / "corpus"
    # CACHE = DATA / "cache"
    path = OUTPUT / corpus
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_results_file_path(model_name: str, corpus: str) -> Path:
    path = get_task_root(corpus) / model_name
    path.mkdir(parents=True, exist_ok=True)
    return path


def get_model_task_corpus_results_file(
        model_name: str,
        task: str,
        corpus: str,
        n_demo: int,
        n_query: int,
        n_run: int,
) -> Path:
    path = get_model_results_file_path(model_name, corpus)
    file = f"{task}_{corpus}_{n_demo}_{n_query}_{n_run}.pkl"
    return path / file

def get_model_task_corpus_single_world_results_file(
        model_name: str,
        task: str,
        corpus: str,
        n_demo: int,
        n_query: int,
        n_run: int,
) -> Path:
    path = get_model_results_file_path(model_name, corpus)
    file_single_word_results = f"{task}_{corpus}_{n_demo}_{n_query}_{n_run}_single_word.pkl"
    return path / file_single_word_results

# -------------------- Dataset Functions --------------------
def prepare_support_dataset(n_demo: int, cfg: DictConfig) -> List:
    corpus = cfg.get('corpus')
    all_dataset = all_things_dataset(cfg=cfg, fmt=corpus)
    indices = list(range(len(all_dataset)))
    random.shuffle(indices)
    return [all_dataset[i] for i in indices[:n_demo]]


def prepare_query_dataset(n_query: int, cfg: DictConfig) -> List:
    corpus = cfg.get('corpus')
    all_dataset = all_things_dataset(cfg=cfg, fmt=corpus)
    indices = list(range(len(all_dataset)))
    random.shuffle(indices)
    n_query = len(indices) if n_query == 0 else n_query
    return [all_dataset[i] for i in indices[:n_query]]

# def format_generation(generation: str) -> str:
#     format_generation = generation.strip().rstrip(string.punctuation)
#     # format_generation = format_generation.split(".")[-1]
#     return format_generation
    

# -------------------- Model Functions --------------------
def generate(
        cfg: DictConfig,
        support_dataset: List,
        query_dataset: List
) -> List:
    results = []
    support_prompt = prepare_support_prompt(cfg, support_dataset)
    for q_data in progress_bar(logger, query_dataset):
        system_prompt, output_format, user_prompt = prepare_one_prompt(cfg, support_prompt, q_data)

        generation = get_llm_response(cfg , system_prompt, user_prompt, output_format)
        task = cfg.get('task', 'd2w')
        if task == "d2w":
            logger.info({'generation' :{generation}, '<=>': q_data['word'], 'def': q_data['description']})
        elif task == "nw":
            logger.info({'generation' :{generation}, 'answer': q_data['answer'], 'word': q_data['word']})
        elif task == "w2w":
            logger.info({'generation' :{generation}, 'answer': q_data['is_close'], 'word_1': q_data['word_1'], 'word_2': q_data['word_2']})
          
        results.append({
            "task": cfg.get('task', 'd2w'),
            "query_data": q_data,
            "generation": generation
        })
    return results


# -------------------- Main Functions --------------------
def run_gen_reverse_dict(cfg: DictConfig) -> None:
    # cfg = merge_config(str(CONFIG_FILE_PATH), CONFIG_FILE_NAME, cfg)
    # - models
    model_names = cfg.get("model_name", "llama2_13b")
    # logger.info(f"model name {model_names}")
    if isinstance(model_names, str):
        model_names = [model_names]
    # - task
    task = cfg.get("task", "d2w")
    # - corpus
    corpus = cfg.get("corpus", "wordnet")
    # - demos
    n_demos = cfg.get("demos", 0)
    if isinstance(n_demos, int):
        n_demos = [n_demos]
    # - query
    n_queries = cfg.get("queries", 0)
    # - runs
    n_runs = cfg.get("runs", 1)

    for model_name in model_names:
        for n_demo in n_demos:
            for n_run in range(n_runs):
                results_file = get_model_task_corpus_results_file(
                    model_name, task, corpus, n_demo, n_queries, n_run+1
                )
                if not results_file.is_file():
                    support_dataset = prepare_support_dataset(n_demo, cfg)
                    query_dataset = prepare_query_dataset(n_queries, cfg)
                    results = generate(
                        cfg=cfg,
                        support_dataset=support_dataset,
                        query_dataset=query_dataset
                    )
                    with open(results_file, mode="wb") as fp:
                        pickle.dump(results, fp)
                        logger.info(f"Save experiment results to {results_file.name}")
                    del support_dataset
                    del query_dataset
                    del results
                else:
                    logger.info(f"experiment file {results_file} already exist")
