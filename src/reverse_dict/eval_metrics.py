import json
import pickle
import statistics
from pathlib import Path
from typing import Tuple

from omegaconf import DictConfig

from .reverse_dict_inference import get_task_root, get_model_task_corpus_results_file
from utils import logger
from src import merge_config
from utils import CONFIG_FILE_PATH, CONFIG_FILE_NAME

def get_accuracy_file(file_name: str, corpus: str,  match_criteria: str = "semantic") -> Path:
    # Return path to save accuracy results
    path = get_task_root(corpus) / "result"
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"{match_criteria}_accuracy_{file_name.split(".")[0]}.json"
    return file

def run_accuracy(
        experiment_file: Path,
        match_criteria: str = "exact_match",  # exact_match or semantic
        ) -> Tuple[int, int]:
    
    if experiment_file.is_file():
        with open(experiment_file, mode="rb") as fp:
            results = pickle.load(fp)
    else:
        raise FileNotFoundError(f"File {experiment_file} not exist")

    correct = 0
    for result in results:
        if result["task"] == "d2w":
            gen = result["generation"].lower()
            if match_criteria == "exact_match":
                word = result["query_data"]["word"]
                logger.info(f"word : {word} ==> {gen}")
                correct = correct + 1 if gen == word else correct
            elif match_criteria == "semantic":
                synonyms = result["query_data"]["lemmas"]
                correct = correct + 1 if gen in synonyms else correct
        else:
            continue
    total = len(results)
    return correct, total


def show_accuracy_results(cfg: DictConfig) -> None: 
    cfg = merge_config(str(CONFIG_FILE_PATH), CONFIG_FILE_NAME, cfg)
    # - models
    model_names = cfg.get("model_name", "llama2_13b")
    if isinstance(model_names, str):
        model_names = [model_names]
    # - task
    task = cfg.get("task", "d2w")
    # - corpus
    corpus = cfg.get("corpus", "things")
    # - demos
    n_demos = cfg.get("demos", 0)
    if isinstance(n_demos, int):
        n_demos = [n_demos]
    # - query
    n_query = cfg.get("queries", 0)
    # - runs
    n_runs = cfg.get("runs", 1)

    # - match
    match = cfg.get("match", "exact_match")

    # loop for all models
    results = []
    for m_name in model_names:
        model_name = cfg.get(m_name).key
        print('n_name',m_name)
        print('model_name', model_name)
        for n_demo in n_demos:
            accuracy = []
            for n_run in range(n_runs):
                
                file = get_model_task_corpus_results_file(cfg, model_name, task, corpus, n_demo, n_query, n_run)
                print(file)
                correct, total = run_accuracy(file, match)
                accuracy.append(correct/total)
                results.append( {
                    'single_run' : {
                        "results file": str(file),
                        "model": model_name,
                        "demos": n_demo,
                        "n_run": n_run,
                        "correct": correct,
                        "total": total,
                    }
                })
                logger.info(f"# {n_run}: {file.name}")
                logger.info(f"{match} accuracy: {correct} / {total} = {correct / total}")
            logger.info(f"Total accuracy: {statistics.mean(accuracy)}")
            
            # Save total run result
            results.append( {
                    'total_run' : {
                        "results file": str(file),
                        "model": model_name,
                        "demos": n_demos[0],
                        "n_run": n_runs,
                        "total_accuracy": statistics.mean(accuracy),
                        "total": total,
                    }
                })
            results_file = get_accuracy_file(file.name, corpus, match)
            with open(results_file, mode='w', encoding="utf-8") as fp:
                json.dump(results, fp)
    del results