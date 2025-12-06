import json
import pickle
import statistics
from pathlib import Path
from typing import Tuple

from omegaconf import DictConfig

from .reverse_dict_inference import get_model_task_corpus_single_world_results_file, get_task_root, get_model_task_corpus_results_file
from utils import logger
from src import merge_config
from utils import CONFIG_FILE_PATH, CONFIG_FILE_NAME

def get_accuracy_file(file_name: str, corpus: str) -> Path:
    # Return path to save accuracy results
    path = get_task_root(corpus) / "result"
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"accuracy_{file_name.split(".")[0]}.json"
    return file

def get_d2w_accuracy(results: list, task: str, pos_dict: dict) -> Tuple[dict, dict] :
    
    single_word_ouput_results = []
    is_in_def = 0 # count response containing in the definition 
    exact_correct = 0
    contain_correct = 0
    semantic_correct = 0
    correct = 0
    pos_set = set() 

    for result in results:
        pos = result["query_data"]["pos"]
        pos_set.add(pos)

        word = result["query_data"]["word"]
        gen = result["generation"].lower()

        # if increment by 1 if gen is contained in the given defintion
        is_in_def = is_in_def + 1 if gen in result["query_data"]["description"].lower() else is_in_def

        # logger.info(f"word : {word} ==> {gen}")

        # Exact match part 
        is_exact = gen == word    
        exact_correct = exact_correct + 1 if is_exact else exact_correct  
        
            # Semantic match part 
        synonyms = result["query_data"]["lemmas"]
        is_semantic = gen in synonyms  
        semantic_correct = semantic_correct + 1  if is_semantic else semantic_correct
        
            # contain match part 
        is_contain = gen in word.lower()
        contain_correct = contain_correct + 1 if is_contain else contain_correct

        # increment by 1 accordind to the pos
        if is_exact or is_semantic or is_contain:
            pos_dict[pos] = pos_dict[pos] + 1    

        single_word_ouput_results.append({
                "word"           : word,
                "generation"     : gen,
                "task"           : task,
                "def_length"     : len(result["query_data"]["description"]),
                "pos"            : pos,
                "exact_match"    : is_contain,
                "semantic_match" : is_semantic,
                "contain_match"  : is_exact
            })

    total = len(results)
    final_pos = {k: v for k, v in pos_dict.items() if k in pos_set}
    output = {
            "exact_correct"     : exact_correct,
            "semantic_correct"  : semantic_correct,
            "contain_correct"   : contain_correct,
            "is_in_def"         : is_in_def,
            "total"             : total,
            "exact_accuracy"    : exact_correct/total, # accuracy for single run
            "semantic_accuracy" : semantic_correct/total,
            "contain_accuracy"  : contain_correct/total,                
            "pos"               : final_pos, # pos dictionnary
            }
             
    return output, single_word_ouput_results


def get_nw_accuracy(results: list, task: str) -> Tuple[dict, dict] :
    from collections import defaultdict

    pos_dict = defaultdict(int)

    single_word_ouput_results = []
    correct = 0

    for result in results:
        pos = result["query_data"]["pos"]

        word = result["query_data"]["word"]
        answer = result["query_data"]["answer"].lower()
        gen = result["generation"].lower()

        # increment by 1 accordind to the pos
        if gen == answer :
            correct = correct + 1
            pos_dict[f"{pos}"] = pos_dict[f"{pos}"] + 1    

        single_word_ouput_results.append({
                "word"           : word,
                "generation"     : gen,
                "task"           : task,
                "pos"            : pos
            })

    total = len(results)
    output = {
            "correct"           : correct,
            "total"             : total,
            "accuracy"          : correct/total, # accuracy for single run               
            "pos"               : pos_dict, # pos dictionnary
            }
             
    return output, single_word_ouput_results


def get_w2w_accuracy(results: list, task: str) -> Tuple[dict, dict] :
    from collections import defaultdict

    pos_dict = defaultdict(int)

    single_word_ouput_results = []
    correct = 0

    for result in results:
        word_1_pos = result["query_data"]["word_1_pos"]
        word_2_pos = result["query_data"]["word_2_pos"]

        word_1 = result["query_data"]["word_2"]
        word_2 = result["query_data"]["word_2"]

        answer = result["query_data"]["is_close"].lower()

        gen = result["generation"].lower()

        # increment by 1 accordind to the pos
        if gen == answer :
            correct = correct + 1
            pos_dict[word_1_pos] = pos_dict[word_1_pos] + 1  
            pos_dict[word_2_pos] = pos_dict[word_2_pos] + 1   

        single_word_ouput_results.append({
                "word_1"         : word_1,
                "word_2"         : word_2,
                "generation"     : gen,
                "task"           : task,
                "word_1_pos"     : word_1_pos,
                "word_2_pos"     : word_2_pos
            })

    total = len(results)
    output = {
            "correct"           : correct,
            "total"             : total,
            "accuracy"          : correct/total, # accuracy for single run               
            "pos"               : pos_dict, # pos dictionnary
            }
             
    return output, single_word_ouput_results


def run_accuracy(
        experiment_file: Path,
        task: str,
        ) -> Tuple[dict, dict]:
    
    if experiment_file.is_file():
        with open(experiment_file, mode="rb") as fp:
            results = pickle.load(fp)
    else:
        raise FileNotFoundError(f"File {experiment_file} not exist")

    pos_dict = {
        "NOUN"  : 0,
        "VERB"  : 0,
        "ADV"   : 0 ,
        "ADJ"   : 0,
        "CCONJ" : 0,
        "ADP"   : 0,  # preposition, postposition, etc.
        "X"     : 0,  # particle, classifier, exclamative, etc.
        "X"     : 0,  # unknown
    }

    if task == "d2w":
        output, single_word_ouput_results = get_d2w_accuracy(results, task, pos_dict)
    elif task == "nw":
        output, single_word_ouput_results = get_nw_accuracy(results, task)
    elif task == "w2w":
        output, single_word_ouput_results = get_w2w_accuracy(results, task)
                
    return output, single_word_ouput_results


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

    # loop for all models
    results = []
    for m_name in model_names:
        model_name = cfg.get(m_name).key
        for n_demo in n_demos:
            ex_accuracy = []
            cont_accuracy = []
            sem_accuracy = []
            accuracy = []
            for n_run in range(n_runs):
                
                file = get_model_task_corpus_results_file(model_name, task, corpus, n_demo, n_query, n_run+1)
                single_word_results_file = get_model_task_corpus_single_world_results_file(model_name, task, corpus, n_demo, n_query, n_run+1)
                output, single_word_ouput_results = run_accuracy(file, task)
                total  =  output['total']

                logger.info(f"# {n_run}: {file.name}")
                if task == "d2w":
                    exact_correct, semantic_correct = output["exact_correct"], output["semantic_correct"]
                    contain_correct, is_in_def_correct = output["contain_correct"], output["is_in_def"]
                    ex_accuracy.append(output["exact_accuracy"])
                    sem_accuracy.append(output["semantic_accuracy"])
                    cont_accuracy.append(output["contain_accuracy"])

                    
                    logger.info(f"exact match accuracy: {exact_correct} / {total} = {exact_correct / total}")
                    logger.info(f"semantic match accuracy: {semantic_correct} / {total} = {semantic_correct / total}")
                    logger.info(f"contain match accuracy: {contain_correct} / {total} = {contain_correct / total}")
                    logger.info(f"is in definition accuracy: {is_in_def_correct} / {total} = {is_in_def_correct / total}")
                
                elif task in ["nw", "w2w"] :
                    correct = output["correct"]
                    accuracy.append(output["accuracy"])
                    logger.info(f"accuracy: {correct} / {total} = {correct / total}")


                results.append( {
                    'single_run' : {
                        "results file": str(file.name),
                        "model": model_name,
                        "demos": n_demo,
                        "n_run": n_run+1,
                        **output
                    }
                })
                
            if task == "d2w":
                logger.info(f"Total exact match accuracy: {statistics.mean(ex_accuracy)}")
                logger.info(f"Total semantic match accuracy: {statistics.mean(sem_accuracy)}")
                logger.info(f"Total contain match accuracy: {statistics.mean(cont_accuracy)}")

                # Save total run result
                results.append( {
                        'total_run' : {
                            "results file": str(file.name),
                            "model": model_name,
                            "demos": n_demos[0],
                            "n_run": n_runs,
                            "exact match accuracy": statistics.mean(ex_accuracy) ,
                            "semantic match accuracy": statistics.mean(sem_accuracy),
                            "contain match accuracy": statistics.mean(cont_accuracy),
                            "total": total,
                        }
                    })
                
            if task in ["nw", "w2w"]:
                logger.info(f"Total accuracy: {statistics.mean(accuracy)}")
                # Save total run result
                results.append( {
                        'total_run' : {
                            "results file": str(file.name),
                            "model": model_name,
                            "demos": n_demos[0],
                            "n_run": n_runs,
                            "accuracy": statistics.mean(accuracy),
                            "total": total,
                        }
                    })
            

            results_file = get_accuracy_file(file.name, corpus)
            with open(results_file, mode='w', encoding="utf-8") as fp:
                json.dump(results, fp)

            with open(single_word_results_file, mode='wb') as fp:
                pickle.dump(single_word_ouput_results, fp)

    del results
    del single_word_ouput_results
    if task =='d2w':
        del ex_accuracy
        del sem_accuracy
        del cont_accuracy
    elif task in ["nw", "w2w"]:
        del accuracy