import json
import pickle
import re
import statistics
from pathlib import Path
from typing import Tuple
from collections import defaultdict

from omegaconf import DictConfig
from nltk.corpus import wordnet as wn


from .reverse_dict_inference import get_model_task_corpus_single_world_results_file, get_task_root, get_model_task_corpus_results_file
from utils import logger
from src import merge_config
from utils import CONFIG_FILE_PATH, CONFIG_FILE_NAME

# Spacy import
import spacy
nlp = spacy.load("en_core_web_md")


def get_spacy_similarity(word1: str, word2: str) -> float:

    def normalize(word: str) -> str:
        return re.sub(r"[^a-zA-Z\-]", "", word.lower()).strip()

    """
    Return value in [0,1].
    """
    w1 = normalize(word1)
    w2 = normalize(word2)

    if not w1 or not w2:
        return 0.0

    doc1 = nlp(w1)
    doc2 = nlp(w2)

    tok1 = doc1[0]
    tok2 = doc2[0]

    # handle bad lexeme
    if not tok1.has_vector or not tok2.has_vector:
        return 0.0

    sim = tok1.similarity(tok2)
    
    return float(f"{sim:.2f}")

def get_wordnet_similarity(w1, w2, method="wup"):
    methods = {
        "path": lambda s1, s2: s1.path_similarity(s2),
        "wup": lambda s1, s2: s1.wup_similarity(s2),
    }

    if w1==None or w2==None :
        return 0.0 
    
    synsets1 = wn.synsets(w1)
    synsets2 = wn.synsets(w2)

    max_sim = 0.0
    for s1 in synsets1:
        for s2 in synsets2:
            sim = methods[method](s1, s2)
            if sim:
                max_sim = max(max_sim, sim)
    
    return float(f"{max_sim:.2f}")



def get_accuracy_file(file_name: str, corpus: str, result_type: str= "accuracy") -> Path:
    # Return path to save accuracy results
    path = get_task_root(corpus) / "result"
    path.mkdir(parents=True, exist_ok=True)
    file = path / f"{result_type}_{file_name.split(".")[0]}.json"
    return file

def get_d2w_accuracy(results: list, task: str) -> Tuple[dict, dict] :
    
    single_word_ouput_results = []
    wordnet_sim_list = []
    spacy_sim_list = []
    is_in_def_correct = 0 # count response containing in the definition 
    exact_correct = 0
    contain_correct = 0
    semantic_correct = 0
    pos_set = set()
    pos_set_m_1 = set()
    pos_dict = defaultdict(int)

    for result in results:
        model_name = result["model"]
        pos = result["query_data"]["pos"]
        word = result["query_data"]["word"].lower()
        gen = result["generation"].lower()

        # increment by 1 if gen is contained in the given defintion
        re_exp = rf"\b{re.escape(gen)}\b"
        is_in_def = re.search(re_exp, result["query_data"]["description"].lower(), flags=re.IGNORECASE) is not None
        is_in_def_correct = is_in_def_correct + 1 if is_in_def else is_in_def_correct

        # Exact match part 
        is_exact = gen == word    
        exact_correct = exact_correct + 1 if is_exact else exact_correct  
        
        # Semantic match part 
        synonyms = result["query_data"]["lemmas"]
        synonyms = [lex.lower().rstrip() for lex in synonyms]
        is_semantic = gen in synonyms  
        semantic_correct = semantic_correct + 1  if is_semantic else semantic_correct
        
        # contain match part
        re_exp = rf"\b{re.escape(gen)}\b"
        is_contain = re.search(re_exp, word, flags=re.IGNORECASE) is not None
        contain_correct = contain_correct + 1 if is_contain else contain_correct

        # wordnet similarity
        wn_similarity = get_wordnet_similarity(gen, word, method="wup")
        wordnet_sim_list.append(wn_similarity)

        # spacy similarity
        sp_similarity = get_spacy_similarity(gen, word)
        spacy_sim_list.append(sp_similarity)

        # increment by 1 accordind to the pos
        pos_set.add(pos)
        if is_exact or is_semantic or is_contain:
            pos_set_m_1.add(pos)
            pos_dict[pos] = pos_dict[pos] + 1    

        
        single_word_ouput_results.append({
                "word"               : word,
                "generation"         : gen,
                "task"               : task,
                "def_length"         : len(result["query_data"]["description"]),
                "pos"                : pos,
                "model"              : model_name,
                "exact_match"        : is_exact,
                "semantic_match"     : is_semantic,
                "contain_match"      : is_contain,
                "is_in_def"          : is_in_def,
                "wordnet_similarity" : wn_similarity,
                "spacy_similarity"   : sp_similarity,
                "freq"               : result["query_data"]["rel_freq"],
                "definition"         : result["query_data"]["description"],
                "lemmas"             : result["query_data"]["lemmas"]
            })

    total = len(results)

    pos_set = [p for p in pos_set if p not in pos_set_m_1]
    for p in pos_set:
        pos_dict[p] = 0

    output = {
            "model"             : model_name,
            "exact_correct"     : exact_correct,
            "semantic_correct"  : semantic_correct,
            "contain_correct"   : contain_correct,
            "is_in_def_correct" : is_in_def_correct,
            "total"             : total,
            "exact_accuracy"    : exact_correct/total, # accuracy for single run
            "semantic_accuracy" : semantic_correct/total,
            "contain_accuracy"  : contain_correct/total, 
            "avg_spacy_sim"     : float(f"{statistics.mean(spacy_sim_list):.2f}"),   
            "avg_wordnet_sim"   : float(f"{statistics.mean(wordnet_sim_list):.2f}"), 
            "pos"               : pos_dict, # pos dictionnary
            }
             
    return output, single_word_ouput_results


def get_nw_accuracy(results: list, task: str) -> Tuple[dict, dict] :

    pos_dict = defaultdict(int)

    single_word_ouput_results = []
    correct = 0

    for result in results:
        model_name = result["model"]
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
                "model"          : model_name,
                "pos"            : pos
            })

    total = len(results)
    output = {
            "model"             : model_name,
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
        model_name = result["model"]
        word_1_pos = result["query_data"]["word_1_pos"]
        word_2_pos = result["query_data"]["word_2_pos"]

        word_1 = result["query_data"]["word_2"]
        word_2 = result["query_data"]["word_2"]

        answer = result["query_data"]["is_close"].lower()

        gen = result["generation"].lower()

        # increment by 1 accordind to the pos
        if gen in answer :
            correct = correct + 1
            pos_dict[word_1_pos] = pos_dict[word_1_pos] + 1  
            pos_dict[word_2_pos] = pos_dict[word_2_pos] + 1   

        single_word_ouput_results.append({
                "word_1"         : word_1,
                "word_2"         : word_2,
                "generation"     : gen,
                "task"           : task,
                "model"          : model_name,
                "word_1_pos"     : word_1_pos,
                "word_2_pos"     : word_2_pos
            })

    total = len(results)
    output = {
            "model"             : model_name,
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
        with open(experiment_file, mode='r', encoding="utf-8") as fp:
                        results = json.load(fp)
    else:
        raise FileNotFoundError(f"File {experiment_file} not exist")

    if task == "d2w":
        output, single_word_ouput_results = get_d2w_accuracy(results, task)
    elif task == "nw":
        output, single_word_ouput_results = get_nw_accuracy(results, task)
    elif task == "w2w":
        output, single_word_ouput_results = get_w2w_accuracy(results, task)
                
    return output, single_word_ouput_results


def show_accuracy_results(cfg: DictConfig) -> None: 
    cfg = merge_config(str(CONFIG_FILE_PATH), CONFIG_FILE_NAME, cfg)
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

    logger.info(f"\n Begining of {task} Accuracy Evaluation step")

    for n_demo in n_demos:
        ex_accuracy = []
        cont_accuracy = []
        sem_accuracy = []
        is_in_def_accuracy = []
        sp_sim_accuracy = []
        wn_sim_accuracy = []
        accuracy = []
        for n_run in range(n_runs):
            
            file = get_model_task_corpus_results_file("json", task, corpus, n_demo, n_query, n_run+1)
            output, single_word_ouput_results = run_accuracy(file, task)
            total  =  output['total']

            logger.info(f"# {n_run}: {file.name}")
            if task == "d2w":
                exact_correct, semantic_correct = output["exact_correct"], output["semantic_correct"]
                contain_correct, is_in_def_correct = output["contain_correct"], output["is_in_def_correct"]
                ex_accuracy.append(output["exact_accuracy"])
                sem_accuracy.append(output["semantic_accuracy"])
                cont_accuracy.append(output["contain_accuracy"])
                wn_sim_accuracy.append(output["avg_wordnet_sim"])
                sp_sim_accuracy.append(output["avg_spacy_sim"])
                is_in_def_accuracy.append(is_in_def_correct/total)

        

                
                logger.info(f"exact match accuracy: {exact_correct} / {total} = {output["exact_accuracy"]}")
                logger.info(f"semantic match accuracy: {semantic_correct} / {total} = {output["semantic_accuracy"]}")
                logger.info(f"contain match accuracy: {contain_correct} / {total} = {output["contain_accuracy"]}")
                logger.info(f"is in definition accuracy: {is_in_def_correct} / {total} = {is_in_def_correct/total}")
                logger.info(f"wordnet similarity average: = {output["avg_wordnet_sim"]}")
                logger.info(f"spacy similarity average: = {output["avg_spacy_sim"]}")
            
            elif task in ["nw", "w2w"] :
                correct = output["correct"]
                accuracy.append(output["accuracy"])
                logger.info(f"accuracy: {correct} / {total} = {correct / total}")


            results.append( {
                    "results file": str(file.name),
                    "demos": n_demo,
                    "n_run": n_run+1,
                    **output
            })
            
        if task == "d2w":
            logger.info(f"Total exact match accuracy: {statistics.mean(ex_accuracy)}")
            logger.info(f"Total semantic match accuracy: {statistics.mean(sem_accuracy)}")
            logger.info(f"Total contain match accuracy: {statistics.mean(cont_accuracy)}")
            logger.info(f"Total wordnet similarity average: {float(f"{statistics.mean(wn_sim_accuracy):.2f}")}")
            logger.info(f"Total spacy similarity average: {float(f"{statistics.mean(sp_sim_accuracy):.2f}")}")

            # Save total run result
            # total_run_res = [{
            #             "results file": str(file.name),
            #             "demos": n_demos[0],
            #             "n_run": n_runs,
            #             "exact match accuracy": statistics.mean(ex_accuracy) ,
            #             "semantic match accuracy": statistics.mean(sem_accuracy),
            #             "contain match accuracy": statistics.mean(cont_accuracy),
            #             "is_in_def accuracy": statistics.mean(is_in_def_accuracy),
            #             "wordnet similarity average": float(f"{statistics.mean(wn_sim_accuracy):.2f}"),
            #             "spacy similarity average": float(f"{statistics.mean(sp_sim_accuracy):.2f}"),
            #             "total": total
            #     }]
            
        if task in ["nw", "w2w"]:
            logger.info(f"Total accuracy: {statistics.mean(accuracy)}")
            # Save total run result
            # total_run_res = [{
            #             "results file": str(file.name),
            #             "demos": n_demos[0],
            #             "n_run": n_runs,
            #             "accuracy": statistics.mean(accuracy),
            #             "total": total
            #     }]
        

        # # save accuracy results : single run accuracy for over all experimentation
        # results_file = get_accuracy_file(file.name, corpus, 'single_run_accuracy')
        # if not results_file.is_file():
        #     with open(results_file, mode='w', encoding="utf-8") as fp:
        #         json.dump(results, fp, ensure_ascii=False, indent=2)
        # else:
        #     with open(results_file, mode='r', encoding="utf-8") as fp:
        #         data = json.load(fp)
        #         data.extend(results)
        #         with open(results_file, "w", encoding="utf-8") as fp:
        #             json.dump(data, fp, ensure_ascii=False, indent=2)


        # # save accuracy results : total run accuracy for over all experimentation
        # results_file = get_accuracy_file(file.name, corpus, 'total_run_accuracy')
        # if not results_file.is_file():
        #     with open(results_file, mode='w', encoding="utf-8") as fp:
        #         json.dump(total_run_res, fp, ensure_ascii=False, indent=2)
        # else:
        #     with open(results_file, mode='r', encoding="utf-8") as fp:
        #         data = json.load(fp)
        #         data.extend(total_run_res)
        #         with open(results_file, "w", encoding="utf-8") as fp:
        #             json.dump(data, fp, ensure_ascii=False, indent=2)

        # save single word results : liste of dict with information and statistics about word and its generation by the model 
        single_word_file = get_accuracy_file(file.name, corpus, "single_word_ouput")
        # with open(single_word_file, mode='w', encoding="utf-8") as fp:
        #         json.dump(single_word_ouput_results, fp, ensure_ascii=False, indent=2)

        if not single_word_file.is_file():
            with open(single_word_file, mode='w', encoding="utf-8") as fp:
                json.dump(single_word_ouput_results, fp, ensure_ascii=False, indent=2)
        else:
            with open(single_word_file, mode='r', encoding="utf-8") as fp:
                data = json.load(fp)
                data.extend(single_word_ouput_results)
                with open(single_word_file, mode='w', encoding="utf-8") as fp:
                    json.dump(data, fp, ensure_ascii=False, indent=2)

    del results
    del single_word_ouput_results
    if task =='d2w':
        del ex_accuracy
        del sem_accuracy
        del cont_accuracy
        del wn_sim_accuracy
        del sp_sim_accuracy
    elif task in ["nw", "w2w"]:
        del accuracy

    logger.info(f"\n End of {task} Accuracy Evaluation step")