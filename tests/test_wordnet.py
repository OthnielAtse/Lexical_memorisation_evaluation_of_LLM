

from src.corpus.wordnet import all_things_dataset, wordnet_all_dataset
from utils.model_functions import get_llm_response


def test_wordnet() :
    from src.corpus.wordnet import wordnet_word_dataset

    words = ['Dog', 'Student', 'Car']
    datasets = [wordnet_word_dataset(word) for word in words]
    for  data in datasets: 
        print(f"process with wordnet dataset : ")
        print(f"{data}" )
        print("\n") 


def test_ollama() -> None :

    from utils.model_functions import load_model
    from src import init_config
    from utils import CONFIG_FILE_PATH, CONFIG_FILE_NAME
    from strictjson import  strict_json, parse_yaml


    
        
    print("---Starting model test ---")

    
    cfg = init_config(
        config_path=str(CONFIG_FILE_PATH),
        config_file=CONFIG_FILE_NAME
    )

    system_prompt = """ You are an English lexical expert. You will receive definitions or questions. Given the definition, 
                        return the corresponding English lexeme. Do not output more than one word.
                        No explanations, no comments, no punctuation, no line breaks are needed.
                        if you are unable to respond in one lexem, juste output 'deny'. So you have to possibility : either le lexeme
                        or 'deny', nothing else."""
  
    # user_prompt = " given to excess in consumption of especially food or drink can be called as ?"
    desc = " corresponding the lexeme with the given defition, str"
    datas = all_things_dataset(cfg)

    for i, data in enumerate(datas) :
        deft = data['description']
        user_prompt = "Give the lexeme corresponding to the following defintion : " + deft 

        res = get_llm_response(cfg, system_prompt, user_prompt, {'gen': desc})
        
        
        print(f"response {i} : \n {res} <=> {data['word']} ")

        if i == 2 : break
    

if __name__ == '__main__':
    
    run_test = "ollama"

    if run_test == "wordnet" :
        test_wordnet() 
    elif run_test == "ollama" :
        test_ollama() 
    