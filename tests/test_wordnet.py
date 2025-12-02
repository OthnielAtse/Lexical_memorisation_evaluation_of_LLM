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

    print("---Starting model test ---")
    
    cfg = init_config(
        config_path=str(CONFIG_FILE_PATH),
        config_file=CONFIG_FILE_NAME
    )
    model = load_model(cfg.model.name, cfg.base_url)
    prompt = "an Eskimo hut; usually built of blocks (of sod or snow) in the shape of a dome can be called as igloo a person with unusual sexual tastes "
    gen = model.generate(prompt)
    print(f"model response : \n {gen}")
    

if __name__ == '__main__':
    
    run_test = "ollama"

    if run_test == "wordnet" :
        test_wordnet() 
    elif run_test == "ollama" :
        test_ollama() 
    