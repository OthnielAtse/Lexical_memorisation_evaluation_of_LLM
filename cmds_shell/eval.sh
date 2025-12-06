# Aller à la racine du projet 
cd "$(dirname "$0")/.."

# 1) Load wornet dataset 
python -m src.run corpus --corpus=wordnet

# 2) Reverse Dictionnary
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model=qwen2_5_coder_14b --task=d2w --runs=1 --demos=1 --queries=10
python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet \
--model_name=qwen2_5_coder_14b \
--task=d2w  --runs=1 --demos=1 --queries=24

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --corpus=wordnet --model=qwen2_5_coder_14b --task=d2w --runs=1 --demos=1 --queries=10
python -m src.run reverse_dictonnary --lab=inference --func=match_results   --corpus=wordnet \
--model_name=qwen2_5_coder_14b \
--task=d2w  --runs=1 --demos=1 --queries=24

# ./cmds_shell/eval.sh  to run .sh files


# 2) non_word
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=qwen2_5_coder_14b --task=nw --runs=1 --demos=1 --queries=2
python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word \
--model_name=qwen2_5_coder_14b \
--task=nw  --runs=1 --demos=1 --queries=24

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --corpus=non_word --model_name=qwen2_5_coder_14b --task=nw --runs=1 --demos=1 --queries=2
python -m src.run reverse_dictonnary --lab=inference --func=match_results   --corpus=non_word \
--model_name=qwen2_5_coder_14b \
--task=nw  --runs=1 --demos=1 --queries=24


# 3) word_2_word 
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=qwen2_5_coder_14b --task=w2w --runs=1 --demos=1 --queries=2
python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word \
--model_name=qwen2_5_coder_14b \
--task=w2w  --runs=1 --demos=1 --queries=24

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --corpus=word_2_word --model_name=qwen2_5_coder_14b --task=w2w --runs=1 --demos=1 --queries=2
python -m src.run reverse_dictonnary --lab=inference --func=match_results   --corpus=word_2_word \
--model_name=qwen2_5_coder_14b \
--task=w2w  --runs=1 --demos=1 --queries=24