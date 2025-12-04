# 1) Load wornet dataset 
python -m src.run corpus --corpus=wordnet

# 2) Reverse Dictionnary
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model=qwen2_5_coder_14b --task=d2w --runs=1 --demos=1 --queries=10
python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet \
--model_name=qwen2_5_coder_14b \
--task=d2w  --runs=3 --demos=1 --queries=23

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --match=exact_match --corpus=wordnet --model=qwen2_5_coder_14b --task=d2w --runs=1 --demos=1 --queries=10
python -m src.run reverse_dictonnary --lab=inference --func=match_results  --match=exact_match --corpus=wordnet \
--model_name=qwen2_5_coder_14b \
--task=d2w  --runs=3 --demos=1 --queries=23

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --match=semantic --corpus=wordnet --model=qwen2_5_coder_14b --task=d2w --runs=1 --demos=1 --queries=100
python -m src.run reverse_dictonnary --lab=inference --func=match_results  --match=semantic --corpus=wordnet \
--model_name=qwen2_5_coder_14b \
--task=d2w  --runs=3 --demos=1 --queries=23

# ./cmds_shell/eval.sh  to run .sh files


# 2) Analogy
