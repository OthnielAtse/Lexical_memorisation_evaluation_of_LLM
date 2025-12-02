# 1) Reverse Dictionnary
#python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model=llama2_13b --task=d2w --runs=1 --demos=1 --queries=10
python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet \
--model=llama2_13b \
--task=d2w  --runs=1 --demos=1 --queries=20 

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --match=exact_match --corpus=wordnet --model=llama2_13b --task=d2w --runs=1 --demos=1 --queries=10
python -m src.run reverse_dictonnary --lab=inference --func=match_results  --match=exact_match --corpus=wordnet \
--model=llama2_13b \
--task=d2w  --runs=1 --demos=1 --queries=20 

# python -m src.run reverse_dictonnary --lab=inference --func=match_results --match=semantic --corpus=wordnet --model=llama2_13b --task=d2w --runs=1 --demos=1 --queries=100
python -m src.run reverse_dictonnary --lab=inference --func=match_results  --match=semantic --corpus=wordnet \
--model=llama2_13b \
--task=d2w  --runs=1 --demos=1 --queries=20 

# ./cmds_shell/eval.sh  to run .sh files


# 2) Analogy
