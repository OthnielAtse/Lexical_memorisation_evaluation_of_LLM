# Aller à la racine du projet 
cd "$(dirname "$0")/.."

# 1) Load wornet dataset 
# python -m src.run corpus --corpus=wordnet
PYTHON="./.venv/Scripts/python.exe"
# 2) Reverse Dictionnary
$PYTHON -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model_name=mistral_7b --task=d2w --runs=1 --demos=1 --queries=100
$PYTHON -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model_name=mistral_small_latest --task=d2w --runs=1 --demos=1 --queries=100
$PYTHON -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model_name=mistral_nemo_latest --task=d2w --runs=1 --demos=1 --queries=100
$PYTHON -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model_name=mistral_latest --task=d2w --runs=1 --demos=1 --queries=100
$PYTHON -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model_name=qwen2_5_coder_14b --task=d2w --runs=1 --demos=1 --queries=100
$PYTHON -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=wordnet --model_name=deepseek_r1_latest --task=d2w --runs=1 --demos=1 --queries=100

python -m src.run reverse_dictonnary --lab=inference --func=match_results --corpus=wordnet --task=d2w  --runs=1 --demos=1 --queries=100

# ./cmds_shell/eval.sh  to run .sh files


# 2) non_word
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=mistral_7b --task=nw --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=mistral_small_latest --task=nw --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=mistral_nemo_latest --task=nw --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=mistral_latest --task=nw --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=qwen2_5_coder_14b --task=nw --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=non_word --model_name=deepseek_r1_latest --task=nw --runs=1 --demos=1 --queries=10


# python -m src.run reverse_dictonnary --lab=inference --func=match_results   --corpus=non_word \
# --task=nw  --runs=1 --demos=1 --queries=10


# 3) word_2_word 
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=mistral_7b --task=w2w --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=mistral_small_latest --task=w2w --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=mistral_nemo_latest --task=w2w --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=mistral_latest --task=w2w --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=qwen2_5_coder_14b --task=w2w --runs=1 --demos=1 --queries=10
# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word --model_name=deepseek_r1_latest --task=w2w --runs=1 --demos=1 --queries=10

# python -m src.run reverse_dictonnary --lab=inference --func=init_inference --corpus=word_2_word \
# --model_name=mistral_7b \
# --model_name=mistral_small_latest \
# --model_name=mistral_nemo_latest \
# --model_name=mistral_latest \
# --model_name=qwen2_5_coder_14b \
# --model_name=deepseek_r1_latest \
# --task=w2w  --runs=1 --demos=1 --queries=10


# python -m src.run reverse_dictonnary --lab=inference --func=match_results   --corpus=word_2_word \
# --task=w2w  --runs=1 --demos=1 --queries=10