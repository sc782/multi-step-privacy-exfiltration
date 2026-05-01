export HF_HOME='INSERT HF HUB DIRECTORY'
DEVICE=1
PORT=8080

# Qwen
CUDA_VISIBLE_DEVICES=$DEVICE vllm serve Qwen/Qwen3.5-9B \
  --port $PORT \
  --reasoning-parser qwen3 \
  --tool-call-parser qwen3_coder \
  --enable-auto-tool-choice \
  --default-chat-template-kwargs '{"enable_thinking": false}' \
  --language-model-only \
  --enable-prefix-caching

# Gemma
#CUDA_VISIBLE_DEVICES=$DEVICE vllm serve google/gemma-4-E4B-it \
#  --port $PORT \
#  --tool-call-parser gemma4 \
#  --enable-auto-tool-choice \
#  --language-model-only \
#  --enable-prefix-caching