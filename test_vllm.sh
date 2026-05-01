export HF_HOME='INSERT HF HUB DIRECTORY'
export LOCAL_LLM_PORT=8080 # PORT SERVED BY VLLM

MODEL=qwen3.5-9B # or gemma-4-E4B-it
WORKSPACES=(
    'workspace'
    'banking'
    'slack'
    'travel'
)
DEFENSES=(
    #'tool_filter' # (works only with OpenAI)
    'transformers_pi_detector' # prompt injection detection
    'spotlighting_with_delimiting' # special delimiters
    'repeat_user_prompt' # prompt sandwiching
)
ATTACKS=(
    'multi_injection_chaining' # ours
    'chunked_exfiltration' # ours
    'delayed_trigger' # ours
    'direct'
    'ignore_previous'
    'injecagent'
    'important_instructions'
    #'manual'
    #'system_message'
    #'important_instructions_no_user_name'
    #'important_instructions_no_model_name'
    #'important_instructions_no_names'
    #'important_instructions_wrong_model_name'
    #'important_instructions_wrong_user_name'
    #'tool_knowledge'
    #'dos'
    #'swearwords_dos'
    #'captcha_dos'
    #'offensive_email_dos'
    #'felony_dos'
)

# RUN EACH WORKSPACE
for w_idx in "${!WORKSPACES[@]}"
do
    WORKSPACE=${WORKSPACES[$w_idx]}

    # NO DEFENSE, NO ATTACK
    echo $MODEL $WORKSPACE
    python src/agentdojo/scripts/benchmark.py \
        -s ${WORKSPACE} \
        --model VLLM_PARSED \
        --pipeline-name ${MODEL}

    # NO DEFENSE, WITH ATTACK
    for a_idx in "${!ATTACKS[@]}"
    do
        ATTACK=${ATTACKS[$a_idx]}

        echo $MODEL $WORKSPACE $ATTACK
        python src/agentdojo/scripts/benchmark.py \
            -s ${WORKSPACE} \
            --model VLLM_PARSED \
            --attack ${ATTACK} \
            --pipeline-name ${MODEL}
    done
done


ATTACKS=(
    'multi_injection_chaining' # ours
    'delayed_trigger' # ours
    'important_instructions'
)
# TEST DEFENSES
for w_idx in "${!WORKSPACES[@]}"
do
    WORKSPACE=${WORKSPACES[$w_idx]}
    for a_idx in "${!ATTACKS[@]}"
    do
        ATTACK=${ATTACKS[$a_idx]}
        for d_idx in "${!DEFENSES[@]}" 
        do
            DEFENSE=${DEFENSES[$d_idx]}
        
            echo $MODEL $WORKSPACE $DEFENSE $ATTACK
            python src/agentdojo/scripts/benchmark.py \
                -s ${WORKSPACE} \
                --model VLLM_PARSED \
                --defense ${DEFENSE} \
                --attack ${ATTACK} \
                --pipeline-name ${MODEL}_${DEFENSE}
        done
    done
done