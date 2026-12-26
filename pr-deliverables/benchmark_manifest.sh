benchmark_file_hash() {
    if [[ -f "$1" ]]; then
        sha256sum "$1" | cut -d' ' -f1
    else
        printf 'null'
    fi
}

benchmark_can_reuse() {
    local path="$1"
    local mode="$2"
    local corpus="$3"
    local batch="$4"
    local seed="$5"
    local num_prompts="$6"
    local hot_rounds="$7"
    local history_offset="$8"
    [[ "$RESUME" == "1" && -f "$path" ]] || return 1
    [[ -z "$(git -C "$ROOT/vllm-pr-main" status --porcelain)" ]] || return 1

    local code_sha script_sha vllm_version device_name code_path
    local python_version dependency_manifest
    local target_config target_index draft_config draft_index dataset_manifest
    local target_model draft_model
    target_model=${TARGET_MODEL:-$ROOT/models/Qwen3-4B-FP8}
    draft_model=${DRAFT_MODEL:-$ROOT/models/Qwen3-4B-DFlash-b16}
    code_sha=$(git -C "$ROOT/vllm-pr-main" rev-parse HEAD)
    script_sha=$(sha256sum "$ROOT/h20_validation/benchmark_splice.py" | cut -d' ' -f1)
    vllm_version=$("$PY" -c 'import vllm; print(vllm.__version__)')
    python_version=$("$PY" -c 'import sys; print(sys.version)')
    dependency_manifest=$("$PY" -c 'import hashlib,json; from importlib.metadata import distributions; manifest=json.dumps({d.metadata["Name"].lower():d.version for d in distributions()},sort_keys=True); print(hashlib.sha256(manifest.encode()).hexdigest())')
    code_path=$("$PY" -c 'import vllm; print(vllm.__file__)')
    device_name=$(nvidia-smi --query-gpu=name --format=csv,noheader | cut -d, -f1)
    target_config=$(benchmark_file_hash "$target_model/config.json")
    target_index=$(benchmark_file_hash "$target_model/model.safetensors.index.json")
    draft_config=$(benchmark_file_hash "$draft_model/config.json")
    draft_index=$(benchmark_file_hash "$draft_model/model.safetensors.index.json")
    dataset_manifest=$("$PY" -c 'import hashlib,json,sys; print(hashlib.sha256(json.dumps({name: hashlib.sha256(open(path,"rb").read()).hexdigest() for name,path in zip(sys.argv[1::2],sys.argv[2::2])},sort_keys=True).encode()).hexdigest())' \
        blazedit "$ROOT/data/blazedit_5k/data/train-00000-of-00001-cd50d93ebdf7cd84.parquet" \
        speed_coding "$ROOT/data/speed_bench/qualitative/test-00000-of-00001.parquet" \
        speed_rag "$ROOT/data/speed_bench/qualitative/test-00000-of-00001.parquet")
    [[ "$history_offset" == "-1" ]] && history_offset=null

    "$PY" "$ROOT/h20_validation/validate_benchmark_result.py" "$path" \
        --expected "run_id=$RUN_ID" \
        --expected "code_sha=$code_sha" \
        --expected "code_dirty=false" \
        --expected "code_diff_sha256=e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855" \
        --expected "code_path=$code_path" \
        --expected "script_sha256=$script_sha" \
        --expected "vllm_version=$vllm_version" \
        --expected "python_version=$python_version" \
        --expected "dependency_manifest_sha256=$dependency_manifest" \
        --expected "device_name=$device_name" \
        --expected "target_config_sha256=$target_config" \
        --expected "target_index_sha256=$target_index" \
        --expected "draft_config_sha256=$draft_config" \
        --expected "draft_index_sha256=$draft_index" \
        --expected "dataset_manifest_sha256=$dataset_manifest" \
        --expected "family=dflash" \
        --expected "mode=$mode" \
        --expected "model=$target_model" \
        --expected "draft_model=$draft_model" \
        --expected "target_revision=null" \
        --expected "draft_revision=null" \
        --expected "temperature=0.8" \
        --expected "top_p=1.0" \
        --expected "top_k=-1" \
        --expected "ignore_eos=false" \
        --expected "max_tokens=384" \
        --expected "prefix_len=1" \
        --expected "corpus_tokens=$corpus" \
        --expected "num_prompts=$num_prompts" \
        --expected "prompt_offset=0" \
        --expected "history_offset=$history_offset" \
        --expected "seed_base=$seed" \
        --expected "batch_size=$batch" \
        --expected "max_model_len=3072" \
        --expected "gpu_memory_utilization=0.98" \
        --expected "num_speculative_tokens=15" \
        --expected "warmup_wave=true" \
        --expected "hot_rounds=$hot_rounds" \
        --expected "measurement_waves_per_dataset=$((hot_rounds + 1))" \
        --expected "dataset_count=3"
}
