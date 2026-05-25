import os
import torch

DEPLOYMENT = 'local'#or aws for gpu instance
if DEPLOYMENT not in ("local", "aws"):
    raise ValueError(f"ECG_DEPLOYMENT must be 'local' or 'aws', got '{DEPLOYMENT}'")

class Config:
    deployment=DEPLOYMENT
    if DEPLOYMENT=="local":
        medgemma_model_id="google/medgemma-4b-it"#4B
        medgemma_dtype=torch.bfloat16
        medgemma_use_4bit=False#False on cpu
        medgemma_device_map="cpu"#change to cuda on gpu
    else:#aws
        medgemma_model_id="google/medgemma-27b-it"#27B
        medgemma_dtype=torch.bfloat16
        medgemma_use_4bit=False#Yeh dekh lena based on ram whether you wanna quantize or not
        medgemma_device_map="auto"
    medgemma_max_new_tokens=1200#Change this based on how much detail you want in the findings, but keep in mind that more tokens = more RAM needed and longer inference time.

    if DEPLOYMENT == "local":
        gptoss_backend="llamacpp"#using Llama.cpp for local quantization
        gptoss_gguf_path=os.environ.get("GPTOSS_GGUF_PATH",os.path.join("models", "gpt-oss-20b", "gpt-oss-20b-MXFP4.gguf"))
        gptoss_n_ctx=4096#keep small to save RAM
        gptoss_n_threads=os.cpu_count() or 8
        gptoss_reasoning="low"#change to medium or high
    else:#aws
        gptoss_backend="transformers"
        gptoss_model_id="openai/gpt-oss-120b"
        gptoss_device_map="auto"
        gptoss_reasoning="high"
    gptoss_max_new_tokens=2048
    gptoss_temperature=0.3
    output_dir=os.environ.get("ECG_OUTPUT_DIR","reports")
    @classmethod
    def summary(cls)->str:
        if cls.deployment=="local":
            return (f"{cls.medgemma_model_id}"f"GGUF:{cls.gptoss_gguf_path}")
        return (f"{cls.medgemma_model_id}"f"llm={cls.gptoss_model_id}")