import gc
import re
import json
from config import Config
from prompts import GPTOSS_SYSTEM, GPTOSS_USER_TEMPLATE
from schema import ECGFindings
def _clean_gptoss_output(text: str) -> str:
    if "<|channel|>final<|message|>" in text:
        text=text.split("<|channel|>final<|message|>")[-1]
    text=re.sub(r"<\|[a-z_]+\|>", "", text)
    return text.strip()

def _build_messages(findings: ECGFindings, patient_context: str, reasoning: str):
    system =GPTOSS_SYSTEM.format(reasoning=reasoning)
    user=GPTOSS_USER_TEMPLATE.format(patient_context=patient_context or "none provided",findings_json=findings.to_prompt_block())
    return system, user

class LlamaCppReportGenerator:
    def __init__(self, cfg=Config):
        self.cfg=cfg
        self.llm=None
    def load(self):
        from llama_cpp import Llama
        import os
        if not os.path.exists(self.cfg.gptoss_gguf_path):
            raise FileNotFoundError(f"GGUF file not found: {self.cfg.gptoss_gguf_path}\n")
        self.llm=Llama(
            model_path=self.cfg.gptoss_gguf_path,
            n_ctx=self.cfg.gptoss_n_ctx,
            n_threads=self.cfg.gptoss_n_threads,
            n_gpu_layers=0,
            use_mmap=True,
            verbose=False,)
        print("GPT-OSS loaded.")
    def generate(self, findings: ECGFindings, patient_context: str="") -> str:
        if self.llm is None:
            raise RuntimeError("Call load() before generate().")
        system, user=_build_messages(findings, patient_context, self.cfg.gptoss_reasoning)
        resp=self.llm.create_chat_completion(
            messages=[
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            max_tokens=self.cfg.gptoss_max_new_tokens,
            temperature=self.cfg.gptoss_temperature,
        )
        content=resp["choices"][0]["message"]["content"]
        return _clean_gptoss_output(content)

    def unload(self):
        print("[Stage 2] Unloading GPT-OSS...")
        del self.llm
        self.llm=None
        gc.collect()

class TransformersReportGenerator:
    def __init__(self, cfg=Config):
        self.cfg=cfg
        self.model=None
        self.tokenizer=None
    def load(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer
        self.tokenizer=AutoTokenizer.from_pretrained(self.cfg.gptoss_model_id)
        self.model=AutoModelForCausalLM.from_pretrained(
            self.cfg.gptoss_model_id,
            torch_dtype="auto",
            device_map=self.cfg.gptoss_device_map,)
        self.model.eval()
        self._torch=torch
    def generate(self, findings: ECGFindings, patient_context: str="")->str:
        if self.model is None:
            raise RuntimeError("Call load() before generate().")
        system, user=_build_messages(findings, patient_context, self.cfg.gptoss_reasoning)
        messages=[
            {"role": "system", "content": system},
            {"role": "user", "content": user},
        ]
        inputs=self.tokenizer.apply_chat_template(
            messages,
            add_generation_prompt=True,
            return_tensors="pt",
            return_dict=True,
            reasoning_effort=self.cfg.gptoss_reasoning,).to(self.model.device)
        input_len=inputs["input_ids"].shape[-1]
        print("[Stage 2] Generating report...")
        with self._torch.inference_mode():
            generation=self.model.generate(
                **inputs,
                max_new_tokens=self.cfg.gptoss_max_new_tokens,
                temperature=self.cfg.gptoss_temperature,
                do_sample=self.cfg.gptoss_temperature > 0,
            )
        generated=generation[0][input_len:]
        text=self.tokenizer.decode(generated, skip_special_tokens=False)
        return _clean_gptoss_output(text)

    def unload(self):
        del self.model
        del self.tokenizer
        self.model=None
        self.tokenizer=None
        gc.collect()
        if self._torch.cuda.is_available():
            self._torch.cuda.empty_cache()

def make_report_generator(cfg=Config):
    if cfg.gptoss_backend=="llamacpp":
        return LlamaCppReportGenerator(cfg)
    if cfg.gptoss_backend=="transformers":
        return TransformersReportGenerator(cfg)
    raise ValueError(f"Unknown gptoss_backend: {cfg.gptoss_backend}")