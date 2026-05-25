import gc
import torch
from transformers import (AutoModelForImageTextToText,AutoProcessor,BitsAndBytesConfig)
from config import Config
from prompts import MEDGEMMA_SYSTEM, MEDGEMMA_USER
from schema import ECGFindings, parse_findings

class MedGemmaAnalyzer:
    def __init__(self,cfg=Config):
        self.cfg=cfg
        self.model=None
        self.processor=None
    def load(self):
        model_kwargs={"torch_dtype": self.cfg.medgemma_dtype,"device_map": self.cfg.medgemma_device_map,}
        if self.cfg.medgemma_use_4bit:
            # 4-bit quantisation not on cpu but on aws
            model_kwargs["quantization_config"]=BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,)
        self.processor=AutoProcessor.from_pretrained(self.cfg.medgemma_model_id)
        self.model=AutoModelForImageTextToText.from_pretrained(self.cfg.medgemma_model_id, **model_kwargs)
        self.model.eval()
        print("MedGemma loaded.")

    def analyze(self, image, patient_context: str="")->ECGFindings:
        if self.model is None:
            raise RuntimeError("Call load() before analyze().")
        messages=[
            {
                "role": "system",
                "content": [{"type": "text", "text": MEDGEMMA_SYSTEM}],
            },
            {
                "role": "user",
                "content": [
                    {"type": "text",
                     "text": MEDGEMMA_USER.format(context=patient_context or "none")},
                    {"type": "image", "image": image},
                ],
            },
        ]
        inputs=self.processor.apply_chat_template(messages,
            add_generation_prompt=True,
            tokenize=True,
            return_dict=True,
            return_tensors="pt",).to(self.model.device, dtype=self.cfg.medgemma_dtype)
        input_len=inputs["input_ids"].shape[-1]
        with torch.inference_mode():
            generation=self.model.generate(**inputs,max_new_tokens=self.cfg.medgemma_max_new_tokens,do_sample=False)
        generated=generation[0][input_len:]
        text=self.processor.decode(generated, skip_special_tokens=True)
        return parse_findings(text)
    def unload(self):
        del self.model
        del self.processor
        self.model=None
        self.processor=None
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()