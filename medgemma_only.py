import argparse
import gc
import os
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor
from config import Config
from preprocess import load_and_preprocess

_SYSTEM = (
    "You are a board-certified cardiologist with expertise in electrocardiography. "
    "You are shown a 12-lead ECG image. Examine the tracing systematically and write "
    "a structured clinical ECG report in Markdown. Report only objective findings that "
    "are visible in the image. Never invent or estimate measurements you cannot read. "
    "Always include a limitations section stating this is an AI-generated draft that "
    "requires review by a licensed physician before any clinical use."
)

_USER = (
    "Write a complete structured ECG report from this image using these numbered sections:\n"
    "1. Patient & Study Information\n"
    "2. Technical Quality\n"
    "3. Measurements (rate, PR, QRS, QT/QTc, axis)\n"
    "4. Rhythm Analysis\n"
    "5. Waveform Morphology (P wave, QRS, ST segment, T wave)\n"
    "6. Interpretation\n"
    "7. Clinical Correlation & Suggested Next Steps\n"
    "8. Limitations & Disclaimer\n"
    "Output the report in clean Markdown."
)
def generate_report(model, processor, image, cfg=Config) -> str:
    messages = [
        {
            "role": "system",
            "content": [{"type": "text", "text": _SYSTEM}],
        },
        {
            "role": "user",
            "content": [
                {"type": "text", "text": _USER},
                {"type": "image", "image": image},
            ],
        },
    ]
    inputs = processor.apply_chat_template(
        messages,
        add_generation_prompt=True,
        tokenize=True,
        return_dict=True,
        return_tensors="pt",).to(model.device, dtype=cfg.medgemma_dtype)
    input_len = inputs["input_ids"].shape[-1]
    with torch.inference_mode():
        generation = model.generate(
            **inputs,
            max_new_tokens=cfg.medgemma_max_new_tokens,
            do_sample=False,
        )
    generated = generation[0][input_len:]
    return processor.decode(generated, skip_special_tokens=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="ECG image → MedGemma clinical report")
    parser.add_argument("--images", nargs="+", required=True, metavar="IMG",help="One or more ECG image paths")
    parser.add_argument("--output-dir", default=None, metavar="DIR",help="Save each report as <stem>_report.md in this directory")
    args = parser.parse_args()
    processor = AutoProcessor.from_pretrained(Config.medgemma_model_id)
    model = AutoModelForImageTextToText.from_pretrained(
        Config.medgemma_model_id,
        torch_dtype=Config.medgemma_dtype,
        device_map=Config.medgemma_device_map,)
    model.eval()
    if args.output_dir:
        os.makedirs(args.output_dir, exist_ok=True)
    for image_path in args.images:
        try:
            image = load_and_preprocess(image_path)
            report = generate_report(model, processor, image)
            print(report)
            if args.output_dir:
                stem = os.path.splitext(os.path.basename(image_path))[0]
                out_path = os.path.join(args.output_dir, f"{stem}_report.md")
                with open(out_path, "w", encoding="utf-8") as fh:
                    fh.write(report)
                print(f"Saved → {out_path}")
        except Exception as exc:
            print(f"  ERROR: {exc}")
    del model, processor
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()

if __name__ == "__main__":
    main()