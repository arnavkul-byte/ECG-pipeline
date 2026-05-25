import json
import os
from datetime import datetime
from config import Config
from preprocess import load_and_preprocess
from schema import ECGFindings
from stage1_medgemma import MedGemmaAnalyzer
from stage2_gptoss import make_report_generator

def _save_outputs(report_md: str, findings: ECGFindings,patient_context: str, image_path: str, cfg=Config)->str:
    stamp=datetime.now().strftime("%Y%m%d_%H%M%S")
    out_dir=os.path.join(cfg.output_dir,stamp)
    os.makedirs(out_dir, exist_ok=True)
    md_path=os.path.join(out_dir, "ecg_report.md")
    with open(md_path, "w", encoding="utf-8") as f:#.md file
        f.write(f"*Generated: {stamp} | Source image:{os.path.basename(image_path)}*\n\n")
        f.write(f"*Patient context: {patient_context or 'none'}*\n\n")
        f.write(report_md)

    json_path=os.path.join(out_dir,"ecg_findings.json")#json
    with open(json_path,"w",encoding="utf-8") as f:
        json.dump(findings.model_dump(),f,indent=2)
    print(f"Report saved to: {md_path}\n")
    print(f"Findings saved to: {json_path}")
    return md_path

def run_pipeline(image_path: str,patient_context: str = "",cfg=Config):
    if not os.path.exists(image_path):
        raise FileNotFoundError(f"Image not found: {image_path}")
    image=load_and_preprocess(image_path)
    analyzer=MedGemmaAnalyzer(cfg)
    analyzer.load()
    findings=analyzer.analyze(image, patient_context)
    analyzer.unload()#free resouceafter medgemma inference so oss can laod
    if not findings.parse_ok:
        print("Json parsing failed for medgemma")
    print(findings.to_prompt_block())
    generator=make_report_generator(cfg)
    generator.load()
    report_md=generator.generate(findings, patient_context)
    generator.unload()
    md_path=_save_outputs(report_md, findings,patient_context,image_path,cfg)
    return {"report_markdown":report_md,"findings": findings,"report_path":md_path}