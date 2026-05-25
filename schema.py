import json
import re
from typing import List, Optional
from pydantic import BaseModel, Field
#This section has lots of optional fields since the vision model may not be able to determine all of them from the image
# and we want to be tolerant of partial outputs.
class ECGFindings(BaseModel):
    image_quality: Optional[str]=None
    heart_rate_bpm: Optional[float]=None
    rhythm: Optional[str]=None
    pr_interval_ms: Optional[float]=None
    qrs_duration_ms: Optional[float]=None
    qt_interval_ms: Optional[float]=None
    qtc_ms: Optional[float]=None
    electrical_axis: Optional[str]=None
    p_wave: Optional[str] = None
    qrs_morphology: Optional[str]=None
    st_segment: Optional[str]=None
    t_wave: Optional[str]=None
    intervals_comment: Optional[str]=None
    abnormal_findings: List[str]=Field(default_factory=list)
    preliminary_observation: Optional[str]=None
    confidence: Optional[str]=None
    parse_ok: bool=True
    raw_model_output: Optional[str]=None
    def to_prompt_block(self) -> str:
        data = self.model_dump(exclude={"parse_ok", "raw_model_output"})
        return json.dumps(data, indent=2)

def _coerce_str_list(value) -> List[str]:
    if value is None:
        return []
    if isinstance(value, str):
        return [value] if value.strip() else []
    if isinstance(value, list):
        return [str(v) for v in value]
    return [str(value)]


def parse_findings(text: str) -> ECGFindings:
    raw = (text or "").strip()
    match = re.search(r"\{.*\}", raw, re.DOTALL)
    if not match:
        return ECGFindings(
            parse_ok=False,
            raw_model_output=raw,
            preliminary_observation="Vision model did not return JSON output.")
    try:
        data=json.loads(match.group(0))
    except json.JSONDecodeError:
        return ECGFindings(
            parse_ok=False,
            raw_model_output=raw,
            preliminary_observation="Vision model returned invalid JSON.")
    if not isinstance(data, dict):
        return ECGFindings(parse_ok=False,raw_model_output=raw)
    if "abnormal_findings" in data:
        data["abnormal_findings"] = _coerce_str_list(data["abnormal_findings"])
    known={k: data[k] for k in ECGFindings.model_fields if k in data}
    try:
        findings=ECGFindings(**known)
        findings.raw_model_output=raw
        return findings
    except Exception:
        safe={}
        for k,v in known.items():
            try:
                ECGFindings(**{k: v})
                safe[k] = v
            except Exception:
                continue
        findings = ECGFindings(**safe)
        findings.parse_ok = False
        findings.raw_model_output = raw
        return findings