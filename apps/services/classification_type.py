#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import os
import re
import ast
import json
import time
from pathlib import Path
from typing import Optional, Tuple, Dict, List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, pipeline
import logging

# =========================
#      CONFIG / SETTINGS
# =========================
MODEL_ID = "openai/gpt-oss-20b"
SAVE_PATH = "/home/ncs/wewin/WeAudit-ClassificationService/models"
OUTPUT_PATH = "/home/ncs/wewin/WeAudit-ClassificationService/apps/services/classification_output.txt"
OBJECT_INDEX: Optional[int] = 4  # set to None to auto-detect (1-based index)

FLAG_ID_MAP: Dict[str, int] = {
    "is_greetings_present": 1,
    "is_disclaimer_present": 2,
    "is_closing_present": 3,
    "is_script_adherence_present": 4,
    "is_permission_hold_transfer_present": 5,
    "is_agent_empathy_present": 6,
    "is_agent_clarity_present": 7,
    "is_agent_professionalism_present": 8,
    "is_personal_info_present": 9,
}

PIPE = None
MODEL = None
TOKENIZER = None
_LOAD_LOCK = None

def _get_lock():
    global _LOAD_LOCK
    if _LOAD_LOCK is None:
        import threading
        _LOAD_LOCK = threading.Lock()
    return _LOAD_LOCK

# =========================
#     SUPPORT FUNCTIONS
# =========================
def _compute_max_memory() -> Dict:
    caps: Dict = {"cpu": "48GiB"}
    if torch.cuda.is_available():
        try:
            num = torch.cuda.device_count()
            for i in range(num):
                try:
                    free_b, total_b = torch.cuda.mem_get_info(i)
                    # leave a 2GiB safety margin
                    free_gib = max(0, int((free_b // (1024**3)) - 2))
                    # floor to a reasonable minimum to encourage placement
                    cap_gib = max(8, min(22, free_gib))
                    caps[i] = f"{cap_gib}GiB"
                except Exception:
                    caps[i] = "12GiB"
        except Exception:
            caps[0] = "16GiB"
    return caps

def load_model(model_id: str, save_path: str):
    Path(save_path).mkdir(parents=True, exist_ok=True)
    # Align with MXFP4 dequantization which yields bf16 weights; fallback to fp16 if bf16 not supported
    if torch.cuda.is_available():
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    else:
        dtype = torch.float32
    tokenizer = AutoTokenizer.from_pretrained(model_id, cache_dir=save_path)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    max_mem = _compute_max_memory()
    logging.info(f"[LLM] max_memory caps: {max_mem}")

    load_kwargs = dict(
        cache_dir=save_path,
        torch_dtype=dtype,
        device_map="balanced" if torch.cuda.is_available() else "cpu",
        low_cpu_mem_usage=True,
        offload_folder=str(Path(save_path) / "offload"),
        offload_state_dict=True,
        max_memory=max_mem,
        attn_implementation="sdpa",
        trust_remote_code=True,
    )

    model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
    try:
        model.config.use_cache = False  # reduce KV cache mem during generation
    except Exception:
        pass

    # Keep pipeline for minimal code change, but now reuse singleton
    text_gen_pipeline = pipeline(
        "text-generation",
        model=model,
        tokenizer=tokenizer,
        device_map=load_kwargs["device_map"],
        torch_dtype=dtype,
    )
    return text_gen_pipeline, model, tokenizer

def init_model():
    global PIPE, MODEL, TOKENIZER
    if PIPE is not None and MODEL is not None and TOKENIZER is not None:
        return PIPE, MODEL, TOKENIZER
    lock = _get_lock()
    with lock:
        if PIPE is None or MODEL is None or TOKENIZER is None:
            logging.info(f"[LLM] Loading model {MODEL_ID} ...")
            PIPE, MODEL, TOKENIZER = load_model(MODEL_ID, SAVE_PATH)
            logging.info("[LLM] Model loaded.")
    return PIPE, MODEL, TOKENIZER


def generate_text(pipe, prompt: str, max_tokens: int = 3072):
    # More deterministic -> fewer malformed JSONs, and fewer tokens => less memory
    return pipe(prompt, max_new_tokens=max_tokens, do_sample=False, temperature=0.7)[0]["generated_text"]


# def check_classification_flags(pipe, transcript: str):
#     flags = list(FLAG_ID_MAP.keys())
#     prompt = f"""
# You are a compliance checker. 
# Analyze the following transcript and determine whether each of the classification flags is present. 
# Respond only in strict JSON format with boolean values (true/false) for each flag.

# Transcript:
# \"\"\"{transcript}\"\"\"

# Flags to evaluate:
# {flags}

# Return your answer strictly as JSON  with no extra text.Example:
# {{
#   "is_greetings_present": true,
#   "is_disclaimer_present": false,
#   ...
# }}
#     """
#     raw_output = generate_text(pipe, prompt, max_tokens=3072)
#     # Extract the first {...} block defensively
#     start_idx = raw_output.find('{')
#     end_idx = raw_output.rfind('}') + 1
#     extracted_json = raw_output[start_idx:end_idx] if (start_idx != -1 and end_idx != 0) else ""
#     return raw_output, extracted_json


def check_classification_flags(pipe, transcript: str):
    flags = list(FLAG_ID_MAP.keys())
    prompt = f"""
You are a compliance checker analyzing call center transcripts.

Analyze the following transcript and classify each of the following flags. Your job is to return a strict JSON object with only boolean values (true/false) for each flag.

Transcript:
\"\"\"{transcript}\"\"\"

Classification Flags:
{flags}

### Special Instruction for "is_personal_info_present":
Set "is_personal_info_present": true **only if** there is **any conversation about sharing or asking for**:
- Mobile or landline phone numbers
- OTPs or PINs
- Email addresses
- Aadhar card number or any government ID
- Bank account details (account no, IFSC, UPI ID, card number, etc.)
- Social media handles or links (e.g., WhatsApp, Facebook, Instagram, Telegram, Snapchat, etc.)
- Location/address
- Any form of private identification

Otherwise, set "is_personal_info_present": false.

Return your response as **strict JSON only** with no explanation, no extra text, and in this format:

{{
  "is_greetings_present": true,
  "is_disclaimer_present": false,
  "is_closing_present": true,
  ...
}}

If a flag is not applicable or not mentioned, return it as false.
    """
    raw_output = generate_text(pipe, prompt, max_tokens=3072)
    start_idx = raw_output.find('{')
    end_idx = raw_output.rfind('}') + 1
    extracted_json = raw_output[start_idx:end_idx] if (start_idx != -1 and end_idx != 0) else ""
    return raw_output, extracted_json




def save_results_to_file(output_path: str, raw_output: str, extracted_json: str, parsed_result: str, prediction_time: float):
    outp = Path(output_path)
    outp.parent.mkdir(parents=True, exist_ok=True)  # ✅ ensure dir exists
    with outp.open("w", encoding="utf-8") as f:
        f.write("🔍 Raw Model Output:\n")
        f.write((raw_output or "") + "\n\n")
        f.write("📦 Extracted JSON Block:\n")
        # f.write((extracted_json or "❌ No JSON block found") + "\n\n")
        # f.write("✅ Classification Flags Output:\n")
        # f.write((parsed_result or "❌ Not parsed yet") + "\n\n")
        # f.write(f"⏱️ Prediction Time: {prediction_time:.2f} seconds\n")


def sanitize_to_json(s: str) -> str:
    """
    Convert model-ish dicts / Python-likes into strict JSON.
    Handles:
      - True/False/None -> true/false/null
      - Single quotes -> double quotes
      - Bare keys -> quoted keys
      - Trailing commas
    """
    # Drop obvious truncation artifacts like "..."
    lines = [ln for ln in s.splitlines() if "..." not in ln.strip()]
    s = "\n".join(lines).strip()

    # First, cheap attempt: does it parse as a Python literal?
    try:
        py_obj = ast.literal_eval(s)
        return json.dumps(py_obj, ensure_ascii=False, indent=2)
    except Exception:
        pass

    # Fallback regex cleanups to JSON
    s = re.sub(r'\bTrue\b', 'true', s)
    s = re.sub(r'\bFalse\b', 'false', s)
    s = re.sub(r'\bNone\b', 'null', s)

    # Quote keys that look like identifiers (both start-of-line and inline)
    s = re.sub(r'(?m)^\s*([A-Za-z_][A-Za-z0-9_]*)\s*:', r'"\1":', s)
    s = re.sub(r'(?<!")([A-Za-z_][A-Za-z0-9_]*)\s*:\s', r'"\1": ', s)

    # Single -> double quotes for string values
    s = re.sub(r"\'([^\'\"]*)\'", r'"\1"', s)

    # Remove trailing commas before } or ]
    s = re.sub(r',(\s*[}\]])', r'\1', s)

    # Final strict parse
    obj = json.loads(s)
    return json.dumps(obj, ensure_ascii=False, indent=2)


def extract_json_like_blocks(text: str) -> List[str]:
    # crude but effective: grab any short/long {...} blocks
    return re.findall(r'\{[\s\S]*?\}', text)


def parse_file_for_json(file_path: str, object_index: Optional[int] = None):
    """
    Read the output file, find JSON-like blocks, sanitize & return the first one that parses.
    Returns (cleaned_json_str, json_obj, index) or (None, None, None).
    """
    in_path = Path(file_path)
    # ✅ defensive: if file is missing, create an empty one
    if not in_path.exists():
        in_path.parent.mkdir(parents=True, exist_ok=True)
        in_path.write_text("", encoding="utf-8")

    text = in_path.read_text(encoding="utf-8", errors="replace")
    blocks = extract_json_like_blocks(text)
    if not blocks:
        return None, None, None

    def _try_clean(idx, blk):
        cleaned = sanitize_to_json(blk)  # may raise
        obj = json.loads(cleaned)        # should succeed now
        return cleaned, obj, idx

    if object_index:
        # object_index is 1-based (consistent with your earlier code)
        target = object_index - 1
        if 0 <= target < len(blocks):
            try:
                return _try_clean(object_index, blocks[target])
            except Exception:
                return None, None, None
        return None, None, None

    for idx, blk in enumerate(blocks, start=1):
        try:
            return _try_clean(idx, blk)
        except Exception:
            continue

    return None, None, None


def map_true_flags_to_ids(flag_id_map: Dict[str, int], result_flags: Dict[str, bool]) -> List[int]:
    return [flag_id_map[k] for k, v in result_flags.items() if v]


# =========================
#  HIGH-LEVEL SINGLE CALL
# =========================



def extract_json_from_file(filename, marker="assistantfinal"):
    with open(filename, "r", encoding="utf-8") as f:
        content = f.read()

    # Split at the marker
    parts = content.split(marker, 1)
    if len(parts) < 2:
        return None  # Marker not found

    after_marker = parts[1]

    # Find the JSON block
    match = re.search(r"\{.*?\}", after_marker, re.DOTALL)
    if match:
        json_str = match.group(0)
        try:
            return json.loads(json_str)  # return as dict
        except json.JSONDecodeError:
            return json_str  # return raw text if JSON is broken

    return None



def run_classification_pipeline(transcript: str) -> Tuple[Dict[str, bool], List[int]]:
    """
    Runs the entire classification process and returns:
      (parsed_flags_dict, list_of_true_flag_ids)
    """
    start_time = time.time()

    # 1) Load model
    pipe, _, _ = init_model()

    # 2) Classification
    raw_output, extracted_json = check_classification_flags(pipe, transcript)
    # print(raw_output, "12"*80)

    # 3) Write immediately so the file always exists (parsed JSON comes later)
    save_results_to_file(OUTPUT_PATH, raw_output, extracted_json, parsed_result="", prediction_time=time.time() - start_time)
    sample_data = extract_json_from_file("/home/ncs/wewin/WeAudit-ClassificationService/apps/services/classification_output.txt")
    # print(sample_data, "34"*80)

    # 6) Map True → IDs
    ids = map_true_flags_to_ids(FLAG_ID_MAP, sample_data)
    # print(ids,"56"*80)

    return sample_data, ids


# =========================
#          MAIN
# =========================
if __name__ == "__main__":
    # transcript_text = """क्या मैं आपको होल्ड पर रख सकता हूँ? ग्राहक: हाँ, बिल्कुल। एजेंट: धन्यवाद। आपके खाते की जानकारी मिल गई। आपकी मदद हो गई है। धन्यवाद और शुभ दिन!"""
    transcript_text = """This is sample transcription"""
    flags_dict, flag_ids = run_classification_pipeline(transcript_text)

    print("\nFinal Parsed Flags:\n", json.dumps(flags_dict, indent=2, ensure_ascii=False))
    print("\nTrue Flag IDs:\n", flag_ids)
