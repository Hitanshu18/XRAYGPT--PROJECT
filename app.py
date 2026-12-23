

import os
import io
import re
import uuid
import base64
import torch
import traceback
from collections import OrderedDict
from datetime import datetime
from threading import Lock
from flask import Flask, request, render_template, jsonify, redirect, url_for, flash, send_file
from PIL import Image, UnidentifiedImageError
from dotenv import load_dotenv
from pdf_report import build_radiology_pdf
from localization import (
    LANGUAGE_PROMPTS,
    format_localized_pdf_filename,
    format_localized_receipt_id,
    get_locale,
    normalize_lang,
)

# Import necessary classes from transformers
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
)

load_dotenv() # Load environment variables from .env file

# --- Configuration ---
VLM_MODEL_NAME = os.getenv("VLM_MODEL_NAME", "nathansutton/generate-cxr")
LLAMA_MODEL_NAME = os.getenv("LLM_MODEL_NAME", "Qwen/Qwen2.5-1.5B-Instruct")
_raw_hf_token = os.getenv("HUGGING_FACE_HUB_TOKEN", "").strip()
HF_TOKEN = None if _raw_hf_token in {"", "hf_your_token_here", "your_token_here"} else _raw_hf_token

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}
ALLOWED_CERT_EXTENSIONS = {'pdf', 'png', 'jpg', 'jpeg'}
VLM_SCAN_MAX_TOKENS = 220
LLM_REPORT_MAX_TOKENS = 1000

# --- Global Variables for Model Components ---
vlm_model = None
vlm_processor = None
llama_model = None
llama_tokenizer = None

OFF_TOPIC_REPLY = "This is not related to the generated report. Please ask a question related to the generated report."
GENERATED_PDFS = OrderedDict()
GENERATED_PDFS_LOCK = Lock()
MAX_CACHED_PDFS = 20

# --- Model Loading Functions ---

def load_vlm_model_components():
    """Loads the Vision-Language Model (BLIP) and its processor."""
    global vlm_model, vlm_processor
    try:
        print(f"Loading VLM model ({VLM_MODEL_NAME}) on device: {DEVICE}")
        token_kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
        vlm_dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
        vlm_processor = BlipProcessor.from_pretrained(VLM_MODEL_NAME, **token_kwargs)
        vlm_model = BlipForConditionalGeneration.from_pretrained(
            VLM_MODEL_NAME,
            dtype=vlm_dtype,
            **token_kwargs
        )
        vlm_model.to(DEVICE)
        vlm_model.eval()
        print("VLM Model and Processor loaded successfully.")
    except Exception as e:
        print(f"FATAL: Error loading VLM model components: {e}")
        vlm_model = None
        vlm_processor = None
        raise

def load_llama_model_components():
    """Loads the LLM and tokenizer for report structuring and chat."""
    global llama_model, llama_tokenizer
    try:
        print(f"Loading LLM ({LLAMA_MODEL_NAME}) components on device: {DEVICE}...")
        token_kwargs = {"token": HF_TOKEN} if HF_TOKEN else {}
        if DEVICE.type == "cuda":
            torch_dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        else:
            torch_dtype = torch.float32

        llama_tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_NAME, **token_kwargs)
        llama_model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_NAME,
            dtype=torch_dtype,
            low_cpu_mem_usage=True,
            **token_kwargs
        )
        llama_model.to(DEVICE)
        llama_model.eval()
        print("LLM and Tokenizer loaded successfully.")
    except Exception as e:
        print(f"Error loading LLM components: {e}")
        llama_model = None
        llama_tokenizer = None
        print("WARNING: Chatbot and advanced report generation will be disabled due to loading error.")

# --- Core AI Generation Logic (VLM -> LLM Pipeline) ---

def generate_raw_description_vlm(image_bytes, max_length=150, indication=None):
    """
    Step 1: Use the VLM to generate a raw description of the chest X-ray image.
    Uses the 'indication:' prompt format that nathansutton/generate-cxr was trained on.
    """
    global vlm_model, vlm_processor
    if not all([vlm_model, vlm_processor]):
        raise RuntimeError("VLM model components are not loaded.")

    try:
        with Image.open(io.BytesIO(image_bytes)) as probe_img:
            probe_img.verify()
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        text_prompt = f"indication: {indication.strip()}" if indication and indication.strip() else "indication: "

        with torch.no_grad():
            inputs = vlm_processor(
                images=image,
                text=text_prompt,
                return_tensors="pt",
                truncation=True,
                max_length=128
            ).to(DEVICE)
            if DEVICE.type == "cuda" and "pixel_values" in inputs:
                inputs["pixel_values"] = inputs["pixel_values"].to(dtype=vlm_model.dtype)

            num_beams = 2 if DEVICE.type == "cuda" else 1
            output_ids = vlm_model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=False,
                repetition_penalty=1.3,
                no_repeat_ngram_size=3,
                num_beams=num_beams,
                early_stopping=num_beams > 1
            )

            raw_description = vlm_processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            if raw_description.lower().startswith(text_prompt.lower()):
                return raw_description[len(text_prompt):].strip(" :\n")
            return raw_description

    except UnidentifiedImageError:
        print("Uploaded file is not a valid image.")
        return None
    except Exception as e:
        print(f"Error during VLM generation: {e}\n{traceback.format_exc()}")
        return None


def _generate_llm_reply(messages, max_new_tokens, do_sample=False, temperature=0.6, top_p=0.9):
    """Runs chat-templated generation on the loaded LLM and returns the decoded reply."""
    model_inputs = llama_tokenizer.apply_chat_template(
        messages, add_generation_prompt=True, return_tensors="pt"
    ).to(llama_model.device)
    if isinstance(model_inputs, torch.Tensor):
        model_inputs = {"input_ids": model_inputs}

    prompt_len = model_inputs["input_ids"].shape[-1]
    eot_id = llama_tokenizer.convert_tokens_to_ids("<|eot_id|>")
    terminators = [t for t in (llama_tokenizer.eos_token_id, eot_id) if isinstance(t, int)]

    gen_kwargs = {
        "max_new_tokens": max_new_tokens,
        "eos_token_id": terminators or None,
        "do_sample": do_sample,
        "pad_token_id": llama_tokenizer.eos_token_id,
    }
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    with torch.no_grad():
        outputs = llama_model.generate(**model_inputs, **gen_kwargs)

    response_ids = outputs[0, prompt_len:]
    return llama_tokenizer.decode(response_ids, skip_special_tokens=True).strip()


def _parse_report_sections(structured_text, raw_description, language="en"):
    """Parses tagged sections from LLM output with clean localized fallbacks."""
    L = get_locale(language)
    section_keys = {
        "SIMPLE_EXPLANATION": "simple_explanation",
        "FINDINGS": "findings",
        "IMPRESSION": "impression",
        "RECOMMENDATIONS": "recommendations",
    }
    parsed = {key: "" for key in section_keys.values()}
    pattern = re.compile(r"(?im)^\s*(SIMPLE_EXPLANATION|FINDINGS|IMPRESSION|RECOMMENDATIONS)\s*:\s*")
    matches = list(pattern.finditer(structured_text or ""))

    for idx, match in enumerate(matches):
        label = match.group(1).upper()
        start = match.end()
        end = matches[idx + 1].start() if idx + 1 < len(matches) else len(structured_text)
        content = structured_text[start:end].strip()
        parsed[section_keys[label]] = content

    if not parsed["findings"]:
        parsed["findings"] = raw_description.strip()
    if not parsed["simple_explanation"]:
        parsed["simple_explanation"] = parsed["findings"]
    if not parsed["impression"]:
        parsed["impression"] = parsed["findings"]
    if not parsed["recommendations"]:
        parsed["recommendations"] = L["fallback_rec"]
    return parsed


def structure_report_llm(raw_description, indication=None, max_length=LLM_REPORT_MAX_TOKENS, language="en"):
    """
    Step 2: Convert raw VLM scan description into detailed structured clinical sections
    in the selected language for a 2-page radiology report.
    """
    lang_code = normalize_lang(language)
    lang_name = LANGUAGE_PROMPTS[lang_code]

    global llama_model, llama_tokenizer
    if not all([llama_model, llama_tokenizer]):
        return _parse_report_sections("", raw_description, language=lang_code)

    system_prompt = (
        "You are an expert radiologist preparing a comprehensive 2-page chest X-ray report. "
        "Convert the raw chest X-ray scan observations into a thorough, truthful plain-text report "
        f"using ONLY the provided observations and patient history.\n"
        "STRICT RULES:\n"
        "1. Do NOT invent, guess, or add any disease, measurement, tube, line, or finding that is NOT "
        "supported by the raw scan observations.\n"
        "2. Use NO Markdown formatting (no **, ##, or backticks).\n"
        "3. Keep these EXACT 4 English section markers at the start of each section: "
        "SIMPLE_EXPLANATION:, FINDINGS:, IMPRESSION:, RECOMMENDATIONS:\n"
        f"4. Write ALL text after those 4 markers strictly in {lang_name}.\n"
        "   - SIMPLE_EXPLANATION: 3 to 5 clear sentences in simple, everyday words explaining what the scan shows.\n"
        "   - FINDINGS: Clear bullet points ('- ') covering the anatomical areas observed in the raw scan.\n"
        "   - IMPRESSION: Concise diagnostic conclusion based strictly on the findings.\n"
        "   - RECOMMENDATIONS: Practical clinical correlation and follow-up guidance."
    )

    indication_prefix = f"Patient past health issues / clinical background: '{indication.strip()}'\n" if indication and indication.strip() else ""
    user_prompt = (
        f"{indication_prefix}"
        f"Raw scan observations (translate/adapt faithfully into {lang_name} without adding unverified claims):\n{raw_description}\n\n"
        f"Generate SIMPLE_EXPLANATION:, FINDINGS:, IMPRESSION:, and RECOMMENDATIONS: written strictly in {lang_name}."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        token_cap = min(max(int(max_length), 400), LLM_REPORT_MAX_TOKENS)
        reply = _generate_llm_reply(messages, max_new_tokens=token_cap, do_sample=False)
        return _parse_report_sections(reply, raw_description, language=lang_code)
    except Exception as e:
        print(f"Error during LLM report structuring: {e}\n{traceback.format_exc()}")
        return _parse_report_sections("", raw_description, language=lang_code)


def _format_report_for_display(report_data):
    """Formats the structured report dictionary in the selected language for the web UI and chatbot."""
    L = get_locale(report_data.get("language", "en"))
    patient = report_data["patient"]
    exam = report_data["examination"]
    centre = report_data["diagnostic_centre"]
    rad = report_data["radiologist"]

    return (
        f"{L['simple_heading']}:\n{report_data['simple_explanation']}\n\n"
        f"{L['centre_name']} ({L['address_lbl']}: {centre['address']} | {L['contact_lbl']}: {centre['contact']})\n\n"
        f"{L['patient_sec']}:\n"
        f"{L['full_name']}: {patient['name']} | {L['dob_age']}: {patient['dob']} ({patient['age']}) | "
        f"{L['gender_blood']}: {patient['gender']} / {patient['blood_group']}\n"
        f"{L['phone']}: {patient['phone']} | {L['email']}: {patient['email']}\n"
        f"{L['smoking']}: {patient['smoking_history']} | {L['allergies']}: {patient['allergies']}\n\n"
        f"{L['exam_sec']}:\n"
        f"{L['modality']}: {exam['modality']} | {L['view']}: {exam['view']} | {L['pipeline']}: {exam['scan_engine']}\n"
        f"{L['report_dt_lbl']}: {report_data['report_datetime']} | {L['report_id_lbl']}: {report_data['report_id']}\n\n"
        f"{L['history_sec']}:\n{report_data['clinical_history']}\n"
        f"{L['cert_lbl']}: {report_data['certificate_info']}\n\n"
        f"{L['findings_sec']}:\n{report_data['findings']}\n\n"
        f"{L['impression_sec']}:\n{report_data['impression']}\n\n"
        f"{L['recommendations_sec']}:\n{report_data['recommendations']}\n\n"
        f"{L['rad_sec']} & {L['sig_sec']}:\n"
        f"{L['rad_authority_lbl']}: {rad['name']} ({rad['qualification']})\n"
        f"{L['ver_status_lbl']}: {rad['verification_status']}"
    )


def generate_chest_xray_report(image_bytes):
    """
    Full pipeline: VLM -> LLM
    Returns a clear radiology report with simple summary, FINDINGS, and IMPRESSION.
    """
    raw_description = generate_raw_description_vlm(image_bytes)
    if not raw_description:
        return "Failed to generate description from image."

    sections = structure_report_llm(raw_description)
    return (
        f"IN SIMPLE WORDS:\n{sections['simple_explanation']}\n\n"
        f"FINDINGS:\n{sections['findings']}\n\n"
        f"IMPRESSION:\n{sections['impression']}\n\n"
        f"RECOMMENDATIONS:\n{sections['recommendations']}"
    )


def _is_nonsense_or_clearly_off_topic(question):
    """Detects empty input, keyboard mash/gibberish, or blatantly unrelated requests."""
    q = (question or "").strip()
    if len(q) < 2:
        return True

    # Reject inputs with no alphabetic characters (pure numbers/symbols)
    alpha_chars = [ch for ch in q if ch.isalpha()]
    if len(alpha_chars) < 2:
        return True

    # Check Latin words for keyboard mash / gibberish (allow non-Latin Unicode scripts)
    ascii_words = re.findall(r"[A-Za-z]+", q)
    if ascii_words and len(ascii_words) == len(re.findall(r"[^\W\d_]+", q, re.UNICODE)):
        valid_words = []
        for w in ascii_words:
            wl = w.lower()
            # Reject single word repeated character runs like 'aaaaa' or 'zzzzz'
            if len(wl) >= 4 and len(set(wl)) <= 2:
                return True
            # Reject long consonant-only strings like 'asdfgh' / 'qwrtp' (except known short acronyms)
            if len(wl) >= 5 and not any(v in wl for v in "aeiouy"):
                return True
            if len(wl) >= 2 and (any(v in wl for v in "aeiouy") or wl in {"ct", "pa", "ap", "xr", "tb"}):
                valid_words.append(wl)
        if not valid_words:
            return True

    lower_q = q.lower()
    medical_anchors = (
        "report", "x-ray", "xray", "chest", "lung", "lungs", "heart", "cardiac",
        "finding", "findings", "impression", "conclusion", "recommend", "patient",
        "diagnosis", "doctor", "physician", "radiologist", "pleural", "effusion",
        "pneumonia", "consolidation", "pneumothorax", "atelectasis", "edema", "tube",
        "line", "rib", "spine", "bone", "thorax", "mediastin", "hilum", "hilar",
        "aorta", "diaphragm", "costophrenic", "opacity", "infiltrate", "nodule",
        "normal", "abnormal", "symptom", "cough", "fever", "pain", "breath", "scan",
        "image", "mean", "meaning", "explain", "summary", "summarize", "serious",
        "dangerous", "risk", "worry", "problem", "issue", "condition", "disease",
        "infection", "happen", "simple", "plain", "treat", "treatment", "medicine",
        "medication", "next", "urgent", "emergency", "follow", "translate",
        "hindi", "urdu", "norwegian", "spanish", "language", "age", "gender", "view", "clinic",
        "wrong", "fracture", "tb", "tuberculosis", "cancer", "tumor", "mass",
        "fluid", "water", "air", "swelling", "damage", "healthy", "fine", "okay",
        "ok", "clear", "easy", "critical", "mild", "moderate", "severe", "acute",
        "chronic", "precaution", "precautions", "care", "test", "tests", "checkup",
        "specialist", "hospital", "center", "centre", "date", "name", "tell",
        "details", "advice", "suggest", "suggestion", "understand", "recovery",
        # Hindi / Urdu / Norwegian / Spanish report anchors
        "रिपोर्ट", "एक्स-रे", "फेफड़", "हृदय", "दिल", "निष्कर्ष", "सरल", "गंभीर", "रसीद", "सलाह", "मतलब", "सामान्य",
        "رپورٹ", "ایکس", "پھیپھڑ", "نتیجہ", "آسان", "سفارش", "مطلب", "نارمل",
        "rapport", "røntgen", "lunge", "hjerte", "konklusjon", "enkle", "alvorlig", "anbefaling",
        "informe", "rayos", "pulmon", "corazón", "hallazgo", "impresión", "simples", "recomend", "grave",
    )
    if any(anchor in lower_q for anchor in medical_anchors):
        return False

    off_topic_patterns = (
        r"\b(joke|riddle|poem|song|lyrics|story|recipe|cook|weather|temperature|forecast)\b",
        r"\b(python|javascript|java|html|css|sql|code|program|algorithm)\b",
        r"\b(cricket|football|soccer|movie|actor|actress|game|anime|politics|president|prime minister|capital of)\b",
        r"^\s*\d+\s*[\+\-\*\/x]\s*\d+\s*\??\s*$",
    )
    return any(re.search(pat, lower_q) for pat in off_topic_patterns)


def _is_question_relevant_to_report(question, report_context):
    """Uses a fast deterministic + few-shot LLM gate to reject unrelated/off-topic questions."""
    if _is_nonsense_or_clearly_off_topic(question):
        return False

    lower_q = question.lower()
    direct_anchors = (
        "report", "x-ray", "xray", "chest", "lung", "lungs", "heart", "cardiac",
        "finding", "findings", "impression", "conclusion", "recommend", "patient",
        "diagnosis", "doctor", "physician", "radiologist", "pleural", "effusion",
        "pneumonia", "consolidation", "pneumothorax", "atelectasis", "edema", "tube",
        "line", "rib", "spine", "bone", "thorax", "mediastin", "hilum", "hilar",
        "aorta", "diaphragm", "costophrenic", "opacity", "infiltrate", "nodule",
        "normal", "abnormal", "symptom", "cough", "fever", "pain", "breath", "scan",
        "image", "mean", "meaning", "explain", "summary", "summarize", "serious",
        "dangerous", "risk", "worry", "problem", "issue", "condition", "disease",
        "infection", "happen", "simple", "plain", "treat", "treatment", "medicine",
        "medication", "next", "urgent", "emergency", "follow", "translate",
        "hindi", "urdu", "norwegian", "spanish", "language", "age", "gender", "view", "clinic",
        "wrong", "fracture", "tb", "tuberculosis", "cancer", "tumor", "mass",
        "fluid", "water", "air", "swelling", "damage", "healthy", "fine", "okay",
        "ok", "clear", "easy", "critical", "mild", "moderate", "severe", "acute",
        "chronic", "precaution", "precautions", "care", "test", "tests", "checkup",
        "specialist", "hospital", "center", "centre", "date", "name", "tell",
        "details", "advice", "suggest", "suggestion", "understand", "recovery",
        "रिपोर्ट", "एक्स-रे", "फेफड़", "हृदय", "दिल", "निष्कर्ष", "सरल", "गंभीर", "रसीद", "सलाह", "मतलब", "सामान्य",
        "رپورٹ", "ایکس", "پھیپھڑ", "نتیجہ", "آسان", "سفارش", "مطلب", "نارمل",
        "rapport", "røntgen", "lunge", "hjerte", "konklusjon", "enkle", "alvorlig", "anbefaling",
        "informe", "rayos", "pulmon", "corazón", "hallazgo", "impresión", "simples", "recomend", "grave",
    )
    if any(anchor in lower_q for anchor in direct_anchors):
        return True

    report_tokens = {
        tok for tok in re.findall(r"[a-zA-Z]{4,}", (report_context or "").lower())
        if tok not in {"this", "that", "with", "from", "have", "been", "were", "your", "there", "which", "provided", "none"}
    }
    question_tokens = set(re.findall(r"[a-zA-Z]{4,}", lower_q))
    if report_tokens & question_tokens:
        return True

    gate_messages = [
        {
            "role": "system",
            "content": (
                "Classify whether a user message is related to the chest X-ray medical report. "
                "Reply ONLY with YES or NO.\n"
                "Examples:\n"
                "Message: What is the capital of France? -> NO\n"
                "Message: Who won the match yesterday? -> NO\n"
                "Message: Tell me a joke -> NO\n"
                "Message: What is 15 times 4? -> NO\n"
                "Message: Should I rest or take precautions? -> YES\n"
                "Message: Is everything alright with me? -> YES\n"
                "Message: Can you clarify this? -> YES"
            ),
        },
        {
            "role": "user",
            "content": f"Report:\n{report_context}\n\nMessage: {question}\nReply ONLY YES or NO:",
        },
    ]
    verdict = _generate_llm_reply(gate_messages, max_new_tokens=4, do_sample=False).strip().upper()
    return verdict.startswith("YES")


def generate_chat_response(question, report_context, max_new_tokens=250, language="en"):
    """Generates a strictly report-grounded chat response in the selected UI language."""
    lang_code = normalize_lang(language)
    L = get_locale(lang_code)
    lang_name = LANGUAGE_PROMPTS[lang_code]
    off_topic_reply = L["off_topic"]
    generic_error_message = L["chat_error"]

    global llama_model, llama_tokenizer
    if not llama_model or not llama_tokenizer:
        return generic_error_message

    try:
        if not _is_question_relevant_to_report(question, report_context):
            return off_topic_reply

        system_prompt = (
            "You are a strict radiology report assistant. You MUST ONLY answer questions that are directly "
            "related to the provided chest X-ray report (its findings, impression, simple explanation, "
            "recommendations, patient/examination details, or explaining medical terms mentioned in the report).\n"
            f"If the user's input is nonsense, gibberish, casual chitchat, or NOT related to the generated report, "
            f"reply with ONLY this exact text and nothing else:\n{off_topic_reply}\n\n"
            f"For valid report questions, you MUST write your entire response strictly in {lang_name}, "
            "clearly and concisely in simple words, using ONLY facts present in the report."
        )
        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": f"Generated Radiology Report:\n\n{report_context}\n\nUser Question: {question}"}
        ]

        reply = _generate_llm_reply(messages, max_new_tokens=max_new_tokens, do_sample=False)
        if not reply:
            return off_topic_reply
        if (
            off_topic_reply.lower() in reply.lower()
            or OFF_TOPIC_REPLY.lower() in reply.lower()
            or "not related to the generated report" in reply.lower()
        ):
            return off_topic_reply
        return reply
    except Exception as e:
        print(f"Error during Llama chat generation: {e}\n{traceback.format_exc()}")
        return generic_error_message

# --- Flask Application Setup ---
app = Flask(__name__)
app.secret_key = os.urandom(24)

# --- Load Models on Application Startup ---
print("Loading models on application startup...")
try:
    load_vlm_model_components()
except Exception:
    print(f"FATAL ERROR during VLM model loading. The application may not work correctly.")
load_llama_model_components()

# --- Utility Functions ---
def allowed_file(filename):
    """Checks if the file has an allowed extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def parse_patient_info(filename):
    """Parses a filename to extract patient info. Returns dict or None."""
    try:
        base_name = os.path.splitext(filename)[0]
        parts = base_name.split('-')
        if len(parts) < 4: return None # Need at least view, age, gender, ethnicity
        return {
            'view': parts[-4].upper(),
            'age': int(parts[-3]),
            'gender': parts[-2].capitalize(),
            'ethnicity': parts[-1].capitalize()
        }
    except (IndexError, ValueError) as e:
        print(f"Could not parse patient info from filename '{filename}': {e}")
        return None

def _cache_pdf(report_id, filename, pdf_bytes):
    """Stores generated PDF bytes in a bounded in-memory cache."""
    with GENERATED_PDFS_LOCK:
        GENERATED_PDFS[report_id] = (filename, pdf_bytes)
        while len(GENERATED_PDFS) > MAX_CACHED_PDFS:
            GENERATED_PDFS.popitem(last=False)


# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    """Renders the animated chest X-ray homepage."""
    chatbot_available = bool(llama_model and llama_tokenizer)
    return render_template(
        'home.html',
        chatbot_available=chatbot_available,
        vlm_model_name=VLM_MODEL_NAME,
        llm_model_name=LLAMA_MODEL_NAME,
        device_name=str(DEVICE).upper(),
    )


@app.route('/generate', methods=['GET'])
def generate_page():
    """Renders the report generation and AI chatbot workspace."""
    chatbot_available = bool(llama_model and llama_tokenizer)
    return render_template('index.html', chatbot_available=chatbot_available)


def _calculate_age_from_dob(dob_str, yrs_label="yrs"):
    """Computes age in years from YYYY-MM-DD date string, or returns None."""
    if not dob_str:
        return None
    try:
        dob_dt = datetime.strptime(dob_str.strip(), "%Y-%m-%d").date()
        today = datetime.today().date()
        years = today.year - dob_dt.year - ((today.month, today.day) < (dob_dt.month, dob_dt.day))
        return f"{max(years, 0)} {yrs_label}"
    except ValueError:
        return None


def _process_certificate_upload(cert_file, none_label="None attached"):
    """Validates optional uploaded certificate and returns descriptive summary string."""
    if not cert_file or not cert_file.filename:
        return none_label
    filename = os.path.basename(cert_file.filename.strip())
    ext = filename.rsplit(".", 1)[1].lower() if "." in filename else ""
    if ext not in ALLOWED_CERT_EXTENSIONS:
        raise ValueError("Invalid certificate file type. Please upload PDF, PNG, JPG, or JPEG.")
    cert_bytes = cert_file.read()
    size_kb = max(round(len(cert_bytes) / 1024.0, 1), 0.1)
    return f"{filename} ({ext.upper()}, {size_kb} KB)"


@app.route('/predict', methods=['GET', 'POST'])
def predict():
    """Handles image upload, full multilingual VLM -> LLM pipeline, and 2-page PDF report generation."""
    if request.method == 'GET':
        return redirect(url_for('generate_page'))
    chatbot_available = bool(llama_model and llama_tokenizer)
    language = normalize_lang(request.form.get('language', 'en'))
    L = get_locale(language)
    
    if 'image' not in request.files or not request.files['image'].filename:
        flash('No file selected. Please select an image to upload.', 'warning')
        return redirect(url_for('generate_page'))

    file = request.files['image']
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a PNG, JPG, or JPEG image.', 'danger')
        return redirect(url_for('generate_page'))

    try:
        certificate_info = _process_certificate_upload(request.files.get('medical_certificate'), L["none_attached"])
    except ValueError as cert_err:
        flash(str(cert_err), 'danger')
        return redirect(url_for('generate_page'))

    try:
        image_bytes = file.read()
        past_health_issues = request.form.get('past_health_issues', '').strip()
        indication = past_health_issues or request.form.get('indication', '').strip()
        parsed_info = parse_patient_info(file.filename) or {}

        # Step 1: Get raw description from VLM (no fabricated fallback if invalid/failed)
        raw_description = generate_raw_description_vlm(
            image_bytes,
            max_length=VLM_SCAN_MAX_TOKENS,
            indication=indication
        )
        if not raw_description:
            flash('Could not scan the uploaded X-ray image properly. Please upload a valid chest X-ray PNG or JPG image.', 'danger')
            return redirect(url_for('generate_page'))

        # Step 2: Structure a thorough 1000-token max-length report in the selected language
        sections = structure_report_llm(
            raw_description,
            indication,
            max_length=LLM_REPORT_MAX_TOKENS,
            language=language
        )

        cache_key = uuid.uuid4().hex[:10].upper()
        raw_digits = f"{int(cache_key[:6], 16) % 900000 + 100000}"
        report_id = format_localized_receipt_id(language, raw_digits)
        report_datetime = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

        first_name = request.form.get('first_name', '').strip()
        middle_name = request.form.get('middle_name', '').strip()
        last_name = request.form.get('last_name', '').strip()
        name_parts = [p for p in (first_name, middle_name, last_name) if p]
        patient_name = " ".join(name_parts) if name_parts else L["not_provided"]

        dob = request.form.get('dob', '').strip() or L["not_provided"]
        computed_age = _calculate_age_from_dob(dob, L["yrs"])
        patient_age = computed_age or (f"{parsed_info['age']} {L['yrs']}" if 'age' in parsed_info else L["not_provided"])
        patient_phone = request.form.get('phone', '').strip() or L["not_provided"]
        patient_email = request.form.get('email', '').strip() or L["not_provided"]
        patient_gender = request.form.get('gender', '').strip() or parsed_info.get('gender', L["not_provided"])
        blood_group = request.form.get('blood_group', '').strip() or L["not_provided"]
        smoking_history = request.form.get('smoking_history', '').strip() or L["not_specified"]
        allergies = request.form.get('allergies', '').strip() or L["none_reported"]
        exam_view = request.form.get('exam_view', '').strip() or parsed_info.get('view', L["not_specified"])

        report_data = {
            "language": language,
            "report_id": report_id,
            "report_datetime": report_datetime,
            "diagnostic_centre": {
                "name": L["centre_name"],
                "address": L["centre_address"],
                "contact": "support@xraygpt-radiology.local",
            },
            "patient": {
                "name": patient_name,
                "dob": dob,
                "age": patient_age,
                "gender": patient_gender,
                "phone": patient_phone,
                "email": patient_email,
                "blood_group": blood_group,
                "smoking_history": smoking_history,
                "allergies": allergies,
            },
            "examination": {
                "modality": L["modality_val"],
                "view": exam_view,
                "scan_engine": L["pipeline_val"],
            },
            "clinical_history": past_health_issues or L["none_reported"],
            "certificate_info": certificate_info,
            "simple_explanation": sections["simple_explanation"],
            "findings": sections["findings"],
            "impression": sections["impression"],
            "recommendations": sections["recommendations"],
            "radiologist": {
                "name": L["rad_authority_val"],
                "qualification": L["rad_qual_val"],
                "verification_status": L["ver_status_val"],
            },
        }

        pdf_bytes = build_radiology_pdf(report_data, image_bytes)
        pdf_filename = format_localized_pdf_filename(language, report_id)
        _cache_pdf(cache_key, pdf_filename, pdf_bytes)
        pdf_download_url = url_for('download_report', report_id=cache_key)

        final_report = _format_report_for_display(report_data)
        image_data = base64.b64encode(image_bytes).decode('utf-8')
        patient_info_display = {
            'name': patient_name,
            'view': exam_view,
            'age': patient_age,
            'gender': patient_gender,
            'phone': patient_phone,
            'report_id': report_id,
        }

        return render_template('index.html',
                               report=final_report,
                               simple_summary=sections["simple_explanation"],
                               image_data=image_data,
                               patient_info=patient_info_display,
                               chatbot_available=chatbot_available,
                               pdf_download_url=pdf_download_url,
                               pdf_filename=pdf_filename,
                               auto_download_pdf=True,
                               report_language=language)

    except Exception as e:
        print(f"An unexpected error occurred during prediction: {e}\n{traceback.format_exc()}")
        flash('An unexpected server error occurred. Please try again.', 'danger')
        return redirect(url_for('generate_page'))


@app.route('/download-report/<report_id>', methods=['GET'])
def download_report(report_id):
    """Downloads a previously generated radiology PDF report."""
    with GENERATED_PDFS_LOCK:
        entry = GENERATED_PDFS.get(report_id)
    if not entry:
        flash('PDF report expired or not found. Please generate the report again.', 'warning')
        return redirect(url_for('generate_page'))

    filename, pdf_bytes = entry
    return send_file(
        io.BytesIO(pdf_bytes),
        mimetype='application/pdf',
        as_attachment=True,
        download_name=filename
    )

@app.route('/chat', methods=['POST'])
def chat():
    """Handles chat requests in the selected language."""
    if not llama_model or not llama_tokenizer:
        return jsonify({"error": "Chatbot is not available."}), 503
        
    data = request.get_json()
    if not data or 'question' not in data or 'report_context' not in data:
        return jsonify({"error": "Invalid request."}), 400
        
    try:
        language = normalize_lang(data.get('language', 'en'))
        answer = generate_chat_response(data['question'], data['report_context'], language=language)
        return jsonify({"answer": answer})
    except Exception as e:
        print(f"An unexpected error occurred in /chat endpoint: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "An internal error occurred while generating the chat response."}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=False, use_reloader=False)
