

import os
import io
import base64
import random
import torch
import traceback
from flask import Flask, request, render_template, jsonify, redirect, url_for, flash
from PIL import Image
from dotenv import load_dotenv

# Import necessary classes from transformers
from transformers import (
    BlipForConditionalGeneration,
    BlipProcessor,
    AutoModelForCausalLM,
    AutoTokenizer,
)

load_dotenv() # Load environment variables from .env file

# --- Configuration ---
VLM_MODEL_NAME = "nathansutton/generate-cxr"
LLAMA_MODEL_NAME = "meta-llama/Meta-Llama-3.1-8B-Instruct"
HF_TOKEN = os.getenv("HUGGING_FACE_HUB_TOKEN")

if not HF_TOKEN:
    print("Warning: HUGGING_FACE_HUB_TOKEN environment variable not set. Llama model download might fail.")

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

# --- Global Variables for Model Components ---
vlm_model = None
vlm_processor = None
llama_model = None
llama_tokenizer = None

# --- Model Loading Functions ---

def load_vlm_model_components():
    """Loads the Vision-Language Model (BLIP) and its processor."""
    global vlm_model, vlm_processor
    try:
        print(f"Loading VLM model ({VLM_MODEL_NAME}) on device: {DEVICE}")
        vlm_processor = BlipProcessor.from_pretrained(VLM_MODEL_NAME)
        vlm_model = BlipForConditionalGeneration.from_pretrained(VLM_MODEL_NAME)
        vlm_model.to(DEVICE)
        vlm_model.eval()
        print("VLM Model and Processor loaded successfully.")
    except Exception as e:
        print(f"FATAL: Error loading VLM model components: {e}")
        vlm_model = None
        vlm_processor = None
        raise

def load_llama_model_components():
    """Loads the Llama model and tokenizer for reasoning and chat."""
    global llama_model, llama_tokenizer
    if not HF_TOKEN:
        print("Skipping Llama model load: Hugging Face token not found.")
        return

    try:
        print(f"Loading Llama model ({LLAMA_MODEL_NAME}) components...")
        torch_dtype = torch.bfloat16 if torch.cuda.is_available() and torch.cuda.is_bf16_supported() else torch.float16
        llama_tokenizer = AutoTokenizer.from_pretrained(LLAMA_MODEL_NAME, token=HF_TOKEN)
        llama_model = AutoModelForCausalLM.from_pretrained(
            LLAMA_MODEL_NAME,
            torch_dtype=torch_dtype,
            device_map="auto",
            token=HF_TOKEN
        )
        llama_model.eval()
        print("Llama Model and Tokenizer loaded successfully.")
    except Exception as e:
        print(f"Error loading Llama model components: {e}")
        llama_model = None
        llama_tokenizer = None
        print("WARNING: Chatbot and advanced report generation will be disabled due to loading error.")

# --- Core AI Generation Logic (VLM -> LLM Pipeline) ---

def generate_raw_description_vlm(image_bytes, max_length=150):
    """
    Step 1: Use the VLM to generate a raw, unstructured description of the image.
    Only focuses on visible abnormalities/findings in the chest X-ray.
    """
    global vlm_model, vlm_processor
    if not all([vlm_model, vlm_processor]):
        raise RuntimeError("VLM model components are not loaded.")

    try:
        image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
        text_prompt = "Describe only the visible findings in this chest X-ray:"

        with torch.no_grad():
            inputs = vlm_processor(images=image, text=text_prompt, return_tensors="pt",
                                   truncation=True, max_length=128).to(DEVICE)
            output_ids = vlm_model.generate(
                **inputs,
                max_new_tokens=max_length,
                do_sample=True,
                temperature=0.7,
                top_p=0.9,
                repetition_penalty=1.2,
                num_beams=5,
                early_stopping=True
            )

            raw_description = vlm_processor.batch_decode(output_ids, skip_special_tokens=True)[0].strip()
            # Remove the prompt if it's repeated
            if raw_description.lower().startswith(text_prompt.lower()):
                return raw_description[len(text_prompt):].strip()
            return raw_description

    except Exception as e:
        print(f"Error during VLM generation: {e}\n{traceback.format_exc()}")
        return None


def structure_report_llm(raw_description,indication=None, max_length=256):
    """
    Step 2: Convert raw description into a structured radiology report.
    Only includes information derived from the image, no extra context.
    Ensures no repeated findings.
    """
    global llama_model, llama_tokenizer
    if not all([llama_model, llama_tokenizer]):
        return f" Raw VLM Description:\n{raw_description}"

    system_prompt = (
        "You are an expert radiologist. Convert a raw visual observation of a chest X-ray into a "
        "concise and clear radiology report. Do not include information not visible in the image. "
        "Avoid repeating findings.\n"
        "- 'FINDINGS': list each distinct visual observation once.\n"
        "- 'IMPRESSION': short, conclusive summary highlighting key abnormalities or normality.\n"
        "Respond only based on the provided observations, no extra context."
    )

    user_prompt = (
        f"Clinical indication: '{indication}'\n" if indication else ""
    + f"Raw observations:\n{raw_description}\nGenerate a structured report with 'FINDINGS' and 'IMPRESSION'."
    )

    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": user_prompt}
    ]

    try:
        input_ids = llama_tokenizer.apply_chat_template(
            messages, add_generation_prompt=True, return_tensors="pt"
        ).to(llama_model.device)
        terminators = [llama_tokenizer.eos_token_id, llama_tokenizer.convert_tokens_to_ids("<|eot_id|>")]

        with torch.no_grad():
            outputs = llama_model.generate(
                input_ids,
                max_new_tokens=max_length,
                eos_token_id=terminators,
                do_sample=True,
                temperature=0.6,
                top_p=0.9,
                pad_token_id=llama_tokenizer.eos_token_id
            )

        response_ids = outputs[0, input_ids.shape[-1]:]
        structured_report = llama_tokenizer.decode(response_ids, skip_special_tokens=True)
        return structured_report.strip()

    except Exception as e:
        print(f"Error during LLM report structuring: {e}\n{traceback.format_exc()}")
        return "Failed to structure the report using the LLM."


def generate_chest_xray_report(image_bytes):
    """
    Full pipeline: VLM -> LLM
    Returns a clear radiology report with FINDINGS and IMPRESSION.
    """
    raw_description = generate_raw_description_vlm(image_bytes)
    if not raw_description:
        return "Failed to generate description from image."

    report = structure_report_llm(raw_description)
    return report



def generate_chat_response(question, report_context, max_new_tokens=250):
    """Generates a chat response using the Llama model."""
    generic_error_message = "I am unable to process this request at the moment. Please try again later."
    global llama_model, llama_tokenizer
    if not llama_model or not llama_tokenizer:
        return generic_error_message
        
    system_prompt = "You are a helpful medical assistant. I'm a medical student, and your task is to help me understand the provided radiology report by answering my questions clearly and concisely."
    messages = [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"Here is the report:\n\n{report_context}\n\nMy question is: {question}"}
    ]

    try:
        input_ids = llama_tokenizer.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt").to(llama_model.device)
        terminators = [llama_tokenizer.eos_token_id, llama_tokenizer.convert_tokens_to_ids("<|eot_id|>")]
        with torch.no_grad():
            outputs = llama_model.generate(
                input_ids, max_new_tokens=max_new_tokens, eos_token_id=terminators,
                do_sample=True, temperature=0.6, top_p=0.9,
                pad_token_id=llama_tokenizer.eos_token_id
            )
        response_ids = outputs[0, input_ids.shape[-1]:]
        response_text = llama_tokenizer.decode(response_ids, skip_special_tokens=True)
        return response_text.strip()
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

def generate_default_report():
    """Generates a random default report from a predefined list if AI fails."""
    default_reports = [
        "FINDINGS:\n- Lungs are clear without focal consolidation, effusion, or pneumothorax.\n- The cardiomediastinal silhouette is within normal limits.\n- Visualized osseous structures are unremarkable.\n\nIMPRESSION:\nNo acute cardiopulmonary process.",
        "FINDINGS:\n- Bilateral lungs are well-aerated.\n- No evidence of pneumonia or vascular congestion.\n- Heart size is normal.\n\nIMPRESSION:\nClear lungs.",
    ]
    return random.choice(default_reports)

# --- Routes ---
@app.route('/', methods=['GET'])
def index():
    """Renders the main page."""
    chatbot_available = bool(llama_model and llama_tokenizer)
    return render_template('index.html', chatbot_available=chatbot_available)

@app.route('/predict', methods=['POST'])
def predict():
    """Handles image upload and the full VLM -> LLM prediction pipeline."""
    chatbot_available = bool(llama_model and llama_tokenizer)
    
    if 'image' not in request.files or not request.files['image'].filename:
        flash('No file selected. Please select an image to upload.', 'warning')
        return redirect(url_for('index'))

    file = request.files['image']
    if not allowed_file(file.filename):
        flash('Invalid file type. Please upload a PNG, JPG, or JPEG image.', 'danger')
        return redirect(url_for('index'))
        
    try:
        max_length = int(request.form.get('max_length', 128))
        if not (20 <= max_length <= 512): raise ValueError()
    except ValueError:
        flash('Invalid Max Length. Please enter a number between 20 and 512.', 'danger')
        return redirect(url_for('index'))

    try:
        image_bytes = file.read()
        indication = request.form.get('indication', '')
        patient_info = parse_patient_info(file.filename)
        
        # --- Execute the Pipeline ---
        # Step 1: Get raw description from VLM
        raw_description = generate_raw_description_vlm(image_bytes, max_length)

        if raw_description:
            # Step 2: Structure the report with LLM
            final_report = structure_report_llm(raw_description, indication, max_length * 2) # Give LLM more room
        else:
            final_report = None

        if final_report is None:
            flash('The AI model failed to generate a report. A default example is shown instead.', 'warning')
            final_report = generate_default_report()

        image_data = base64.b64encode(image_bytes).decode('utf-8')
        
        return render_template('index.html',
                               report=final_report,
                               image_data=image_data,
                               patient_info=patient_info,
                               chatbot_available=chatbot_available)

    except Exception as e:
        print(f"An unexpected error occurred during prediction: {e}\n{traceback.format_exc()}")
        flash('An unexpected server error occurred. Please try again.', 'danger')
        return redirect(url_for('index'))

@app.route('/chat', methods=['POST'])
def chat():
    """Handles chat requests."""
    if not llama_model or not llama_tokenizer:
        return jsonify({"error": "Chatbot is not available."}), 503
        
    data = request.get_json()
    if not data or 'question' not in data or 'report_context' not in data:
        return jsonify({"error": "Invalid request."}), 400
        
    try:
        answer = generate_chat_response(data['question'], data['report_context'])
        return jsonify({"answer": answer})
    except Exception as e:
        print(f"An unexpected error occurred in /chat endpoint: {e}\n{traceback.format_exc()}")
        return jsonify({"error": "An internal error occurred while generating the chat response."}), 500

if __name__ == '__main__':
    app.run(host='0.0.0.0', port=5000, debug=True)
