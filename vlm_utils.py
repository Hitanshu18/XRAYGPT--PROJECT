# vlm_utils.py

import torch
from PIL import Image
from transformers import BlipForConditionalGeneration, BlipProcessor

# --- Global Variables ---
# Use a global variable to cache the model and processor so they are loaded only once.
# This is crucial for performance in a web application context.
model = None
processor = None
device = "cuda" if torch.cuda.is_available() else "cpu"

def load_model():
    """
    Loads the BLIP model and processor from Hugging Face and caches them in global variables.
    This function should be called once when the Flask application starts.
    """
    global model, processor
    
    if model is None or processor is None:
        print(f"Loading model and processor to device: {device}...")
        
        # The model identifier on Hugging Face Hub
        model_id = "nathansutton/generate-cxr"
        
        # Load the processor which handles image and text preprocessing
        processor = BlipProcessor.from_pretrained(model_id)
        
        # Load the model for conditional generation
        model = BlipForConditionalGeneration.from_pretrained(model_id)
        
        # Move the model to the appropriate device (GPU if available)
        model.to(device)
        
        print("Model and processor loaded successfully.")

def generate_report(image: Image.Image, indication: str = None) -> str:
    """
    Generates a radiology report for a given chest X-ray image.

    Args:
        image (PIL.Image.Image): The input chest X-ray image.
        indication (str, optional): A clinical indication to guide the report generation. 
                                    If None or empty, a generic prompt is used. Defaults to None.

    Returns:
        str: The generated radiology report.
    """
    global model, processor

    # Ensure the model is loaded
    if model is None or processor is None:
        raise RuntimeError("Model is not loaded. Please call load_model() first.")

    # Convert grayscale images to RGB as the BLIP model expects 3 channels
    if image.mode!= "RGB":
        image = image.convert("RGB")

    # Prepare the text prompt for the model
    # The nathansutton/generate-cxr model was trained with the 'indication:' prefix
    if indication and indication.strip():
        text_prompt = f"indication: {indication.strip()}"
    else:
        # Provide a generic prompt if no indication is given
        text_prompt = "indication: "

    try:
        # Use the processor to prepare inputs for the model
        # This handles image resizing, normalization, and text tokenization
        inputs = processor(
            images=image,
            text=text_prompt,
            return_tensors="pt"
        ).to(device)

        # Generate the report using the model's generate method
        # max_length can be adjusted as needed
        output_ids = model.generate(**inputs, max_length=512)

        # Decode the generated token IDs back into a string
        # skip_special_tokens=True removes tokens like,, etc.
        report = processor.decode(output_ids, skip_special_tokens=True)
        
        return report

    except Exception as e:
        print(f"An error occurred during report generation: {e}")
        return "Error: Could not generate the report. Please check the server logs."