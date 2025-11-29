# gradio_app.py (updated)
from dotenv import load_dotenv
load_dotenv() # loads .env from project root into os.environ

import os
import sys
import gradio as gr

# --- rest of your original imports follow ---
# (keep existing imports from original gradio_app.py below)


# Optional: early check so you get a clear message on startup
if not os.getenv("GROQ_API_KEY"):
    # Friendly runtime message and fail early so the UI doesn't silently error later
    print(
        "ERROR: GROQ_API_KEY not found in environment.\n"
        "Please create a .env file with GROQ_API_KEY=sk-... and restart the app."
    )
    sys.exit(1)

from brain_of_the_doctor import encode_image, analyze_image_with_query
from voice_of_the_patient import record_audio, transcribe_with_groq
from voice_of_the_doctor import text_to_speech_with_gtts, text_to_speech_with_elevenlabs

# TIP: If you want dotenv support, uncomment these lines and add a .env file
# from dotenv import load_dotenv
# load_dotenv()

# System prompts for different languages
system_prompts = {
    "hi": """आपको एक पेशेवर डॉक्टर की तरह काम करना है, मुझे पता है कि आप नहीं हैं लेकिन यह सीखने के उद्देश्य से है। 
            इस छवि में क्या है? क्या आपको इसमें चिकित्सकीय रूप से कुछ गलत दिख रहा है? 
            यदि आप कोई अंतर करते हैं, तो उनके लिए कुछ उपचार सुझाएं। अपने उत्तर में कोई संख्या या विशेष वर्ण न जोड़ें। 
            आपका उत्तर एक लंबे पैराग्राफ में होना चाहिए। हमेशा ऐसे उत्तर दें जैसे आप किसी वास्तविक व्यक्ति को उत्तर दे रहे हों।
            'छवि में मैं देखता हूं' मत कहें बल्कि 'जो मैं देख रहा हूं, उसके अनुसार मुझे लगता है कि आपको .... है' कहें।
            एक AI मॉडल के रूप में मार्कडाउन में उत्तर न दें, आपका उत्तर एक वास्तविक डॉक्टर जैसा होना चाहिए न कि AI बॉट जैसा। 
            अपना उत्तर संक्षिप्त रखें (अधिकतम 2 वाक्य)। कोई प्रस्तावना नहीं, तुरंत अपना उत्तर शुरू करें। 
            IMPORTANT: आपको हमेशा हिंदी में उत्तर देना है। सभी उत्तर हिंदी में होने चाहिए।""",
    
    "en": """You have to act as a professional doctor, I know you are not but this is for learning purpose. 
            What's in this image? Do you find anything wrong with it medically? 
            If you make a differential, suggest some remedies for them. Do not add any numbers or special characters in 
            your response. Your response should be in one long paragraph. Also always answer as if you are answering to a real person.
            Don't say 'In the image I see' but say 'With what I see, I think you have ....'
            Don't respond as an AI model in markdown, your answer should mimic that of an actual doctor not an AI bot, 
            Keep your answer concise (max 2 sentences). No preamble, start your answer right away please.
            IMPORTANT: You must always respond in English. All responses should be in English."""
}

# local example files (useful for quick testing)
# audio example file (copy Temp.mp3 to project root to use ./Temp.mp3)
AUDIO_EXAMPLE = "./Temp.mp3"
# image example file (path from your session)
IMAGE_EXAMPLE = "/mnt/data/3b56ca52-0f73-4d10-aa49-cd34871dc865.png"


def _extract_path(file_input):
    """
    Gradio FileData may be a dict with 'path' or 'url' or a string path.
    Normalize and return a local filesystem path or None.
    """
    if file_input is None:
        return None

    # If Gradio sends a dict (FileData), prefer the 'path' key
    if isinstance(file_input, dict):
        path = file_input.get("path") or file_input.get("url")
        # If url is a file:// URL, convert to local path
        if isinstance(path, str) and path.startswith("file://"):
            return path[len("file://") :]
        return path

    # If it's already a string
    if isinstance(file_input, str):
        # If it's a file:// url, convert
        if file_input.startswith("file://"):
            return file_input[len("file://") :]
        return file_input

    # Unsupported type
    return None


def process_inputs(audio_filepath, image_filepath, language):
    """
    Main processing function bound to the Gradio interface.
    Returns (speech_text, doctor_response, doctor_audio_filepath)
    
    Args:
        audio_filepath: Path to audio file
        image_filepath: Path to image file
        language: Selected language ("Hindi" or "English")
    """
    # Map language selection to language codes
    lang_code = "hi" if language == "Hindi" else "en"
    
    # Normalize/extract actual file paths
    audio_path = _extract_path(audio_filepath)
    image_path = _extract_path(image_filepath)

    # Basic validation
    if audio_path is None:
        error_msg = "कोई ऑडियो प्राप्त नहीं हुआ" if lang_code == "hi" else "No audio received"
        return error_msg, "No image processed", None

    # Make sure the audio file exists
    if not os.path.exists(audio_path):
        error_msg = f"ऑडियो फ़ाइल नहीं मिली: {audio_path}" if lang_code == "hi" else f"Audio file not found: {audio_path}"
        return error_msg, "No image processed", None

    # Transcribe audio using Groq with selected language
    try:
        speech_to_text_output = transcribe_with_groq(
            GROQ_API_KEY=os.environ.get("GROQ_API_KEY"),
            audio_filepath=audio_path,
            stt_model="whisper-large-v3",
            language=lang_code  # Use selected language
        )
    except Exception as e:
        # Catch and return transcription errors to the UI
        error_msg = str(e)
        return error_msg, "Transcription failed", None

    # Get the appropriate system prompt for the selected language
    system_prompt = system_prompts.get(lang_code, system_prompts["en"])

    # Image analysis (optional)
    try:
        if image_path and os.path.exists(image_path):
            encoded = encode_image(image_path)
            doctor_response = analyze_image_with_query(
                query=system_prompt + " " + str(speech_to_text_output),
                encoded_image=encoded,
                model="meta-llama/llama-4-scout-17b-16e-instruct",
            )
        else:
            doctor_response = "विश्लेषण के लिए कोई छवि प्रदान नहीं की गई" if lang_code == "hi" else "No image provided for me to analyze"
    except Exception as e:
        doctor_response = f"छवि विश्लेषण त्रुटि: {e}" if lang_code == "hi" else f"Image analysis error: {e}"

    # Generate doctor's voice with selected language
    try:
        voice_output_path = "final.mp3"
        # text_to_speech_with_elevenlabs should save file at voice_output_path and return the path
        text_to_speech_with_elevenlabs(input_text=doctor_response, output_filepath=voice_output_path)
        # ensure file exists before returning
        if not os.path.exists(voice_output_path):
            voice_output_path = None
    except Exception as e:
        voice_output_path = None
        # Optionally attempt fallback TTS with selected language
        try:
            fallback_path = "final_fallback.mp3"
            text_to_speech_with_gtts(input_text=doctor_response, output_filepath=fallback_path, language=lang_code)
            if os.path.exists(fallback_path):
                voice_output_path = fallback_path
        except Exception:
            pass

    return speech_to_text_output, doctor_response, voice_output_path


# Create the interface with example (clicking the example will populate inputs)
iface = gr.Interface(
    fn=process_inputs,
    inputs=[
        gr.Audio(sources=["microphone", "upload"], type="filepath", label="Audio Input (Record or Upload)"),
        gr.Image(type="filepath", label="Image Input (Upload Medical Image)"),
        gr.Dropdown(
            choices=["Hindi", "English"],
            value="Hindi",
            label="Select Language (Input & Output)",
            info="Choose the language for speech input and doctor's response"
        ),
    ],
    outputs=[
        gr.Textbox(label="Speech to Text"),
        gr.Textbox(label="Doctor's Response"),
        gr.Audio(type="filepath", label="Doctor's Audio"),
    ],
    title="AI Doctor with Vision and Voice",
    description="Select your preferred language (Hindi or English) for both input and output. Upload an image and record/upload audio to get a medical analysis.",
    examples=[  # quick test example using local files from this session
        [AUDIO_EXAMPLE, IMAGE_EXAMPLE, "Hindi"],
    ],
    allow_flagging="never",
)

if __name__ == "__main__":
    # Run with debug so you can see traceback in terminal
    iface.launch(debug=True)
