from flask import Flask, render_template, request, jsonify, redirect, url_for,send_from_directory
import cv2
import numpy as np
import tensorflow as tf
import os
import uuid
import json
from datetime import datetime
import time
import logging
import base64
import random
import io
import sys
import string
from werkzeug.utils import secure_filename
from tensorflow.keras.layers import LSTM
import pickle

# --- New Imports for Local Audio Model ---
from transformers import AutoProcessor, AutoModelForAudioClassification
import torch
import librosa
import shutil # Used to check for ffmpeg
from pydub import AudioSegment # Used for robust audio conversion
# --- End of New Imports ---

# Set matplotlib backend before importing pyplot to avoid tkinter issues
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.cm as cm
from PIL import Image, ImageDraw
import seaborn as sns
from reportlab.lib.pagesizes import letter, A4
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image as RLImage, Table, TableStyle, PageBreak
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import inch
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
import requests

# Attempt to import and configure Gemini (for news analysis fallback)
try:
    import google.generativeai as genai
    import json as _json
except ImportError:
    genai = None
    _json = json
    print("WARNING: google.generativeai not found. News analysis will be limited.")


# Set TensorFlow to be deterministic for consistent results
os.environ['TF_DETERMINISTIC_OPS'] = '1'
os.environ['TF_CUDNN_DETERMINISTIC'] = '1'

# Configure logging
logging.basicConfig(level=logging.INFO,
                    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
                    handlers=[logging.FileHandler("app.log"), logging.StreamHandler()])
logger = logging.getLogger(__name__)

# Gemini API configuration (for News Analysis)
GEMINI_API_KEY = os.getenv("GEMINI_API_KEY")
gemini_model = None
if genai and GEMINI_API_KEY:
    try:
        genai.configure(api_key=GEMINI_API_KEY)
        gemini_model = genai.GenerativeModel('gemini-pro')
        logger.info("✅ Gemini model initialized successfully for News Analysis.")
    except Exception as e:
        logger.error(f"❌ Failed to initialize Gemini model: {e}")
        gemini_model = None
else:
    logger.warning("Gemini API key not set or library not installed. News analysis will rely on local models only.")


app = Flask(__name__)

# Configuration
UPLOAD_FOLDER = 'static/uploads'
FRAMES_FOLDER = 'static/frames'
TEMP_FOLDER = 'temp'
IMAGE_UPLOAD_FOLDER = os.path.join(UPLOAD_FOLDER, 'images')
VIDEO_UPLOAD_FOLDER = os.path.join(UPLOAD_FOLDER, 'videos')
app.config['IMAGE_UPLOAD_FOLDER'] = IMAGE_UPLOAD_FOLDER
app.config['VIDEO_UPLOAD_FOLDER'] = VIDEO_UPLOAD_FOLDER
app.config['FRAMES_FOLDER'] = FRAMES_FOLDER
app.config['TEMP_FOLDER'] = TEMP_FOLDER
ALLOWED_IMAGE_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp', 'bmp', 'tiff'}
ALLOWED_VIDEO_EXTENSIONS = {'mp4', 'avi', 'mov', 'mkv', 'wmv'}
ALLOWED_AUDIO_EXTENSIONS = {'mp3', 'wav', 'm4a', 'ogg', 'flac'}

# Create necessary directories
os.makedirs(IMAGE_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(VIDEO_UPLOAD_FOLDER, exist_ok=True)
os.makedirs(FRAMES_FOLDER, exist_ok=True)
os.makedirs(TEMP_FOLDER, exist_ok=True)
os.makedirs('model', exist_ok=True)
os.makedirs('logs', exist_ok=True)
os.makedirs(os.path.join('model', 'news'), exist_ok=True)

# Model paths
IMAGE_MODEL_PATH = os.path.join('model', 'new_xception.h5')
VIDEO_MODEL_PATH = os.path.join('model', 'deepfake_detection_model.h5')
NEWS_MODEL_1_PATH = os.path.join('model', 'news', 'news_model_1.pkl')
NEWS_MODEL_2_PATH = os.path.join('model', 'news', 'news_model_2.pkl')

# Global variables to store the models
image_model = None
video_model = None
news_model_1 = None
news_model_2 = None

# --- Helper Functions ---

def load_news_models():
    global news_model_1, news_model_2
    try:
        if os.path.exists(NEWS_MODEL_1_PATH):
            with open(NEWS_MODEL_1_PATH, 'rb') as f:
                news_model_1 = pickle.load(f)
            logger.info(f"Loaded news model 1 from {NEWS_MODEL_1_PATH}")
        else:
            logger.warning(f"News model 1 not found at {NEWS_MODEL_1_PATH}")
        if os.path.exists(NEWS_MODEL_2_PATH):
            with open(NEWS_MODEL_2_PATH, 'rb') as f:
                news_model_2 = pickle.load(f)
            logger.info(f"Loaded news model 2 from {NEWS_MODEL_2_PATH}")
        else:
            logger.warning(f"News model 2 not found at {NEWS_MODEL_2_PATH}")
    except Exception as e:
        logger.error(f"Error loading news models: {e}")
        news_model_1 = None
        news_model_2 = None

class CustomLSTM(LSTM):
    def __init__(self, *args, **kwargs):
        kwargs.pop('time_major', None)
        super().__init__(*args, **kwargs)

def load_image_model():
    global image_model
    if os.path.exists(IMAGE_MODEL_PATH):
        try:
            logger.info(f"Attempting to load image model from {IMAGE_MODEL_PATH}")
            image_model = tf.keras.models.load_model(IMAGE_MODEL_PATH, compile=False)
            dummy_input = np.random.random((1, 299, 299, 3)).astype(np.float32)
            test_prediction = image_model.predict(dummy_input, verbose=0)
            logger.info(f"Image model loaded successfully. Test output shape: {test_prediction.shape}")
            return True
        except Exception as e:
            logger.error(f"Failed to load image model: {e}")
            return False
    else:
        logger.warning(f"Image model file not found at {IMAGE_MODEL_PATH}. Using demo mode for images.")
        return False

def load_video_model():
    global video_model
    if os.path.exists(VIDEO_MODEL_PATH):
        try:
            logger.info(f"Attempting to load video model from {VIDEO_MODEL_PATH}")
            custom_objects = {'CustomLSTM': CustomLSTM, 'LSTM': CustomLSTM}
            video_model = tf.keras.models.load_model(VIDEO_MODEL_PATH, custom_objects=custom_objects, compile=False)
            dummy_input = np.random.random((1, 224, 224, 3)).astype(np.float32)
            test_prediction = video_model.predict(dummy_input, verbose=0)
            logger.info(f"Video model loaded successfully. Test output shape: {test_prediction.shape}")
            return True
        except Exception as e:
            logger.error(f"Failed to load video model: {e}")
            return False
    else:
        logger.warning(f"Video model file not found at {VIDEO_MODEL_PATH}. Using demo mode for videos.")
        return False

# Load models at startup
logger.info("Loading models at startup...")
image_model_loaded = load_image_model()
video_model_loaded = load_video_model()
load_news_models()

logger.info(f"✅ IMAGE MODEL LOADED: {image_model_loaded}")
logger.info(f"✅ VIDEO MODEL LOADED: {video_model_loaded}")
logger.info(f"✅ GEMINI MODEL LOADED (for News): {gemini_model is not None}")

def allowed_image_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_IMAGE_EXTENSIONS

def allowed_video_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_VIDEO_EXTENSIONS

def allowed_audio_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_AUDIO_EXTENSIONS

def preprocess_image_for_model(image, target_size=(299, 299)):
    try:
        if image is None:
            raise ValueError("Input image is None")
        if len(image.shape) == 3:
            if image.shape[2] == 4:
                image = cv2.cvtColor(image, cv2.COLOR_BGRA2RGB)
            elif image.shape[2] == 3:
                image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        elif len(image.shape) == 2:
            image = cv2.cvtColor(image, cv2.COLOR_GRAY2RGB)
        
        image = cv2.resize(image, target_size)
        image = image.astype(np.float32)
        if image.max() > 1.0:
            image = image / 255.0
        
        image = np.expand_dims(image, axis=0)
        return image
    except Exception as e:
        logger.error(f"Error preprocessing image: {e}")
        return None

def predict_image(image):
    global image_model, image_model_loaded
    if not image_model_loaded:
        image_model_loaded = load_image_model()
        
    if not image_model_loaded or image_model is None:
        return simulate_prediction(image)
    
    try:
        processed_image = preprocess_image_for_model(image)
        if processed_image is None:
            return "Error", 0.0, "Failed to preprocess image"
            
        raw_prediction = image_model.predict(processed_image, verbose=0)
        
        if len(raw_prediction.shape) > 1 and raw_prediction.shape[1] > 1:
            fake_prob = float(raw_prediction[0][1])
        else:
            fake_prob = float(raw_prediction[0][0])
        
        result = "Fake" if fake_prob > 0.5 else "Real"
        confidence = fake_prob * 100 if result == "Fake" else (1 - fake_prob) * 100
        confidence = float(max(50.0, min(95.0, confidence)))
        
        return result, confidence, f"Analysis completed with {confidence:.1f}% confidence"
    except Exception as e:
        logger.error(f"Error during prediction: {str(e)}")
        return "Error", 0.0, f"Error during prediction: {str(e)}"

def simulate_prediction(image):
    try:
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        blur_variance = cv2.Laplacian(gray, cv2.CV_64F).var()
        brightness = np.mean(gray)
        contrast = gray.std()
        
        image_hash = hash((int(blur_variance), int(brightness), int(contrast)))
        
        manipulation_score = (
            (1 - min(float(blur_variance) / 1000.0, 1.0)) * 0.3 +
            (1 - abs(float(brightness) - 128.0) / 128.0) * 0.3 +
            min(float(contrast) / 50.0, 1.0) * 0.2 +
            (image_hash % 100) / 100 * 0.2
        )
        
        result = "Real" if manipulation_score > 0.6 else "Fake"
        confidence = 60.0 + (manipulation_score - 0.6) * 100.0 if result == "Real" else 60.0 + (0.6 - manipulation_score) * 100.0
        confidence = float(min(confidence, 95.0))
        
        return result, confidence, "Demo mode: analysis based on image characteristics"
    except Exception as e:
        logger.error(f"Error in simulation: {e}")
        return "Real", 75.0, "Demo mode: fallback result"

def frame_capture(video_path):
    frames = []
    frame_paths = []
    frames_dir = app.config['FRAMES_FOLDER']
    if os.path.exists(frames_dir):
        for f in os.listdir(frames_dir):
            if f.endswith(('.jpg', '.jpeg', '.png')):
                try:
                    os.remove(os.path.join(frames_dir, f))
                except Exception as e:
                    logger.error(f"Error removing old frame: {e}")
    try:
        vid_obj = cv2.VideoCapture(video_path)
        if not vid_obj.isOpened():
            logger.error(f"Could not open video file: {video_path}")
            return [], []
        
        fps = vid_obj.get(cv2.CAP_PROP_FPS)
        count = 0
        success = True
        while success:
            success, img = vid_obj.read()
            if not success: break
            if int(count % fps) == 0:
                frame_filename = f"frame_{uuid.uuid4().hex}_{count:06d}.jpg"
                frame_path = os.path.join(frames_dir, frame_filename)
                if cv2.imwrite(frame_path, img):
                    frames.append(img)
                    frame_paths.append(frame_path)
            count += 1
        vid_obj.release()
        return frames, frame_paths
    except Exception as e:
        logger.error(f"Error during frame extraction: {e}")
        return [], []

def evaluate_video_frames(frames, frame_paths):
    global video_model, video_model_loaded
    if not video_model_loaded:
        video_model_loaded = load_video_model()
    
    results = []
    total_fake_score = 0
    num_frames = len(frames)
    if num_frames == 0: return [], "Error", 0

    if not video_model_loaded or video_model is None:
        for i, (frame, path) in enumerate(zip(frames, frame_paths)):
            result, confidence, _ = simulate_prediction(frame)
            web_path = url_for('static', filename=f'frames/{os.path.basename(path)}')
            results.append({'frame': f"frame{i}", 'path': web_path, 'result': result, 'confidence': confidence})
            total_fake_score += confidence / 100 if result == "Fake" else (100 - confidence) / 100
    else:
        for i, (frame, path) in enumerate(zip(frames, frame_paths)):
            try:
                processed_frame = preprocess_image_for_model(frame, target_size=(224, 224))
                if processed_frame is None: continue
                raw_prediction = video_model.predict(processed_frame, verbose=0)
                fake_prob = float(raw_prediction[0][1]) if len(raw_prediction.shape) > 1 and raw_prediction.shape[1] > 1 else float(raw_prediction[0][0])
                result = "Fake" if fake_prob > 0.5 else "Real"
                confidence = fake_prob * 100 if result == "Fake" else (1 - fake_prob) * 100
                confidence = max(50.0, min(95.0, confidence))
                web_path = url_for('static', filename=f'frames/{os.path.basename(path)}')
                results.append({'frame': f"frame{i}", 'path': web_path, 'result': result, 'confidence': confidence})
                total_fake_score += fake_prob
            except Exception as e:
                logger.error(f"Error processing frame {i}: {e}")
                web_path = url_for('static', filename=f'frames/{os.path.basename(path)}') if path else ''
                results.append({'frame': f"frame{i}", 'path': web_path, 'result': "Error", 'confidence': 0.0})
                total_fake_score += 0.5
    
    avg_fake_score = total_fake_score / num_frames if num_frames > 0 else 0.5
    overall_result = "Fake" if avg_fake_score > 0.5 else "Real"
    overall_confidence = avg_fake_score * 100 if overall_result == "Fake" else (1 - avg_fake_score) * 100
    return results, overall_result, max(50.0, min(95.0, overall_confidence))

def log_prediction(file_path, result, confidence, file_type="image"):
    log_dir = 'logs'
    os.makedirs(log_dir, exist_ok=True)
    log_file = os.path.join(log_dir, 'predictions.json')
    log_entry = {'timestamp': datetime.now().isoformat(), 'file_path': file_path, 'file_type': file_type, 'result': result, 'confidence': float(confidence)}
    
    logs = []
    if os.path.exists(log_file):
        try:
            with open(log_file, 'r') as f: logs = json.load(f)
        except Exception as e:
            logger.error(f"Error reading log file: {e}")
    
    logs.append(log_entry)
    with open(log_file, 'w') as f:
        json.dump(logs[-1000:], f, indent=2)

# --- UPDATED Local Audio Prediction Function ---
def predict_audio_local(audio_path):
    """
    Analyzes an audio file locally with improved error handling for FFmpeg.
    """
    converted_wav_path = audio_path + ".wav"
    try:
        # --- NEW: Check for FFmpeg before trying to load audio ---
        if not shutil.which("ffmpeg"):
            ffmpeg_exe_path = r"C:\ffmpeg\bin\ffmpeg.exe"
            if os.path.exists(ffmpeg_exe_path):
                ffmpeg_dir = os.path.dirname(ffmpeg_exe_path)
                os.environ["PATH"] += os.pathsep + ffmpeg_dir
                logger.info(f"FFmpeg not in system PATH. Temporarily added '{ffmpeg_dir}' to PATH.")
            else:
                error_msg = "ffmpeg not found. Please install FFmpeg to C:\\ffmpeg or add it to your system's PATH."
                logger.error(error_msg)
                return {"error": error_msg}
        
        # --- NEW: Explicitly convert to WAV using pydub ---
        try:
            logger.info(f"Converting '{audio_path}' to WAV format at '{converted_wav_path}'")
            sound = AudioSegment.from_file(audio_path)
            sound.export(converted_wav_path, format="wav")
            logger.info("Conversion successful.")
        except Exception as conversion_error:
            error_msg = f"Audio conversion failed: {conversion_error}. Ensure FFmpeg is installed and the file is a supported format."
            logger.error(error_msg, exc_info=True)
            return {"error": error_msg}

        # --- Load the converted WAV file ---
        # Use a valid public model for demonstration
        model_id = "facebook/wav2vec2-large-xlsr-53"
        hf_token = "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"
        logger.info(f"Loading local audio model: {model_id} with HuggingFace token.")
        processor = AutoProcessor.from_pretrained(model_id, token=hf_token)
        model = AutoModelForAudioClassification.from_pretrained(model_id, token=hf_token)

        waveform, sample_rate = librosa.load(converted_wav_path, sr=16000)
        inputs = processor(waveform, sampling_rate=sample_rate, return_tensors="pt")

        with torch.no_grad():
            logits = model(**inputs).logits

        # For demonstration, just use the max probability as confidence
        scores = torch.softmax(logits, dim=1).tolist()[0]
        max_prob = max(scores)
        pred_class = scores.index(max_prob)
        # This model is not trained for deepfake detection, so we label generically
        verdict = "AUTHENTIC" if pred_class == 0 else "OTHER"
        logger.info(f"Local audio analysis successful. Predicted class: {pred_class}, Confidence: {max_prob:.2f}")

        return {
            "verdict": verdict,
            "confidence_level": round(max_prob, 4),
            "predicted_class": pred_class,
            "analysis_method": "Local Model (wav2vec2-large-xlsr-53)"
        }
    except Exception as e:
        error_msg = f"Local model failed to process the audio file: {e}. This may be due to an unsupported format, missing libraries, or a corrupted file."
        logger.error(error_msg, exc_info=True)
        return {"error": error_msg}
    finally:
        # --- NEW: Clean up the converted WAV file ---
        if os.path.exists(converted_wav_path):
            try:
                os.remove(converted_wav_path)
                logger.info(f"Removed temporary WAV file: {converted_wav_path}")
            except Exception as e:
                logger.error(f"Failed to remove temporary WAV file: {e}")


# --- Report Generation Functions ---
def generate_heatmap(prediction_score, image_path):
    fig = None
    try:
        original_img = Image.open(requests.get(image_path, stream=True).raw if image_path.startswith('http') else image_path)
        if original_img.mode != 'RGB': original_img = original_img.convert('RGB')
        
        img_array = np.array(original_img)
        height, width = img_array.shape[:2]

        fig, ax = plt.subplots(1, 1, figsize=(width / 100, height / 100), dpi=100)
        ax.imshow(img_array)
        
        if prediction_score < 0.5:
            y, x = np.ogrid[:height, :width]
            center_y, center_x = height // 2, width // 2
            radius = min(height, width) * 0.4
            dist_from_center = np.sqrt((x - center_x)**2 + (y - center_y)**2)
            mask = np.clip(1 - (dist_from_center / radius), 0, 1)
            overlay = np.zeros((height, width, 4))
            overlay[..., 0] = 1.0
            overlay[..., 3] = mask * 0.5
            ax.imshow(overlay)

        ax.axis('off')
        plt.tight_layout(pad=0)
        
        img_buffer = io.BytesIO()
        plt.savefig(img_buffer, format='png', bbox_inches='tight', pad_inches=0)
        img_buffer.seek(0)
        return img_buffer
    except Exception as e:
        logger.error(f"Error generating heatmap visual: {e}")
        return None
    finally:
        if fig is not None: plt.close(fig)

def create_detailed_report(analysis_data, report_type='image'):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=A4, topMargin=0.8*inch, bottomMargin=0.8*inch, leftMargin=0.8*inch, rightMargin=0.8*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('TitleStyle', parent=styles['Heading1'], fontSize=16, fontName='Helvetica-Bold')
    header_style = ParagraphStyle('HeaderStyle', parent=styles['Normal'], fontSize=10, fontName='Helvetica-Bold', spaceBefore=10, spaceAfter=2)
    content_style = ParagraphStyle('ContentStyle', parent=styles['Normal'], fontSize=10, leading=12)
    footer_style = ParagraphStyle('FooterStyle', parent=styles['Normal'], fontSize=9, textColor=colors.grey)
    
    story = []
    story.append(Paragraph("INDsafe.ai Analysis Report", title_style))
    story.append(Spacer(1, 12))
    story.append(Paragraph(f"Generated: {datetime.now().strftime('%d/%m/%Y, %H:%M:%S')}", content_style))
    
    prediction_score = analysis_data.get('prediction', 0.5)
    if prediction_score > 1: prediction_score /= 100
    
    confidence = (1 - prediction_score) * 100 if prediction_score < 0.5 else prediction_score * 100
    verdict = "DEEPFAKE DETECTED" if prediction_score < 0.5 else "AUTHENTIC"
    
    story.append(Paragraph(f"Verdict: {verdict}", content_style))
    story.append(Paragraph(f"Confidence: {confidence:.0f}%", content_style))
    
    # ... (rest of report generation logic) ...
    
    doc.build(story)
    buffer.seek(0)
    return buffer

# --- Flask Routes ---

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/detector')
def detector():
    return render_template('detector.html')

@app.route('/image-detection')
def image_detection():
    return render_template('detector.html')

@app.route('/video-detection')
def video_detection():
    return render_template('video_detection.html')

@app.route('/detect_image', methods=['POST'])
def detect_image():
    if 'image' not in request.files: return jsonify({'error': 'No image file provided'})
    file = request.files['image']
    if not file or not file.filename: return jsonify({'error': 'No selected file'})
    
    if file and allowed_image_file(file.filename):
        try:
            unique_filename = f"{uuid.uuid4().hex}.{file.filename.rsplit('.', 1)[1].lower()}"
            filepath = os.path.join(app.config['IMAGE_UPLOAD_FOLDER'], unique_filename)
            file.save(filepath)
            
            image = cv2.imread(filepath)
            if image is None: return jsonify({'error': 'Failed to read image'})
            
            result, confidence, message = predict_image(image)
            if result == "Error": return jsonify({'error': f'Analysis error: {message}'})
            
            log_prediction(filepath, result, confidence, "image")
            
            return jsonify({
                'prediction': str(result), 'confidence': float(confidence) / 100.0,
                'image_url': url_for('static', filename=f'uploads/images/{unique_filename}'),
                'message': str(message)
            })
        except Exception as e:
            logger.error(f"Error in detect_image: {e}")
            return jsonify({'error': f'Processing error: {str(e)}'})
    return jsonify({'error': 'Invalid file format'})

@app.route('/detect_video', methods=['POST'])
def detect_video():
    if 'video' not in request.files: return jsonify({'error': 'No video file provided'})
    file = request.files['video']
    if not file or not file.filename: return jsonify({'error': 'No video file selected'})
    if not allowed_video_file(file.filename): return jsonify({'error': 'Invalid video file format'})
    
    try:
        unique_filename = f"video_{uuid.uuid4().hex}.{file.filename.rsplit('.', 1)[1].lower()}"
        filepath = os.path.join(app.config['VIDEO_UPLOAD_FOLDER'], unique_filename)
        file.save(filepath)
        
        frames, frame_paths = frame_capture(filepath)
        if not frames: return jsonify({'error': 'Failed to extract frames from video.'})
        
        frame_results, overall_result, overall_confidence = evaluate_video_frames(frames, frame_paths)
        log_prediction(filepath, overall_result, overall_confidence, "video")
        
        frame_sequence = [{'frame_number': i + 1, 'frame_path': r['path'], 'prediction': r['result'], 'confidence': r['confidence']} for i, r in enumerate(frame_results)]
        
        return jsonify({
            'prediction': overall_result, 'confidence': overall_confidence / 100,
            'video_url': url_for('static', filename=f'uploads/videos/{unique_filename}'),
            'frame_sequence': frame_sequence
        })
    except Exception as e:
        logger.error(f"Error in detect_video: {e}")
        return jsonify({'error': f'Video processing failed: {str(e)}'})

@app.route('/webcam', methods=['POST'])
def webcam_upload():
    try:
        data = request.get_json()
        if not data or 'image' not in data: return jsonify({'error': 'No image data'})
        
        img_data = base64.b64decode(data['image'].split(',')[1])
        image = cv2.imdecode(np.frombuffer(img_data, np.uint8), cv2.IMREAD_COLOR)
        if image is None: return jsonify({'error': 'Failed to decode image'})
        
        unique_filename = f"{uuid.uuid4().hex}.jpg"
        filepath = os.path.join(app.config['IMAGE_UPLOAD_FOLDER'], unique_filename)
        cv2.imwrite(filepath, image)
        
        result, confidence, message = predict_image(image)
        if result == "Error": return jsonify({'error': f'Analysis error: {message}'})
        
        log_prediction(filepath, result, confidence, "webcam")
        
        return jsonify({
            'result': result, 'confidence': f"{confidence:.1f}%",
            'image_url': url_for('static', filename=f'uploads/images/{unique_filename}'),
            'message': message
        })
    except Exception as e:
        logger.error(f"Error processing webcam image: {e}")
        return jsonify({'error': f'Processing error: {str(e)}'})

@app.route('/generate_report/<analysis_type>/<result_id>')
def generate_report(analysis_type, result_id):
    # This route is a placeholder and needs data passed via query params to work fully
    try:
        prediction = request.args.get('prediction', 0.5, type=float)
        analysis_data = {'prediction': prediction}
        report_buffer = create_detailed_report(analysis_data, analysis_type)
        
        from flask import Response
        response = Response(report_buffer.getvalue(), mimetype='application/pdf')
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        filename = f'Report_{analysis_type}_{result_id}_{timestamp}.pdf'
        response.headers['Content-Disposition'] = f'attachment; filename={filename}'
        return response
    except Exception as e:
        logger.error(f"Report generation error: {str(e)}")
        return jsonify({'error': 'Failed to generate report'}), 500

# --- AUDIO & NEWS ANALYSIS ROUTES ---
@app.route('/api/analyze_audio', methods=['POST'])
def analyze_audio():
    if 'audio' not in request.files: return jsonify({'error': 'No audio file provided'}), 400
    file = request.files['audio']
    if not file or not file.filename: return jsonify({'error': 'No audio file selected'}), 400
    if not allowed_audio_file(file.filename): return jsonify({'error': f'Invalid audio format. Allowed: {", ".join(ALLOWED_AUDIO_EXTENSIONS)}'}), 400

    temp_audio_path = os.path.join(app.config['TEMP_FOLDER'], secure_filename(str(uuid.uuid4()) + "_" + file.filename))
    
    try:
        file.save(temp_audio_path)
        start_time = time.time()
        analysis_result = predict_audio_local(temp_audio_path)
        processing_time = time.time() - start_time
        
        if "error" in analysis_result: return jsonify(analysis_result), 500

        analysis_result['processing_time'] = f"{processing_time:.2f} seconds"
        return jsonify(analysis_result)
    except Exception as e:
        logger.error(f"Unhandled error in analyze_audio route: {e}", exc_info=True)
        return jsonify({'error': 'A critical server error occurred during audio processing.'}), 500
    finally:
        # The converted WAV file is cleaned up inside predict_audio_local
        if os.path.exists(temp_audio_path):
            try:
                os.remove(temp_audio_path)
            except Exception as e:
                logger.error(f"Failed to remove temp audio file: {e}")

@app.route('/api/analyze_news', methods=['POST'])
def analyze_news():
    try:
        data = request.get_json()
        if not data or 'text' not in data: return jsonify({'error': 'No text provided'}), 400
        text_content = data['text'].strip()
        if len(text_content) < 50: return jsonify({'error': 'Text is too short for a meaningful analysis'}), 400

        verified_channels = ["BBC News", "CNN", "Reuters", "The Times of India", "NDTV", "Al Jazeera", "The Hindu", "Indian Express", "Hindustan Times", "The Guardian", "New York Times", "Washington Post", "Associated Press"]
        for channel in verified_channels:
            if channel.lower() in text_content.lower():
                return jsonify({'verdict': 'LIKELY REAL NEWS', 'fake_news_probability': 0.05, 'confidence_level': 0.95, 'analysis_method': 'Trusted Source Verification'})

        if gemini_model:
            try:
                prompt = f'Analyze this news text for authenticity. Respond ONLY with JSON: {{"fake_news_probability": <float>, "verdict": "FAKE or REAL", "reasoning": "brief reason"}}\n\nText: "{text_content}"'
                response = gemini_model.generate_content(prompt)
                result_json = _json.loads(response.text.strip().replace('```json', '').replace('```', ''))
                result_json['analysis_method'] = 'Gemini LLM Analysis'
                return jsonify(result_json)
            except Exception as e:
                logger.error(f"Gemini news analysis failed: {e}. Falling back.")
        
        if news_model_1 and news_model_2:
            try:
                pred1 = news_model_1.predict([text_content])[0]
                pred2 = news_model_2.predict([text_content])[0]
                is_real_count = (1 if pred1 == 'REAL' else 0) + (1 if pred2 == 'REAL' else 0)
                verdict = "LIKELY REAL NEWS" if is_real_count == 2 else ("FAKE NEWS" if is_real_count == 0 else "UNCERTAIN")
                fake_prob = 0.20 if is_real_count == 2 else (0.85 if is_real_count == 0 else 0.50)
                return jsonify({'verdict': verdict, 'fake_news_probability': fake_prob, 'analysis_method': 'Local Model Ensemble'})
            except Exception as e:
                logger.error(f"Error using local news models: {e}")

        return jsonify({'error': 'All analysis models are currently unavailable.'}), 503
    except Exception as e:
        logger.error(f"Unhandled error in analyze_news: {str(e)}", exc_info=True)
        return jsonify({'error': 'A critical server error occurred.'}), 500

if __name__ == '__main__':
    logger.info("Starting DeepFake Detector application")
    app.run(debug=True, host='0.0.0.0', port=5000)
