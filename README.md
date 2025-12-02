# DeepFake Detection Application

A comprehensive Flask-based web application for detecting deepfakes in images, videos, audio, and news articles.

## Features

- **Image Detection**: Analyze images for deepfake manipulation
- **Video Detection**: Extract frames and analyze videos for deepfakes
- **Audio Detection**: Detect deepfake audio using local ML models
- **News Analysis**: Verify news articles for authenticity using AI models
- **Webcam Support**: Real-time analysis from webcam feed
- **PDF Reports**: Generate detailed analysis reports

## Prerequisites

1. **Python 3.8+** (Python 3.9 or 3.10 recommended)
2. **FFmpeg** (required for audio processing)
   - Download from: https://ffmpeg.org/download.html
   - For Windows: Install to `C:\ffmpeg\bin\` or add to system PATH
3. **Model Files** (should already be present in the `model/` directory):
   - `model/new_xception.h5` - Image detection model
   - `model/deepfake_detection_model.h5` - Video detection model
   - `model/news/nb_model.pkl` - News analysis model (Note: code expects `news_model_1.pkl` and `news_model_2.pkl`)
   - `model/news/vectorizer_model.pkl` - News vectorizer model

## Installation

### Step 1: Navigate to Project Directory

```bash
cd "new"
```

### Step 2: Create Virtual Environment (Recommended)

**Windows:**
```bash
python -m venv venv
venv\Scripts\activate
```

**Linux/Mac:**
```bash
python3 -m venv venv
source venv/bin/activate
```

### Step 3: Install Dependencies

```bash
pip install --upgrade pip
pip install -r requirements.txt
```

**Note**: TensorFlow and PyTorch are large packages. Installation may take several minutes.

### Step 4: Install FFmpeg (if not already installed)

**Windows:**
1. Download FFmpeg from https://www.gyan.dev/ffmpeg/builds/
2. Extract to `C:\ffmpeg\`
3. Or add FFmpeg to your system PATH

**Linux:**
```bash
sudo apt-get update
sudo apt-get install ffmpeg
```

**Mac:**
```bash
brew install ffmpeg
```

### Step 5: Set Up Environment Variables (Optional)

For enhanced news analysis with Gemini AI:

1. Get a Gemini API key from: https://makersuite.google.com/app/apikey
2. Set environment variable:

**Windows (PowerShell):**
```powershell
$env:GEMINI_API_KEY="your-api-key-here"
```

**Windows (Command Prompt):**
```cmd
set GEMINI_API_KEY=your-api-key-here
```

**Linux/Mac:**
```bash
export GEMINI_API_KEY="your-api-key-here"
```

Or create a `.env` file in the project root (you may need to install `python-dotenv`).

## Running the Application

### Method 1: Direct Python Execution

```bash
python app.py
```

### Method 2: Using Flask CLI

```bash
flask run --host=0.0.0.0 --port=5000
```

### Method 3: Production Mode (using waitress/gunicorn)

**Windows:**
```bash
pip install waitress
waitress-serve --host=0.0.0.0 --port=5000 app:app
```

**Linux/Mac:**
```bash
pip install gunicorn
gunicorn -w 4 -b 0.0.0.0:5000 app:app
```

## Accessing the Application

Once the server is running, open your web browser and navigate to:

```
http://localhost:5000
```

or

```
http://127.0.0.1:5000
```

## Project Structure

```
new/
├── app.py                 # Main Flask application
├── requirements.txt       # Python dependencies
├── templates/            # HTML templates
│   ├── index.html
│   ├── detector.html
│   ├── video_detection.html
│   └── ...
├── static/               # Static files (CSS, JS, images)
│   ├── css/
│   ├── js/
│   └── uploads/
├── model/                # ML model files
│   ├── new_xception.h5
│   ├── deepfake_detection_model.h5
│   └── news/
├── logs/                 # Application logs
├── temp/                 # Temporary files
└── static/frames/        # Extracted video frames
```

## Troubleshooting

### Issue: "FFmpeg not found"
- **Solution**: Install FFmpeg and ensure it's in your system PATH or at `C:\ffmpeg\bin\ffmpeg.exe` (Windows)

### Issue: "Model file not found"
- **Solution**: Ensure model files are in the `model/` directory. The app will run in demo mode if models are missing.

### Issue: "TensorFlow/PyTorch installation errors"
- **Solution**: 
  - For TensorFlow: `pip install tensorflow` (CPU version) or `pip install tensorflow-gpu` (GPU version)
  - For PyTorch: Visit https://pytorch.org/get-started/locally/ for platform-specific installation

### Issue: "Port 5000 already in use"
- **Solution**: Change the port in `app.py`:
  ```python
  app.run(debug=True, host='0.0.0.0', port=5001)  # Use port 5001 instead
  ```

### Issue: "Memory errors when loading models"
- **Solution**: 
  - Close other applications
  - Use CPU-only versions of TensorFlow/PyTorch if GPU memory is limited
  - Consider using a machine with more RAM

### Issue: Audio analysis fails
- **Solution**: 
  - Verify FFmpeg is installed correctly
  - Check that audio files are in supported formats (mp3, wav, m4a, ogg, flac)
  - Check `app.log` for detailed error messages

## API Endpoints

- `GET /` - Home page
- `GET /detector` - Image detection page
- `GET /video-detection` - Video detection page
- `POST /detect_image` - Analyze uploaded image
- `POST /detect_video` - Analyze uploaded video
- `POST /webcam` - Analyze webcam capture
- `POST /api/analyze_audio` - Analyze audio file
- `POST /api/analyze_news` - Analyze news text
- `GET /generate_report/<type>/<id>` - Generate PDF report

## Notes

- The application will create necessary directories automatically on first run
- Logs are saved to `app.log` and `logs/predictions.json`
- Uploaded files are stored in `static/uploads/`
- The app runs in demo mode if models are not found (uses heuristic-based detection)

## License

This project is for educational and research purposes.

