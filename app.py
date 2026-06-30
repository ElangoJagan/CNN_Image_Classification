import os
from flask import Flask, request, render_template
from werkzeug.utils import secure_filename

from src.pipeline.predict_pipeline import PredictionPipeline
from src.logger import Logger

# Initialize logger
_logger_obj = Logger('FlaskWebApp')
logger = _logger_obj.get_logger()

# Initialize Flask App
app = Flask(__name__)

# Configure Upload Folder (Must be inside 'static' so HTML can display the image)
UPLOAD_FOLDER = os.path.join('static', 'uploads')
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER

# Security: Only allow specific image formats
ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg'}

def allowed_file(filename):
    """Checks if the uploaded file has a valid image extension."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS


@app.route('/', methods=['GET'])
def index():
    """Renders the homepage with the file upload form."""
    return render_template('index.html')


@app.route('/predict', methods=['POST'])
def predict():
    """Handles the image upload, runs the prediction, and shows the result."""
    try:
        # 1. Check if a file was actually submitted
        if 'file' not in request.files:
            logger.warning("No file part in the request")
            return render_template('index.html', error="Please select a file to upload.")
            
        file = request.files['file']
        
        # 2. Check if the user clicked submit without selecting a file
        if file.filename == '':
            logger.warning("No file selected by user")
            return render_template('index.html', error="No file selected. Please try again.")
            
        # 3. Validate and save the file
        if file and allowed_file(file.filename):
            # secure_filename prevents hackers from uploading files named "../../script.sh"
            filename = secure_filename(file.filename)
            file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
            file.save(file_path)
            
            logger.info(f"Image successfully saved to {file_path}")
            
            # 4. Initialize Pipeline and Predict
            pipeline = PredictionPipeline()
            result = pipeline.predict(file_path)
            
            # 5. Render the result page, passing the prediction and the image path
            return render_template(
                'result.html', 
                label=result['label'], 
                confidence=result['confidence'],
                image_path=file_path
            )
        else:
            logger.warning(f"Invalid file type attempted: {file.filename}")
            return render_template('index.html', error="Invalid file format. Please upload a PNG, JPG, or JPEG.")
            
    except Exception as e:
        logger.error(f"Error during prediction: {e}")
        return render_template('index.html', error="An internal error occurred during prediction.")


if __name__ == "__main__":
    # Runs the Flask server on port 5000
    app.run(host="0.0.0.0", port=5000, debug=True)