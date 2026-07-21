import os
import numpy as np
import tensorflow as tf
from flask import Flask, render_template, request, redirect, url_for
from werkzeug.utils import secure_filename
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder

# Set up Flask app
app = Flask(__name__)
app.config['UPLOAD_FOLDER'] = 'uploads'
app.config['ALLOWED_EXTENSIONS'] = {'png', 'jpg', 'jpeg'}
app.secret_key = os.urandom(24)  # Secret key for session

# Load the trained model and label encoder
model = tf.keras.models.load_model('asl_model.h5')
label_encoder = np.load('classes.npy', allow_pickle=True)

# Function to check allowed file types
def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in app.config['ALLOWED_EXTENSIONS']

# Route for the home page
@app.route('/')
def index():
    return render_template('index.html')

# Route for handling file uploads
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return redirect(request.url)
    
    file = request.files['file']
    
    if file.filename == '':
        return redirect(request.url)
    
    if file and allowed_file(file.filename):
        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config['UPLOAD_FOLDER'], filename)
        file.save(file_path)

        # Process the uploaded image and make a prediction
        img = load_img(file_path, target_size=(64, 64))  # Resize to model input size
        img = img_to_array(img) / 255.0
        img = np.expand_dims(img, axis=0)

        prediction = model.predict(img)
        predicted_label = label_encoder[np.argmax(prediction)]

        # Calculate accuracy on the test set
        accuracy = calculate_accuracy()

        # Render the result.html template with prediction and accuracy
        return render_template('result.html', label=predicted_label, filename=filename, accuracy=accuracy)

# Route to display the uploaded image and prediction result
@app.route('/uploads/<filename>')
def uploaded_file(filename):
    return redirect(url_for('static', filename='uploads/' + filename))

# Function to load and preprocess dataset for accuracy calculation
def load_data(asl_dataset):
    images = []
    labels = []

    for label_folder in os.listdir(asl_dataset):
        folder_path = os.path.join(asl_dataset, label_folder)
        if os.path.isdir(folder_path):
            for image_file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, image_file)
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img = load_img(img_path, target_size=(64, 64))
                    img = img_to_array(img) / 255.0
                    images.append(img)
                    labels.append(label_folder)

    return np.array(images), np.array(labels)

# Function to calculate the accuracy of the model
def calculate_accuracy():
    # Load and preprocess the dataset
    asl_dataset = 'asl_dataset'  # Path to dataset folder
    images, labels = load_data(asl_dataset)

    # Encode labels
    label_encoder = LabelEncoder()
    labels_encoded = label_encoder.fit_transform(labels)

    # Split dataset into train/test sets
    X_train, X_test, y_train, y_test = train_test_split(images, labels_encoded, test_size=0.2, random_state=42)

    # Evaluate the model
    accuracy = model.evaluate(X_test, y_test, verbose=0)[1]  # Get accuracy from evaluation
    return accuracy

# Route to view model accuracy
@app.route('/accuracy')
def accuracy():
    # Calculate accuracy on the test set
    accuracy = calculate_accuracy()

    # Render the accuracy.html template with accuracy
    return render_template('accuracy.html', accuracy=accuracy)

if __name__ == '__main__':
    app.run(debug=True)
