import os
import numpy as np
import tensorflow as tf
from tensorflow.keras.preprocessing.image import img_to_array, load_img
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import cv2

# Step 1: Load and Preprocess the Dataset
img_size = 64  # Adjust to your image size

# Function to load and preprocess the dataset
def load_data(asl_dataset):
    images = []
    labels = []

    # Loop through each folder (representing an alphabet letter)
    for label_folder in os.listdir(asl_dataset):
        folder_path = os.path.join(asl_dataset, label_folder)
        
        if os.path.isdir(folder_path):  # Ensure it is a folder
            for image_file in os.listdir(folder_path):
                img_path = os.path.join(folder_path, image_file)
                if image_file.lower().endswith(('.png', '.jpg', '.jpeg')):
                    img = load_img(img_path, target_size=(img_size, img_size))
                    img = img_to_array(img) / 255.0  # Normalize the image
                    images.append(img)
                    labels.append(label_folder)  # Use the folder name as the label

    return np.array(images), np.array(labels)

# Load images and labels
asl_dataset = 'asl_dataset'  # Dataset folder path
images, labels = load_data(asl_dataset)

# Step 2: Encode labels and split data
label_encoder = LabelEncoder()
labels_encoded = label_encoder.fit_transform(labels)

# Save the label classes for later use in prediction
np.save('classes.npy', label_encoder.classes_)  # Save classes as 'classes.npy'

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(images, labels_encoded, test_size=0.2, random_state=42)

# Step 3: Build and compile the CNN model
model = tf.keras.models.Sequential([
    tf.keras.layers.Conv2D(32, (3, 3), activation='relu', input_shape=(img_size, img_size, 3)),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Conv2D(64, (3, 3), activation='relu'),
    tf.keras.layers.MaxPooling2D(pool_size=(2, 2)),
    tf.keras.layers.Flatten(),
    tf.keras.layers.Dense(128, activation='relu'),
    tf.keras.layers.Dense(len(np.unique(labels)), activation='softmax')  # Output layer
])

# Compile the model
model.compile(optimizer='adam', loss='sparse_categorical_crossentropy', metrics=['accuracy'])

# Step 4: Train the model (No history output here)
model.fit(X_train, y_train, epochs=10, validation_data=(X_test, y_test))

# Save the trained model
model.save('asl_model.h5')
print("Model saved as 'asl_model.h5'.")

# Step 5: Calculate the final accuracy on the test data
final_loss, final_accuracy = model.evaluate(X_test, y_test, verbose=0)
print(f"Final model accuracy on test data: {final_accuracy*100:.2f}%")

# Save the final accuracy to a text file (optional)
with open('final_accuracy.txt', 'w') as f:
    f.write(f"{final_accuracy*100:.2f}%")  # Save final accuracy as a text file
print(f"Final accuracy saved: {final_accuracy*100:.2f}%")

# Step 6: Set up camera for real-time detection (Optional)
# Load the trained model
model = tf.keras.models.load_model('asl_model.h5')
