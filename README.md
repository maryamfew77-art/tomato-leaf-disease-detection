# LeafCare AI – Tomato Leaf Disease Classification Using CNN

## Project Overview

LeafCare AI is an image classification project that uses a Convolutional Neural Network (CNN) to identify tomato leaf conditions from uploaded images.

The system classifies tomato leaves into three categories:

- Healthy
- Early Blight
- Late Blight

The project provides a simple web interface built with Streamlit, allowing users to upload a tomato leaf image and receive a prediction with its confidence score and basic care information.

## Objectives

- Develop an image classification model using CNN.
- Identify three tomato leaf categories.
- Train and evaluate the model using the PlantVillage dataset.
- Build a user-friendly web application using Streamlit.
- Display prediction results and basic disease information.

## Technologies Used

- Python
- TensorFlow and Keras
- NumPy
- Matplotlib
- Pillow (PIL)
- Scikit-learn
- Streamlit

## Dataset

The project uses selected tomato leaf images from the PlantVillage dataset.

| Class | Number of Images |
|---|---:|
| Early Blight | 1,000 |
| Healthy | 1,591 |
| Late Blight | 1,909 |
| **Total** | **4,500** |

### Dataset Split

- Training: 3,149 images
- Validation: 675 images
- Testing: 676 images

## CNN Model Architecture

The model uses the following layers:

1. Input layer (128 × 128 × 3)
2. Rescaling layer
3. Convolutional layer (32 filters)
4. Max Pooling layer
5. Convolutional layer (64 filters)
6. Max Pooling layer
7. Convolutional layer (128 filters)
8. Max Pooling layer
9. Flatten layer
10. Dense layer (128 neurons, ReLU)
11. Dropout layer (0.5)
12. Output layer (3 neurons, Softmax)

### Training Configuration

- Optimizer: Adam
- Loss Function: Sparse Categorical Crossentropy
- Batch Size: 32
- Epochs: 15

## Model Performance

| Metric | Result |
|---|---:|
| Training Accuracy | 97.08% |
| Validation Accuracy | 93.04% |
| Test Accuracy | 92.6% |
| Test Loss | 0.1824 |

The model was evaluated using unseen test images.

## Application Features

- Upload tomato leaf images.
- Predict Healthy, Early Blight, or Late Blight.
- Display prediction confidence.
- Show basic disease descriptions.
- Provide suggested care information.
- Simple and user-friendly Streamlit interface.

## Project Structure

```text
Tomato-Leaf-Disease-Detection/
│
├── dataset/
│   ├── raw/
│   ├── train/
│   ├── val/
│   └── test/
│
├── model/
│   ├── tomato_disease_model.keras
│   ├── training_accuracy.png
│   └── confusion_matrix.png
│
├── docs/
│   └── screenshots/
│
├── .venv/
│
├── app.py
├── train.py
├── evaluate.py
├── split_dataset.py
├── requirements.txt
└── README.md
```

## How to Run the Project

### 1. Clone or download the project

### 2. Create and activate a virtual environment

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
```

### 3. Install dependencies

```powershell
python -m pip install -r requirements.txt
```

### 4. Run the application

```powershell
python -m streamlit run app.py
```

The application will open in your web browser.

**Note:** The trained model file must be available in the `model` folder to run the application. The dataset is required if you want to retrain the model.

## Limitations

- The model supports only three tomato leaf categories.
- Predictions depend on image quality and similarity to the training dataset.
- Performance on real-world field images may differ from test-set performance.
- This project is an educational prototype and is not a replacement for professional agricultural diagnosis.

## Conclusion

LeafCare AI demonstrates how CNN-based deep learning can be used for tomato leaf image classification. The project combines image preprocessing, model training, evaluation, and a Streamlit web application into one working system.

## Author

Developed as an individual academic project.
