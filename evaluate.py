
import tensorflow as tf
import numpy as np
import matplotlib.pyplot as plt

from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)

# Settings
IMAGE_SIZE = (128, 128)
BATCH_SIZE = 32
TEST_DIR = "dataset/test"

# Load trained model
model = tf.keras.models.load_model(
    "model/tomato_disease_model.keras"
)

# Load test images
test_data = tf.keras.utils.image_dataset_from_directory(
    TEST_DIR,
    image_size=IMAGE_SIZE,
    batch_size=BATCH_SIZE,
    shuffle=False
)

class_names = test_data.class_names

# Evaluate overall loss and accuracy
loss, accuracy = model.evaluate(test_data)

print("\nTest Loss:", round(loss, 4))
print("Test Accuracy:", round(accuracy * 100, 2), "%")

# Get actual labels
actual_labels = np.concatenate([
    labels.numpy() for images, labels in test_data
])

# Get model predictions
predictions = model.predict(test_data)
predicted_labels = np.argmax(predictions, axis=1)

# Classification report
print("\nClassification Report:")
print(
    classification_report(
        actual_labels,
        predicted_labels,
        target_names=class_names
    )
)

# Confusion matrix
cm = confusion_matrix(actual_labels, predicted_labels)

display = ConfusionMatrixDisplay(
    confusion_matrix=cm,
    display_labels=class_names
)

display.plot(cmap="Blues", xticks_rotation=45)
plt.title("Tomato Leaf Disease - Confusion Matrix")
plt.tight_layout()

plt.savefig("model/confusion_matrix.png")
plt.show()

print("\nConfusion matrix saved successfully!")
