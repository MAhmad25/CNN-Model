# MNIST Digit Classification using Perceptron, ANN, and CNN

This notebook demonstrates the process of classifying handwritten digits from the MNIST dataset using three different neural network architectures: a simple Perceptron, a Multi-Layer Perceptron (ANN), and a Convolutional Neural Network (CNN).

## Table of Contents

1.    [Data Loading and Initial Exploration](#data-loading-and-initial-exploration)
2.    [Data Preprocessing](#data-preprocessing)
3.    [Model Definitions](#model-definitions)
4.    [Model Training](#model-training)
5.    [Model Evaluation and Visualization](#model-evaluation-and-visualization)

---

## 1. Data Loading and Initial Exploration

The MNIST dataset, consisting of grayscale images of handwritten digits (0-9), is loaded using `kagglehub` and `pandas`. The dataset is split into training and testing sets. Basic exploration includes checking the dimensions and first few rows of the data.

- **Training Data Shape:** (60000, 785)
- **Testing Data Shape:** (10000, 785)

Each row represents an image, with the first column being the 'label' (the actual digit) and the subsequent 784 columns representing the 28x28 pixel values of the image.

## 2. Data Preprocessing

Before feeding the data into the neural networks, several preprocessing steps are performed:

- **Separation of Features and Labels:** The 'label' column is separated from the pixel data to create `X_train`, `y_train`, `X_test`, and `y_test`.
- **Normalization:** Pixel values, originally ranging from 0 to 255, are converted to `float32` and scaled down to the range [0, 1] by dividing by 255.0. This helps in faster and more stable training.
- **Reshaping for Models:**
     - For Perceptron and ANN: Images are reshaped from a 1D array of 784 pixels to a 2D array (28x28) for the `Input` layer, and then flattened back to 1D by the `Flatten` layer within the model.
     - For CNN: Images are reshaped to a 4D tensor (number of samples, 28, 28, 1), where '1' represents the single color channel (grayscale).
- **One-Hot Encoding:** The categorical labels (`y_train`, `y_test`) are converted into a one-hot encoded format (`y_train_cat`, `y_test_cat`) using `tf.keras.utils.to_categorical`. This is necessary for models using `categorical_crossentropy` as a loss function.

## 3. Model Definitions

Three different neural network models are defined for digit classification:

| Model Name     | Type of Network              | Key Layers and Activation Functions                                                                                                                                                                                                                                                                                  | Output Layer      |
| :------------- | :--------------------------- | :------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------------- | :---------------- |
| **Perceptron** | Single-layer Perceptron      | `Input(shape=(28,28))`, `Flatten()`, `Dense(10, activation='softmax')`                                                                                                                                                                                                                                               | 10 units, softmax |
| **ANN**        | Multi-layer Perceptron       | `Input(shape=(28,28))`, `Flatten()`, `Dense(128, activation='relu')`, `Dense(64, activation='relu')`, `Dense(32, activation='relu')`, `Dense(10, activation='softmax')`                                                                                                                                              | 10 units, softmax |
| **CNN**        | Convolutional Neural Network | `Conv2D(32, (3,3), activation='relu', input_shape=(28,28,1))`, `MaxPooling2D((2,2))`, `Conv2D(64, (3,3), activation='relu')`, `MaxPooling2D((2,2))`, `Flatten()`, `Dense(128, activation='relu')`, `Dropout(0.5)`, `Dense(64, activation='relu')`, `Dense(32, activation='relu')`, `Dense(10, activation='softmax')` | 10 units, softmax |

All models use `softmax` activation in their final layer, which is suitable for multi-class classification, outputting probabilities for each of the 10 digit classes. The CNN also incorporates `Dropout` for regularization to prevent overfitting.

## 4. Model Training

Each model is compiled with the `adam` optimizer, `categorical_crossentropy` loss function (suitable for one-hot encoded labels), and `accuracy` as the metric. They are then trained using the `fit` method on the respective preprocessed training data (`X_train_img`, `y_train_cat` or `X_train_cnn`, `y_train_cat`) and validated on the test set (`X_test_img`, `y_test_cat` or `X_test_cnn`, `y_test_cat`). The training history (loss and accuracy over epochs) for each model is stored.

- **Perceptron Training:** 10 epochs, batch size 15.
- **ANN Training:** 5 epochs, batch size 32.
- **CNN Training:** 5 epochs, batch size 32.

## 5. Model Evaluation and Visualization

The performance of each model is evaluated and visualized through various plots:

- **Validation Accuracy and Loss per Epoch:** Line graphs are generated for each model, showing how `val_accuracy` and `val_loss` changed over the training epochs. This helps in understanding the learning progression and identifying potential overfitting.
- **Combined Training Accuracy Plot:** A single line graph compares the `accuracy` (training accuracy) of all three models against epochs, providing a quick visual comparison of their learning curves.
- **Sample Image Predictions:** A selection of random images from the test set are displayed. For each image, its true label is shown, along with the predicted labels from the Perceptron, ANN, and CNN models. This visual inspection helps to understand how well each model performs on individual examples and where they might differ in their predictions.
