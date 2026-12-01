# Handwritten Digit Recognition

A handwritten digit recognition application built using Python and PyTorch. It uses a Convolutional Neural Network (CNN) trained on the MNIST dataset to recognize handwritten digits from 0 to 9.

## Features

- MNIST dataset loading and preprocessing
- Convolutional Neural Network (CNN) architecture
- Image feature extraction using convolutional and pooling layers
- Model training using PyTorch
- GPU acceleration with CUDA when available
- Model evaluation and accuracy calculation
- Saved model checkpoints
- Digit prediction using a trained model
- Image preprocessing with cropping, resizing, normalization, and center-of-mass alignment
- Interactive digit drawing interface using Streamlit
- Real-time drawing input and digit recognition

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Streamlit
- Streamlit Drawable Canvas

## Python Compatibility

Recommended Python version:

- **Python 3.12.x** – Recommended and tested environment.

Other potentially compatible versions:

- Python 3.10.x
- Python 3.11.x

Compatibility with other Python versions depends on the installed PyTorch, Torchvision, and Streamlit dependencies.

Python 3.12 is recommended for a consistent development environment.

## Project Structure

```text
handwritten-digit-recognition/
│
├── app/
│   ├── __init__.py
│   └── app.py
│
├── checkpoints/
│   └── digit_recognizer.pth
│
├── data/
│
├── evaluation/
│   ├── __init__.py
│   └── evaluate.py
│
├── inference/
│   ├── __init__.py
│   ├── predict.py
│   └── preprocess.py
│
├── models/
│   ├── __init__.py
│   └── digit_recognizer.py
│
├── training/
│   ├── __init__.py
│   └── train.py
│
├── main.py
├── requirements.txt
└── README.md
```

## Installation

### 1. Clone the repository

```bash
git clone YOUR_REPOSITORY_URL
cd handwritten-digit-recognition
```

### 2. Create a virtual environment

Using Python 3.12:

```bash
py -3.12 -m venv venv
```

### 3. Activate the virtual environment

Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Linux/macOS:

```bash
source venv/bin/activate
```

### 4. Upgrade pip

```bash
python -m pip install --upgrade pip
```

### 5. Install dependencies

```bash
python -m pip install -r requirements.txt
```

If using an NVIDIA GPU with CUDA 12.6-compatible PyTorch wheels, install PyTorch using the appropriate CUDA index configured for your environment.

## Train the Model

Run the main script from the project root:

```bash
python main.py
```

This trains the CNN using the MNIST dataset, evaluates its performance, and saves the trained model weights in the `checkpoints/` directory.

**Note:** The model must be trained again whenever its architecture changes.

## Model Architecture

The project uses a Convolutional Neural Network consisting of:

- First convolutional layer: 1 input channel and 32 output channels.
- First max-pooling layer: Reduces spatial dimensions.
- Second convolutional layer: 32 input channels and 64 output channels.
- Second max-pooling layer: Further reduces spatial dimensions.
- Flatten layer: Converts feature maps into a one-dimensional vector.
- Fully connected layer: 128 neurons.
- Output layer: 10 classes representing digits 0–9.

The network receives grayscale images of size 28 × 28 pixels.

## Image Preprocessing

Before prediction, drawn digits undergo preprocessing:

- Conversion to grayscale.
- Color inversion.
- Contrast adjustment.
- Digit boundary detection and cropping.
- Proportional resizing to fit within 20 × 20 pixels.
- Placement on a 28 × 28 black canvas.
- Center-of-mass alignment.
- Pixel normalization between 0 and 1.

This helps make user-drawn digits more consistent with the MNIST input format.

## Make Predictions

Run the prediction module:

```bash
python -m inference.predict
```

## Run the Drawing Interface

Launch the Streamlit application from the project root:

```bash
python -m streamlit run app/app.py
```

The interface allows users to draw a handwritten digit and submit it for recognition using the trained CNN model.

## Dataset

This project uses the MNIST handwritten digit dataset, containing:

- 60,000 training images.
- 10,000 testing images.
- 10 digit classes (0–9).
- Image dimensions: 28 × 28 pixels.
- Grayscale image format.

## License

MIT License