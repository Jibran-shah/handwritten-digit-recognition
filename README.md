
# Handwritten Digit Recognition

A handwritten digit recognition project built using Python and PyTorch. It uses a neural network trained on the MNIST dataset to classify handwritten digits from 0 to 9.

## Features

- MNIST dataset loading and preprocessing
- Neural network training using PyTorch
- GPU acceleration with CUDA when available
- Model evaluation and accuracy calculation
- Saved model checkpoints
- Digit prediction using a trained model
- Interactive drawing interface using Gradio

## Technologies

- Python
- PyTorch
- Torchvision
- NumPy
- Pillow
- Gradio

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
│   └── predict.py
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

Clone the repository:

```bash
git clone YOUR_REPOSITORY_URL
cd handwritten-digit-recognition
```

Create and activate a virtual environment, then install dependencies:

```bash
pip install -r requirements.txt
```

## Train the Model

```bash
python main.py
```

This trains the model, evaluates it, and saves the trained weights in the `checkpoints/` directory.

## Make Predictions

```bash
python inference/predict.py
```

## Run the Drawing Interface

```bash
python app/app.py
```

## Dataset

This project uses the MNIST handwritten digit dataset, containing:

- 60,000 training images
- 10,000 testing images
- 10 digit classes (0–9)
- Image dimensions: 28 × 28 pixels

## License

MIT License
