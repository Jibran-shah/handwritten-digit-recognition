
import torch

from training.train import train_model
from evaluation.evaluate import evaluate_model


def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Using device:", device)

    model = train_model(num_epochs=5)

    evaluate_model(model)

    torch.save(
        model.state_dict(),
        "checkpoints/digit_recognizer.pth"
    )

    print("Model saved successfully!")


if __name__ == "__main__":
    main()
