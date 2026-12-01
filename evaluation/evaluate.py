
import torch
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.digit_recognizer import DigitRecognizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def evaluate_model(model):

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    test_loader = DataLoader(
        test_dataset,
        batch_size=100,
        shuffle=False
    )

    model.eval()

    correct = 0
    total = 0

    wrong_predictions = []

    with torch.no_grad():

        for images, labels in test_loader:

            images = images.to(device)
            labels = labels.to(device)

            predictions = model(images)

            predicted_labels = predictions.argmax(dim=1)

            total += labels.size(0)

            correct += (predicted_labels == labels).sum().item()

            incorrect = predicted_labels != labels

            for i in range(len(labels)):

                if incorrect[i]:
                    wrong_predictions.append({
                        "actual": labels[i].item(),
                        "predicted": predicted_labels[i].item()
                    })

    accuracy = (correct / total) * 100

    print(f"Test Accuracy: {accuracy:.2f}%")
    print("Total incorrect predictions:", len(wrong_predictions))

    return accuracy, wrong_predictions
