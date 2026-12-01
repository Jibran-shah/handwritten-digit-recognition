
import torch
import torch.nn as nn
from torchvision import datasets, transforms
from torch.utils.data import DataLoader

from models.digit_recognizer import DigitRecognizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def train_model(num_epochs=5):

    transform = transforms.ToTensor()

    train_dataset = datasets.MNIST(
        root="./data",
        train=True,
        download=True,
        transform=transform
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=100,
        shuffle=True
    )

    model = DigitRecognizer().to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.001
    )

    for epoch in range(num_epochs):

        model.train()

        for images, labels in train_loader:

            images = images.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            predictions = model(images)

            loss = criterion(predictions, labels)

            loss.backward()

            optimizer.step()

        print(
            f"Epoch [{epoch + 1}/{num_epochs}], "
            f"Loss: {loss.item():.4f}"
        )

    return model


if __name__ == "__main__":

    model = train_model()

    torch.save(
        model.state_dict(),
        "checkpoints/digit_recognizer.pth"
    )

    print("Model saved successfully!")
