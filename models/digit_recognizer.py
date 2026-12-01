
import torch.nn as nn


class DigitRecognizer(nn.Module):

    def __init__(self):
        super().__init__()

        # Convolutional feature extraction
        self.conv1 = nn.Conv2d(
            in_channels=1,
            out_channels=32,
            kernel_size=3,
            padding=1
        )

        self.conv2 = nn.Conv2d(
            in_channels=32,
            out_channels=64,
            kernel_size=3,
            padding=1
        )

        # Downsampling
        self.pool = nn.MaxPool2d(
            kernel_size=2,
            stride=2
        )

        self.relu = nn.ReLU()

        # Classification
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(64 * 7 * 7, 128)

        self.output = nn.Linear(128, 10)

    def forward(self, x):

        # First convolution block
        x = self.conv1(x)
        x = self.relu(x)
        x = self.pool(x)

        # Second convolution block
        x = self.conv2(x)
        x = self.relu(x)
        x = self.pool(x)

        # Fully connected layers
        x = self.flatten(x)

        x = self.fc1(x)
        x = self.relu(x)

        x = self.output(x)

        return x
