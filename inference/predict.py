
import torch

from models.digit_recognizer import DigitRecognizer


device = torch.device("cuda" if torch.cuda.is_available() else "cpu")


def load_model():

    model = DigitRecognizer().to(device)

    model.load_state_dict(
        torch.load(
            "checkpoints/digit_recognizer.pth",
            map_location=device,
            weights_only=True
        )
    )

    model.eval()

    return model


def predict_digit(model, image):

    image = image.unsqueeze(0).to(device)

    with torch.no_grad():

        predictions = model(image)

        predicted_label = predictions.argmax(dim=1).item()

    return predicted_label


if __name__ == "__main__":

    from torchvision import datasets, transforms

    model = load_model()

    test_dataset = datasets.MNIST(
        root="./data",
        train=False,
        download=True,
        transform=transforms.ToTensor()
    )

    image, actual_label = test_dataset[0]

    predicted_label = predict_digit(model, image)

    print("Actual digit:", actual_label)
    print("Predicted digit:", predicted_label)
