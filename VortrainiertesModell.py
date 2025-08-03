import torch
import torch.nn as nn
from torchvision import datasets, transforms, models
from torch.utils.data import DataLoader
# import typer
import TomlReader
from pathlib import Path
# import mlflow
# import mlflow.pytorch

# app = typer.Typer()

# @app.command()
def train(
    data_dir: str = TomlReader.GetTomlReader().get_data_dir(),
    epochs: int = TomlReader.GetTomlReader().get_value("num_epochs"),
    lr: float = TomlReader.GetTomlReader().get_value("learning_rate"),
    batch_size: int = TomlReader.GetTomlReader().get_value("batch_size"),
    model_out: str = TomlReader.GetTomlReader().get_value("Modelpfad_ausgehend"),
    log_mlflow: bool = True,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    # typer.echo(f"Training on device: {device}")
    print(f"Training on device: {device}")

    data_path = Path(data_dir)

    # Transforms
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])
    ])

    # Dataset
    dataset = datasets.ImageFolder(root=data_path, transform=transform)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    num_classes = len(dataset.classes)
    # typer.echo(f"Detected classes: {dataset.classes}")
    print(f"Detected classes: {dataset.classes}")

    # Model: ResNet18
    model = models.resnet18(pretrained=True)
    for param in model.parameters():
        param.requires_grad = False  # freeze base

    model.fc = nn.Linear(model.fc.in_features, num_classes)
    model = model.to(device)

    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.fc.parameters(), lr=lr)

    # if log_mlflow:
    #     mlflow.start_run()
    #     mlflow.log_param("model", "resnet18")
    #     mlflow.log_param("epochs", epochs)
    #     mlflow.log_param("lr", lr)
    #     mlflow.log_param("batch_size", batch_size)

    # Training
    model.train()

    print("Starting training...")
    for epoch in range(epochs):
        total_loss = 0.0
        correct = 0
        total = 0

        for images, labels in dataloader:
            images, labels = images.to(device), labels.to(device)

            outputs = model(images)
            loss = criterion(outputs, labels)

            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            total_loss += loss.item() * images.size(0)
            _, predicted = torch.max(outputs, 1)
            correct += (predicted == labels).sum().item()
            total += labels.size(0)

        acc = correct / total
        avg_loss = total_loss / total
        # typer.echo(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} - Acc: {acc:.4f}")
        print(f"Epoch [{epoch+1}/{epochs}] - Loss: {avg_loss:.4f} - Acc: {acc:.4f}")

        # if log_mlflow:
        #     mlflow.log_metric("loss", avg_loss, step=epoch)
        #     mlflow.log_metric("accuracy", acc, step=epoch)

    # Save model
    Path(model_out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), model_out)
    # typer.echo(f"Model saved to {model_out}")

    # if log_mlflow:
    #     mlflow.pytorch.log_model(model, "resnet_model")
    #     mlflow.end_run()


# if __name__ == "__main__":
#     app()
