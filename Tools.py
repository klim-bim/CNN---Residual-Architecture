import torch
from torch.utils.data import DataLoader, Dataset

import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import zipfile
import os
import kaggle
import Protokoll

# Name des Datasets und Zielverzeichnis
# dataset = "pacificrm/skindiseasedataset"
# data_dir = "./skindiseasedataset"

# Funktion zum Herunterladen und Entpacken des Datasets
# Gibt true zurück, wenn das Dataset erfolgreich heruntergeladen und entpackt wurde oder bereist vorhanden ist, andernfalls false.
def download_and_extract_dataset(dataset, data_dir):
    # Prüfen, ob das Dataset bereits existiert
    if not os.path.exists(data_dir):
        try:
            os.makedirs(data_dir, exist_ok=True)
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files(dataset, path=data_dir, unzip=True)
            print("Dataset heruntergeladen und entpackt.")
            Protokoll.ProtokollHandler.protokolliere("Dataset", "Dataset erfolgreich heruntergeladen und entpackt.")
            return True
        except Exception as e:
            print(f"Fehler beim Herunterladen oder Entpacken: {e}")
            Protokoll.ProtokollHandler.protokolliere("Dataset", f"Fehler beim Herunterladen oder Entpacken: {e}")
            return False
    else:
        print("Dataset bereits vorhanden.")
        Protokoll.ProtokollHandler.protokolliere("Dataset", "Dataset bereits vorhanden.")
        return True
    
  
# Datenvorbereitung
transform = transforms.Compose([
    transforms.Resize((128, 128)),
    transforms.ToTensor(),
])

train_data = torchvision.datasets.ImageFolder(root='C:/Users/BanKiBoon/Projekte/DrSkinner/skindiseasedataset/SkinDisease/SkinDisease/train', transform=transform)
val_data = torchvision.datasets.ImageFolder(root='C:/Users/BanKiBoon/Projekte/DrSkinner/skindiseasedataset/SkinDisease/SkinDisease/test', transform=transform)

train_loader = DataLoader(train_data, batch_size=32, shuffle=True)
val_loader = DataLoader(val_data, batch_size=32, shuffle=False)

num_classes = len(train_data.classes) 

# Die Methoder Erzeugt ein Neuronales Netz
def create_neural_network(input_size):
    model = nn.Sequential(
        nn.Linear(input_size, 128),
        nn.ReLU(),
        nn.Linear(128, 128),
        nn.ReLU(),
        nn.Linear(128, num_classes)  # <- 128 statt 64
    )
    return model

# Verlustfunktion und Optimizer
criterion = nn.CrossEntropyLoss()  # Für Mehrklassen-Klassifikation. Erwartet Labels als Ganzzahlen (0, 1, ..., num_classes-1)
# criterion = nn.BCELoss()  # Für binäre Klassifikation. Erwartet Labels als Float (0.0 oder 1.0)

def Model_optimieren(model):
    # Hier wird der Optimizer erstellt
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    return optimizer

# Training
def train_model(model, optimizer, num_epochs):
    model.train()
    for epoch in range(num_epochs):
        running_loss = 0.0
        for images, labels in train_loader:
            optimizer.zero_grad()
            images = images.view(images.size(0), -1)
            outputs = model(images)
            loss = criterion(outputs, labels)  # labels NICHT umwandeln!
            loss.backward()
            optimizer.step()
            running_loss += loss.item()
        print(f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")
        Protokoll.ProtokollHandler.protokolliere("Training", f"Epoch [{epoch+1}/{num_epochs}], Loss: {running_loss/len(train_loader):.4f}")

# Modell speichern
def Speichern(model):
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), 'models/DrSkinner_model.pth')
    print("Modell gespeichert.")
    Protokoll.ProtokollHandler.protokolliere("Speichern", "Modell erfolgreich gespeichert.")
    Protokoll.ProtokollHandler.speichere_als_datei()
    return True