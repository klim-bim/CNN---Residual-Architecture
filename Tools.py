import torch
from torch.utils.data import DataLoader, Dataset

import torch.nn as nn
import torch.optim as optim
import torchvision
import torchvision.transforms as transforms

import os
import kaggle
import Protokoll
import time
import TomlReader

PkH = Protokoll.GetProtokollHandler()
train_data = None
val_data = None
Trans_Form = None
train_loader = None
val_loader = None
optimizer = None

# Funktion zum Herunterladen und Entpacken des Datasets
# Gibt true zurück, wenn das Dataset erfolgreich heruntergeladen und entpackt wurde oder bereist vorhanden ist, andernfalls false.
# TODO: anpassen für eigene Datasets
def download_and_extract_dataset(dataset, data_dir):
    # Prüfen, ob das Dataset bereits existiert
    if not os.path.exists(data_dir):
        try:
            os.makedirs(data_dir, exist_ok=True)
            kaggle.api.authenticate()
            kaggle.api.dataset_download_files(dataset, path=data_dir, unzip=True)
            print("Dataset heruntergeladen und entpackt.")
            Protokoll.ProtokollHandler.protokolliere(PkH, "Dataset", "Dataset erfolgreich heruntergeladen und entpackt.")
            return True
        except Exception as e:
            print(f"Fehler beim Herunterladen oder Entpacken: {e}")
            Protokoll.ProtokollHandler.protokolliere(PkH, "Dataset", f"Fehler beim Herunterladen oder Entpacken: {e}")
            return False
    else:
        print("Dataset bereits vorhanden.")
        Protokoll.ProtokollHandler.protokolliere(PkH, "Dataset", "Dataset bereits vorhanden.")
        return True
    
def TransformErstellen():
    TomlLeser = TomlReader.GetTomlReader()
    # Hier wird die Transformation für die Bilder erstellt. Die Anzahl der Bilder bleibt dabei identisch.
    # Mit jeder Epoche wird hier also quasi ein "neues" Bild erstellt, da die Transformationen zufällig sind.
    global Trans_Form
    Trans_Form = transforms.Compose([
        transforms.Resize(TomlLeser.get_value("Resize")),
        transforms.CenterCrop(TomlLeser.get_value("CenterCrop")),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(TomlLeser.get_value("RandomRotation")),
        transforms.ColorJitter(TomlLeser.get_value("ColorJitter_brightness"), TomlLeser.get_value("ColorJitter_contrast")),
        transforms.ToTensor()
    ])
    return Trans_Form
  
def DatapfadeSetzen():
    #was eine blödsinnige Syntax 
    global train_data, val_data
    TomlLeser = TomlReader.GetTomlReader()
    train_path = TomlLeser.get_value("train_data_path")
    val_path = TomlLeser.get_value("val_data_path")
    train_data = torchvision.datasets.ImageFolder(root=train_path, transform=Trans_Form)
    val_data = torchvision.datasets.ImageFolder(root=val_path, transform=Trans_Form)

def LoaderErtellen():
    global train_loader, val_loader, train_data, val_data
    TomlLeser = TomlReader.GetTomlReader()
    BätchZeis = TomlLeser.get_value("batch_size")
    NumWorkers = TomlLeser.get_value("num_workers")
    PinMemory = TomlLeser.get_value("pin_memory")
    # Erstellen der DataLoader für Training und Validierung
    train_loader = DataLoader(train_data, batch_size=BätchZeis, shuffle=True, num_workers=NumWorkers, pin_memory=PinMemory)
    val_loader = DataLoader(val_data, batch_size=BätchZeis, shuffle=False, num_workers=NumWorkers, pin_memory=PinMemory)

# Die Klasse erzeugt ein Neuronales Netz
class SkinClassifierCNN(nn.Module):
    def __init__(self):
        super().__init__()

        # klassische CNN-Architektur (Bilder, Videos, Audio)
        # 1. Convolutional Layers -> Feature-Erkennung
        # 2. Pooling -> reduzieren Dimensionalität
        # 3. FC-Layer -> treffen Klassifikationsentscheidungen

        # Block 1
        self.conv1 = nn.Conv2d(3, 64, kernel_size=2, stride=2, padding=1)
        self.bn1   = nn.BatchNorm2d(64)
        self.pool1 = nn.MaxPool2d(2)

        # Block 2
        self.conv2 = nn.Conv2d(64, 128, kernel_size=2, stride=2, padding=1)
        self.bn2   = nn.BatchNorm2d(128)
        self.pool2 = nn.MaxPool2d(2)

        # Block 3
        self.conv3 = nn.Conv2d(128, 256, kernel_size=2, stride=2, padding=1)
        self.bn3   = nn.BatchNorm2d(256)
        self.pool3 = nn.MaxPool2d(2)

        # Block 4
        self.conv4 = nn.Conv2d(256, 512, kernel_size=2, stride=2, padding=1)
        self.bn4   = nn.BatchNorm2d(512)
        self.pool4 = nn.MaxPool2d(2)

        # -- 2) Compute final_length dynamically with a dummy forward pass --
        with torch.no_grad():
            dummy = torch.randn(1, 3, 128, 128)  # shape: [batch=1, channels=1, length=target_length]
            out = self.pool1(self.bn1(self.conv1(dummy)))
            out = self.pool2(self.bn2(self.conv2(out)))
            out = self.pool3(self.bn3(self.conv3(out)))
            out = self.pool4(self.bn4(self.conv4(out)))
            flat_size = out.view(1, -1).size(1)

        # -- 3) Fully Connected Layers --
        self.fc1 = nn.Linear(flat_size, 128)
        self.fc2 = nn.Linear(128, 22)

        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(p=0.4)

    def forward(self, x):
        x = self.pool1(self.relu(self.bn1(self.conv1(x))))
        x = self.pool2(self.relu(self.bn2(self.conv2(x))))
        x = self.pool3(self.relu(self.bn3(self.conv3(x))))
        x = self.pool4(self.relu(self.bn4(self.conv4(x))))

        x = x.view(x.size(0), -1)

        x = self.relu(self.fc1(x))
        x = self.dropout(x)
        x = self.fc2(x)

        return x


def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def Model_optimieren(model):
    # Hier wird der Optimizer erstellt
    global optimizer, TomlReader
    # Zu kleine Lernraten können das Training sehr langsam machen, zu hohe dagegen instabil. lr = 0.00001 ist ein guter Startwert.
    optimizer = optim.Adam(model.parameters(), lr=TomlReader.GetTomlReader().get_value("learning_rate"))
    return optimizer

# Training
def train_model(model, num_epochs, device):
    start_time = time.time()
    global train_loader, val_loader, optimizer

    # Verlustfunktion und Optimizer
    criterion = nn.CrossEntropyLoss()  # Für Mehrklassen-Klassifikation. Erwartet Labels als Ganzzahlen (0, 1, ..., num_classes-1)
    # criterion = nn.BCELoss()  # Für binäre Klassifikation. Erwartet Labels als Float (0.0 oder 1.0)

    for epoch in range(num_epochs):
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for images, labels in train_loader:
            images = images.to(device)
                               #, dtype=torch.float32)
            labels = labels.to(device)

            optimizer.zero_grad()
            #images = images.view(images.size(0), -1)
            outputs = model(images)
            loss = criterion(outputs, labels)  # labels NICHT umwandeln!
            loss.backward()
            optimizer.step()

            running_loss += loss.item()

            _, predicted = torch.max(outputs, dim=1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / len(train_loader)
        train_accuracy = 100 * correct / total

        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:

                images = images.to(device, dtype=torch.float32)
                labels = labels.to(device)

                #images = images.view(images.size(0), -1)
                outputs = model(images)
                loss = criterion(outputs, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(outputs.data, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()    


        val_loss /= len(val_loader.dataset)
        val_accuracy = 100 * val_correct / val_total

        elapsed = time.time() - start_time

        print(f"Epoch [{epoch+1}/{num_epochs}] "
              f"Train Looss: {train_loss:.4f} "
              f"Train Accuracy: {train_accuracy:.2f}% "
              f"Val Loss: {val_loss:.4f} "
              f"Val Accuracy: {val_accuracy:.2f}% "
              f"Zeit: {elapsed:.2f} s")
           
        Protokoll.ProtokollHandler.protokolliere(PkH, "Training", f"Epoch [{epoch+1}/{num_epochs}], Train Loss: {running_loss/len(train_loader):.4f}, Train Accuracy: {train_accuracy:.2f}%, Val Loss: {val_loss:.4f}, Val Accuracy: {val_accuracy:.2f}%")

# Modell speichern
def Speichern(model):
    if not os.path.exists('models'):
        os.makedirs('models')

    torch.save(model.state_dict(), TomlReader.GetTomlReader().get_value("Modelpfad_ausgehend"))
    print("Modell gespeichert.")
    
    Protokoll.ProtokollHandler.protokolliere(PkH, "Speichern", "Modell erfolgreich gespeichert.")
    Protokoll.ProtokollHandler.speichere_als_datei(PkH)
    return True