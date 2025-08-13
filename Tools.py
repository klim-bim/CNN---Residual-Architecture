import torch
from torch.utils.data import DataLoader, Dataset, Subset, WeightedRandomSampler
import numpy as np

import torch.nn as nn
import torch.optim as optim
from torch.optim.lr_scheduler import StepLR, ReduceLROnPlateau
import torchvision
import torchvision.transforms as transforms
from sklearn.model_selection import train_test_split

import os
import Protokoll
import time
import datetime
import TomlReader
import dataset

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
        import kaggle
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
        
        return True


# Erstellung der Transformation für die Trainingsphase
def TrainTransformErstellen():
    TomlLeser = TomlReader.GetTomlReader()
    global Train_Trans_Form
    Train_Trans_Form = transforms.Compose([
        transforms.Resize(TomlLeser.get_value("Resize")),
        transforms.RandomResizedCrop(
            TomlLeser.get_value("CenterCrop"),
            scale=tuple(TomlLeser.get_value("RandomResizedCrop_scale")),
            ratio=tuple(TomlLeser.get_value("RandomResizedCrop_ratio"))
        ),
        transforms.RandomHorizontalFlip(p=TomlLeser.get_value("RandomHorizontalFlip_p")),
        transforms.RandomVerticalFlip(p=TomlLeser.get_value("RandomVerticalFlip_p")),
        transforms.RandomRotation(TomlLeser.get_value("RandomRotation")),
        transforms.RandomAffine(
            degrees=TomlLeser.get_value("RandomAffine_degrees"),
            translate=tuple(TomlLeser.get_value("RandomAffine_translate")),
            scale=tuple(TomlLeser.get_value("RandomAffine_scale")),
            shear=TomlLeser.get_value("RandomAffine_shear")
        ),
        transforms.RandomPerspective(
            distortion_scale=TomlLeser.get_value("RandomPerspective_distortion_scale"),
            p=TomlLeser.get_value("RandomPerspective_p")
        ),
        transforms.ColorJitter(
            brightness=TomlLeser.get_value("ColorJitter_brightness"),
            contrast=TomlLeser.get_value("ColorJitter_contrast"),
            saturation=TomlLeser.get_value("ColorJitter_saturation"),
            hue=TomlLeser.get_value("ColorJitter_hue")
        ),
        transforms.GaussianBlur(
            kernel_size=TomlLeser.get_value("GaussianBlur_kernel_size"),
            sigma=tuple(TomlLeser.get_value("GaussianBlur_sigma"))
        ),
        transforms.RandomGrayscale(p=TomlLeser.get_value("RandomGrayscale_p")),
        transforms.RandomInvert(p=TomlLeser.get_value("RandomInvert_p")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                            std=[0.229, 0.224, 0.225])
    ])
    return Train_Trans_Form


# Transformation für die Validierungsphase. Weniger Transformation, damit echte Fotos validiert werden
def ValTransformErstellen():
    TomlLeser = TomlReader.GetTomlReader()
    global Val_Trans_Form
    Val_Trans_Form = transforms.Compose([
        transforms.Resize(TomlLeser.get_value("Resize")),
        transforms.CenterCrop(TomlLeser.get_value("CenterCrop")),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                         std=[0.229, 0.224, 0.225])
    ])
    return Val_Trans_Form


# Klassen(Krankheien) mit weniger Bildern werden hier so gewichtet, dass sie öfter ins Training laufen
def class_weighter ():
    targets = [label for _, label in train_data]  # train_data = Subset(...)
    class_counts = np.bincount(targets)
    class_weights = 1. / class_counts
    sample_weights = [class_weights[label] for label in targets]
    return sample_weights


def DatapfadeSetzen():
    global train_data, val_data, dummy_root

    TomlLeser = TomlReader.GetTomlReader()
    full_path = TomlLeser.get_value("train_data_path")

    # Gesamtdaten (noch ohne transform)
    #full_dataset = torchvision.datasets.ImageFolder(root=full_path)
    #dummy_root = dataset.filtered_classes_loader(TomlLeser.get_value("train_data_path"), TomlLeser.get_value("min_photos"), TomlLeser.get_value("max_photos"))
    full_dataset = torchvision.datasets.ImageFolder(root=full_path)
    num_classes = len(full_dataset.classes)

    # Index-Aufteilung (manuell, ohne sklearn)
    indices = list(range(len(full_dataset)))
    train_idx, val_idx = train_test_split(indices, test_size=float(TomlLeser.get_value("test_size")), shuffle=True)

    # Subsets mit individuellem Transform
    train_data = Subset(torchvision.datasets.ImageFolder(root=full_path, transform=Train_Trans_Form), train_idx)
    val_data = Subset(torchvision.datasets.ImageFolder(root=full_path, transform=Val_Trans_Form), val_idx)


def LoaderErtellen():
    global train_loader, val_loader, train_data, val_data
    TomlLeser = TomlReader.GetTomlReader()
    BätchZeis = TomlLeser.get_value("batch_size")

    NumWorkers = TomlLeser.get_value("num_workers")
    PinMemory = TomlLeser.get_value("pin_memory")

    # Seltene Klassen(Krankheiten) erhalten höhere Gewichtung, damit sie im Training gleich oft representiert werden
    targets = [train_data.dataset.targets[i] for i in train_data.indices]
    class_counts = np.bincount(targets)
    class_weights = 1. / class_counts
    sample_weights = [class_weights[t] for t in targets]
    sampler = WeightedRandomSampler(sample_weights, num_samples=len(sample_weights), replacement=True)

    # Erstellen der DataLoader für Training und Validierung
    train_loader = DataLoader(train_data, batch_size=BätchZeis, shuffle=False, num_workers=NumWorkers, pin_memory=PinMemory, prefetch_factor=6, persistent_workers=True, sampler=sampler)
    val_loader = DataLoader(val_data, batch_size=BätchZeis, shuffle=True, num_workers=NumWorkers, pin_memory=PinMemory, prefetch_factor=6, persistent_workers=True)


class SEBlock(nn.Module):
    def __init__(self, channels, reduction=16):
        super().__init__()
        self.avg_pool = nn.AdaptiveAvgPool2d(1)
        self.fc = nn.Sequential(
            nn.Linear(channels, channels // reduction, bias=False),
            nn.ReLU(inplace=True),
            nn.Linear(channels // reduction, channels, bias=False),
            nn.Sigmoid()
        )


    def forward(self, x):
        b, c, _, _ = x.size()
        y = self.avg_pool(x).view(b, c)
        y = self.fc(y).view(b, c, 1, 1)
        return x * y.expand_as(x)


# Die Klasse erzeugt ein Neuronales Netz
class BasicBlock(nn.Module):
    expansion = 1
    def __init__(self, in_channels, out_channels, stride=1, use_se=False, reduction=16, dropout_p=0):
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.relu = nn.ReLU(inplace=True)
        self.dropout = nn.Dropout(p=dropout_p)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)

        self.downsample = nn.Identity()
        if stride != 1 or in_channels != out_channels * self.expansion:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels * self.expansion, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels * self.expansion)
            )

        self.use_se = use_se
        if use_se:
            self.se = SEBlock(out_channels * self.expansion, reduction)

    def forward(self, x):
        identity = self.downsample(x)

        out = self.relu(self.bn1(self.conv1(x)))
        out = self.dropout(out)
        out = self.bn2(self.conv2(out))

        if self.use_se:
            out = self.se(out)

        out += identity
        out = self.relu(out)
        
        return out

# Vollständige Residual Architektur
class ResidualNet(nn.Module):
    def __init__(self, block, layers, num_classes, use_se=False, reduction=16, dropout_p=0):
        super().__init__()
        self.in_channels = 64
        self.dropout_p = dropout_p

        self.conv1 = nn.Conv2d(3, 64, kernel_size=3, stride=1, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)

        self.layer1 = self._make_layer(block, 64,  layers[0], use_se=use_se, reduction=reduction)
        self.layer2 = self._make_layer(block, 128, layers[1], stride=2, use_se=use_se, reduction=reduction)
        self.layer3 = self._make_layer(block, 256, layers[2], stride=2, use_se=use_se, reduction=reduction)
        self.layer4 = self._make_layer(block, 512, layers[3], stride=2, use_se=use_se, reduction=reduction)

        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.dropout = nn.Dropout(p=dropout_p)
        self.fc = nn.Linear(512 * block.expansion, num_classes)

    def _make_layer(self, block, out_channels, blocks, stride=1, use_se=False, reduction=16):
        layers = []
        layers.append(block(self.in_channels, out_channels, stride, use_se=use_se, reduction=reduction, dropout_p=self.dropout_p))
        self.in_channels = out_channels * block.expansion
        for _ in range(1, blocks):
            layers.append(block(self.in_channels, out_channels, use_se=use_se, reduction=reduction))
        return nn.Sequential(*layers)

    def forward(self, x):

        x = self.relu(self.bn1(self.conv1(x)))
        x = self.maxpool(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.layer4(x)
        x = self.avgpool(x)
        x = torch.flatten(x, 1)
        x = self.dropout(x)
        x = self.fc(x)
        return x

def resnet18(num_classes, use_se=False, reduction=16, dropout_p=0):
    TomlLeser = TomlReader.GetTomlReader()
    return ResidualNet(BasicBlock, TomlLeser.get_value("blocks"), num_classes, use_se=TomlLeser.get_value("use_se"), reduction=reduction, dropout_p=dropout_p)

def get_device():
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")

def Model_optimieren(model):
    global optimizer, TomlReader, scheduler

    TomlLeser = TomlReader.GetTomlReader()

    # Zu kleine Lernraten können das Training sehr langsam machen, zu hohe dagegen instabil. lr = 0.00001 ist ein guter Startwert.
    optimizer = optim.AdamW(model.parameters(), lr=TomlLeser.get_value("learning_rate"), weight_decay=TomlLeser.get_value("weight_decay"))

    # Der scheduler passt die LR dynamisch an, hier als Warmupphase
    warmup = torch.optim.lr_scheduler.LinearLR(optimizer, start_factor=0.15, end_factor=1.0, total_iters=TomlLeser.get_value("warmup_epochs"))
    #cosine = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=TomlLeser.get_value("num_epochs") - TomlLeser.get_value("warmup_epochs"))
    const = torch.optim.lr_scheduler.ConstantLR(optimizer, factor=1.0, total_iters=TomlLeser.get_value("num_epochs") - TomlLeser.get_value("warmup_epochs"))
    scheduler = torch.optim.lr_scheduler.SequentialLR(optimizer, schedulers=[warmup, const], milestones=[TomlLeser.get_value("warmup_epochs")]
)

    return optimizer, scheduler

# Training
def train_model(model, num_epochs, device):
    global train_loader, val_loader, optimizer, scheduler, TomlReader
    
    TomlLeser = TomlReader.GetTomlReader()
    # Verlustfunktion und Optimizer
    criterion = nn.CrossEntropyLoss(label_smoothing=float(TomlLeser.get_value("label_smoothing")))  # Für Mehrklassen-Klassifikation. Erwartet Labels als Ganzzahlen (0, 1, ..., num_classes-1)
    # criterion = nn.BCELoss()  # Für binäre Klassifikation. Erwartet Labels als Float (0.0 oder 1.0)

    for epoch in range(num_epochs):
        start_time = time.time()
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0
        
        print(f"Trainingsstart: {datetime.datetime.now().strftime("%H:%M:%S")} ")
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

        print(f"Validierungsstart: {datetime.datetime.now().strftime("%H:%M:%S")} ")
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

        #scheduler.step()

        elapsed = time.time() - start_time

        print(f"Epochenstart: {datetime.datetime.now().strftime("%H:%M:%S")} "
            f"Epoch [{epoch+1}/{num_epochs}] "
            f"Train Loss: {train_loss:.4f} "
            f"Train Acc: {train_accuracy:.2f}% "
            f"Val Loss: {val_loss:.4f} "
            f"Val Acc: {val_accuracy:.2f}% "
            f"Zeit: {elapsed:.2f}s "
            f"LR: {optimizer.param_groups[0]["lr"]}"
            
            )
        
        Protokoll.ProtokollHandler.protokolliere(
                        PkH,
                        f"Epoch [{epoch+1}/{num_epochs}], " +
                        f"Train Loss: {running_loss/len(train_loader):.4f}, " +
                        f"Train Acc: {train_accuracy:.2f}%, " +
                        f"Val Loss: {val_loss:.4f}, " +
                        f"Val Acc: {val_accuracy:.2f}%, " +
                        f"Zeit: {elapsed:.2f}s " +
                        f"LR: {optimizer.param_groups[0]["lr"]}"
                        )
    
        


# Modell speichern
def Speichern_modell(model):
    if not os.path.exists('models'):
        os.makedirs('models')
    torch.save(model.state_dict(), TomlReader.GetTomlReader().get_value("Modelpfad_ausgehend"))
    print("Modell gespeichert.")
    return True