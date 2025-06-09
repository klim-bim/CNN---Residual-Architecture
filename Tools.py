import torch
from torch.utils.data import DataLoader, Dataset

import torch.nn as nn
import torch.optim as optim

import zipfile
import os
import kaggle

# Name des Datasets und Zielverzeichnis
# dataset = "pacificrm/skindiseasedataset"
# data_dir = "./skindiseasedataset"

def download_and_extract_dataset(dataset, data_dir):
    # Prüfen, ob das Dataset bereits existiert
    if not os.path.exists(data_dir):
        os.makedirs(data_dir, exist_ok=True)
        kaggle.api.authenticate()
        kaggle.api.dataset_download_files(dataset, path=data_dir, unzip=True)
        print("Dataset heruntergeladen und entpackt.")
    else:
        print("Dataset bereits vorhanden.")
