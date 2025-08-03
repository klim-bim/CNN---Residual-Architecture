import torch
from torchvision import transforms
from PIL import Image
from watermark_remover import WatermarkRemover
import numpy as np
import TomlReader
import os

#Methode die ein erzeugtes Objekt dieser Klasse zurückgibt
_wrmAI_instance = None

def GetWasserzeichenEntferner():
    global _wrmAI_instance
    if _wrmAI_instance is None:
        _wrmAI_instance = WasserzeichenEntferner()
    return _wrmAI_instance

class WasserzeichenEntferner:
    def __init__(self):
        print("Wasserzeichenentferner initialisiert.")       

    def StartRemoval(self):
        print("Wasserzeichenentfernung gestartet...")
       
        # Pfad zum Bilderordner
        folder_path = TomlReader.GetTomlReader().get_value("train_data_path")

        self.OrdnerDurchsuchen(folder_path)

        #  Damit das beim nächsten Start nicht erneut ausgeführt wird
        TomlReader.GetTomlReader().set_value("EntferneWasserzeichen", False)

    def OrdnerDurchsuchen(self, folder_path):
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Load the trained model
        model = WatermarkRemover().to(device)
        model_path = TomlReader.GetTomlReader().get_value("WrModelPfad")   # Replace with the path to your saved model
        model.load_state_dict(torch.load(model_path, map_location=device))
        model.eval()
    
        transform = transforms.Compose([transforms.Resize((256, 256)),
                                        transforms.ToTensor(),])
                
        # Liste der erlaubten Bild-Dateiendungen
        extensions = ('.jpg', '.jpeg', '.png', '.bmp', '.gif')
        
        # Schleife über alle Dateien im Ordner
        for filename in os.listdir(folder_path):
            if filename.lower().endswith(extensions):
                file_path = os.path.join(folder_path, filename)
                try:
                    # Für jedes Bild im Ordner wiederholen
                    watermarked_image = Image.open(file_path).convert("RGB")
                    print(f"Geladen: {filename} (Größe: {watermarked_image.size}, Modus: {watermarked_image.mode})")

                    original_size = watermarked_image.size  
                    input_tensor = transform(watermarked_image).unsqueeze(0).to(device)

                    with torch.no_grad():
                        output_tensor = model(input_tensor)

                    predicted_image = output_tensor.squeeze(0).cpu().permute(1, 2, 0).clamp(0, 1).numpy()
                    predicted_pil = Image.fromarray((predicted_image * 255).astype(np.uint8))
                    predicted_pil = predicted_pil.resize(original_size, Image.Resampling.LANCZOS)
                    predicted_pil.save(file_path, quality=100)
                except Exception as e:
                    print(f"Fehler bei der Verarbeitung von {filename}: {e}")
            else:
                if os.path.isdir(os.path.join(folder_path, filename)):
                    # Wenn es ein Unterordner ist, rufe die Methode rekursiv auf
                    self.OrdnerDurchsuchen(os.path.join(folder_path, filename))
                