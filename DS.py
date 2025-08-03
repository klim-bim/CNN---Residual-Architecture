import Tools
import TomlReader
import VortrainiertesModell
import WasserzeichenRemovelAi

# This script initializes a DrSkinner class and starts it, then downloads and extracts a dataset.
class DrSkinner:
    def __init__(self):
        print("Dr. Skinner Training initialisiert.")

    def start(self):
        print("Dr. Skinner Training läuft.")

if __name__ == "__main__":
    sk = DrSkinner()
    sk.start()

    #Instanz TomlReader
    TomlReader = TomlReader.GetTomlReader()

    if TomlReader.get_value("EntferneWasserzeichen"):
        print("Wasserzeichen werden entfernt...")

        # Wasserzeichen entfernen
        WasserzeichenRemovelAi.GetWasserzeichenEntferner().StartRemoval()

    if TomlReader.get_value("VortrainiertesModell"):
        print("Vortrainiertes Modell wird verwendet.")

        VortrainiertesModell.train()
    else:
        print("Eigentraining wird durchgeführt.")

        if Tools.download_and_extract_dataset(TomlReader.get_dataset_path(), TomlReader.get_data_dir()):
            # Bildaufbereitung
            Tools.TransformErstellen()
            print("Bildtransformation erstellt.")
            
            # Setzen der Datenpfade
            Tools.DatapfadeSetzen()
            print("Datenpfade gesetzt.")

            # Erstellen der DataLoader
            Tools.LoaderErtellen()
            print("DataLoader erstellt.")

            # Hier wird das neuronale Netz erstellt
            print("Neuronales Netz wird erstellt...")

            device = Tools.get_device()
            # Neuronaler Startwert: Typisch ist ein abnehmender Verlauf (z.B. 512 → 256 → 128 → 64). Letzte Schicht endet mit 8
            #model = Tools.create_neural_network(512, device)
            model = Tools.SkinClassifierCNN().to(device)
            Tools.Model_optimieren(model)

            Tools.train_model(model, TomlReader.get_value("num_epochs"), device)

            # Speichern des trainierten Modells
            if Tools.Speichern(model):
                print("Neuronales Netz erfolgreich gespeichert.")
            else:
                print("Fehler beim Speichern des neuronalen Netzes.")