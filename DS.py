import Tools
import TomlReader
import VortrainiertesModell
import WasserzeichenRemovelAi
import Protokoll
from Tools import PkH
import os
import datetime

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
            Tools.TrainTransformErstellen()
            print("Trainings-Bildtransformation erstellt.")
            Tools.ValTransformErstellen()
            print("Validierungs-Bildtransformation erstellt.")

            # Setzen der Datenpfade
            Tools.DatapfadeSetzen()
            print(f"Es wurden {Tools.num_classes} Klassen gefunden.")
            print("Datenpfade gesetzt.")

            # Erstellen der DataLoader
            Tools.LoaderErtellen()
            print("DataLoader erstellt.")

            # Hier wird das neuronale Netz erstellt
            print("Neuronales Netz wird erstellt.")


            device = Tools.get_device()
            konfig_dropout = TomlReader.get_value("dropout")
            model = Tools.resnet18(Tools.num_classes, use_se=True, dropout_p=konfig_dropout).to(device)
            Tools.Model_optimieren(model)
            print(f"[{datetime.datetime.now().strftime("%H:%M:%S")}] Neuronales Netz erstellt.")

            Protokoll.ProtokollHandler.protokollkopf(PkH)

            Protokoll.ProtokollHandler.protokoll_divider(PkH, "--- TRAINING ---")

            # Trainingstart mit try für permanentes Speichern des Loggings
            try:
                while True:
                    Tools.train_model(model, TomlReader.get_value("num_epochs"), device)
            except KeyboardInterrupt:
                Protokoll.ProtokollHandler.protokolliere(PkH,"\n xxx Training abgebrochen",)          
                Protokoll.ProtokollHandler.protokoll_divider(PkH, "--- TRAININGSPARAMETER ---")

                # Anhängen der genutzten Trainingsparameter ans Protokoll
                pfad = os.path.join(os.path.dirname(__file__), "Konfig.toml")
                with open(pfad, "r", encoding="utf-8") as f:
                    toml_content = f.read()

                Protokoll.ProtokollHandler.protokolliere(PkH,
                    f"\nAnzahl trainierter Klassen = {Tools.num_classes}\n" +
                    toml_content
                )

                Protokoll.ProtokollHandler.speichere_als_datei(PkH)
                print("Protokoll gespeichert.")
                
                
                
                
                
                
                print("Modell nicht gespeichert.")



            # Speichern des trainierten Modells - hier deaktiviert durch 
            #if input("Modell speichern? y/n") == "y":
            #if "n" == "y":
            #    Tools.Speichern_Modell(model)
            #    print("Neuronales Netz erfolgreich gespeichert.")
            #else:
            #    print("Modell nicht gespeichert.")

