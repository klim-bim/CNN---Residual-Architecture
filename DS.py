import Tools
import TomlReader
import VortrainiertesModell
import WasserzeichenRemovelAi
import Protokoll
from Tools import PkH
import os
import datetime
import dataset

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
            _, num_classes, _ = dataset.class_finder()
            print(f"Es wurden {num_classes} Klassen gefunden.")
            print("Datenpfade gesetzt.")

            # Erstellen der DataLoader
            Tools.LoaderErstellen()
            print("DataLoader erstellt.")

            # Hier wird das neuronale Netz erstellt
            print("Neuronales Netz wird erstellt.")


            device = Tools.get_device()
            model = Tools.resnet18(num_classes=num_classes, use_se=TomlReader.get_value("use_se"), dropout_p=TomlReader.get_value("dropout")).to(device)
            Tools.Model_optimieren(model)
            print(f"[{datetime.datetime.now().strftime("%H:%M:%S")}] Neuronales Netz erstellt.")

            Protokoll.ProtokollHandler.protokollkopf(PkH)
            Protokoll.ProtokollHandler.protokoll_divider(PkH, "--- TRAINING ---")

            # Trainingstart mit try für permanentes Speichern des Protokolls
            try:

                Tools.train_model(model, TomlReader.get_value("num_epochs"), device)
                Protokoll.ProtokollHandler.protokoll_divider(PkH, "--- TRAININGSPARAMETER ---")
                Protokoll.ProtokollHandler.protokoll_footer(PkH)
                Protokoll.ProtokollHandler.speichere_als_datei(PkH)
                print("Protokoll gespeichert.")
                print("Modell nicht gespeichert.")


            except KeyboardInterrupt:
                Protokoll.ProtokollHandler.protokolliere(PkH,"\n xxx Training abgebrochen",)          
                Protokoll.ProtokollHandler.protokoll_divider(PkH, "--- TRAININGSPARAMETER ---")
                Protokoll.ProtokollHandler.protokoll_footer(PkH)
                Protokoll.ProtokollHandler.speichere_als_datei(PkH)
                print("Protokoll gespeichert.")
                #Protokoll.ProtokollHandler.plot_metrics(PkH, train_accs, val_accs, test_accs)
                print("Trainingsdiagramm gespeichert.")
                print("Modell nicht gespeichert.")


            # Speichern des trainierten Modells
            #if input("Modell speichern? y/n") == "y":
            #    Tools.Speichern_Modell(model)
            #    print("Neuronales Netz erfolgreich gespeichert.")
            #else:
            #    print("Modell nicht gespeichert.")