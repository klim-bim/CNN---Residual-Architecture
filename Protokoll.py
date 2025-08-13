import datetime
import os
import dataset
import Tools

#Methode die ein erzeugtes Objekt dieser Klasse zurückgibt
_ProtokollHanlder_instance = None

def GetProtokollHandler():
    global _ProtokollHanlder_instance
    if _ProtokollHanlder_instance is None:
        _ProtokollHanlder_instance = ProtokollHandler()
    return _ProtokollHanlder_instance

class ProtokollHandler:
    def __init__(self):
        self.eintraege = []
        self.time = datetime.datetime.now().strftime("%H%M")
        self.datum = datetime.datetime.now().strftime("%Y%m%d")
        self.zeitstempel = datetime.datetime.now().strftime("%H:%M:%S")

    def protokollkopf(self):
        kopf = (
                "\n"
                "========================================\n"
                f"   PROTOKOLLSTART\n"
                f"   Datum & Uhrzeit: {self.datum} {self.zeitstempel}\n"
                "========================================"
        )
        self.eintraege.append(kopf)

    def protokoll_divider(self, section):
        title = (f"\n\n{section}\n")
        self.eintraege.append(title)


    def protokoll_footer(self):
        # Anhängen der genutzten Trainingsparameter ans Protokoll
        pfad_konfig = os.path.join(os.path.dirname(__file__), "Konfig.toml")
        with open(pfad_konfig, "r", encoding="utf-8") as f:
            toml_content = f.read()

        self.protokolliere(
            f"\nAnzahl trainierter Klassen = {dataset.class_finder()[1]}\n" +
            f"\nAnzahl trainierter Bilder = {dataset.class_finder()[2]}\n" +
            toml_content +
            f"\n\n--- DATENSATZ ---\n" +
            f"\n{dataset.class_finder()[0]}"
            
            )


    def protokolliere(self, nachricht):
        zeitstempel = datetime.datetime.now().strftime("%H:%M:%S")
        eintrag = f"{zeitstempel} {nachricht}"
        self.eintraege.append(eintrag)


    def speichere_als_datei(self, dateiname=None):

        if not os.path.exists('Protokolle'):
            os.makedirs('Protokolle')

        if not os.path.exists(os.path.join("Protokolle", (self.datum))):
            os.makedirs(os.path.join("Protokolle", self.datum))

        if dateiname is None:
            dateiname = f"protokoll_{self.datum}_{self.time}.txt"
        path = os.path.join("Protokolle", self.datum, dateiname)
        with open(path, "w", encoding="utf-8") as f:
            for eintrag in self.eintraege:
                f.write(eintrag + "\n")

