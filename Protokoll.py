import datetime
import os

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
        


# Beispielnutzung:
# if __name__ == "__main__":
#     protokoll = ProtokollHandler()
#     protokoll.protokolliere("Tool", "Tool X gestartet")
#     protokoll.protokolliere("Training", "Epoche 1 abgeschlossen")
#     protokoll.protokolliere("Epoche", "Epoche 2 gestartet")
#     protokoll.speichere_als_datei()


