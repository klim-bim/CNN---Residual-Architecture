import datetime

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

    def protokolliere(self, kategorie, nachricht):
        zeitstempel = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        eintrag = f"[{zeitstempel}] [{kategorie}] {nachricht}"
        self.eintraege.append(eintrag)

    def speichere_als_datei(self, dateiname=None):
        if dateiname is None:
            datum = datetime.datetime.now().strftime("%Y%m%d")
            dateiname = f"protokoll_{datum}.txt"
        with open(dateiname, "w", encoding="utf-8") as f:
            for eintrag in self.eintraege:
                f.write(eintrag + "\n")

# Beispielnutzung:
# if __name__ == "__main__":
#     protokoll = ProtokollHandler()
#     protokoll.protokolliere("Tool", "Tool X gestartet")
#     protokoll.protokolliere("Training", "Epoche 1 abgeschlossen")
#     protokoll.protokolliere("Epoche", "Epoche 2 gestartet")
#     protokoll.speichere_als_datei()