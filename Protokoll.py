import datetime
import os
import dataset
import Tools
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator, FormatStrFormatter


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
        self.path = None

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


    def speichere_als_datei(self, dateiname=None, path=None):

        if not os.path.exists('Protokolle'):
            os.makedirs('Protokolle')

        if not os.path.exists(os.path.join("Protokolle", (self.datum))):
            os.makedirs(os.path.join("Protokolle", self.datum))

        if dateiname is None:
            dateiname = f"protokoll_{self.datum}_{self.time}.txt"
        self.path = os.path.join("Protokolle", self.datum, dateiname)
        with open(self.path, "w", encoding="utf-8") as f:
            for eintrag in self.eintraege:
                f.write(eintrag + "\n")
        return self.path

    
    def plot_metrics(self, train_accs, val_accs, test_accs):
        n = min(len(train_accs), len(val_accs), len(test_accs))
        if n == 0:
            return
        x = np.arange(1, n+1)

        def to_pct(a):
            a = np.asarray(a[:n], dtype=float)
            return a*100 if (np.nanmax(a) <= 1.0) else a

        ta, va, tsa = map(to_pct, (train_accs, val_accs, test_accs))

        plt.figure(figsize=(7,4.5))
        plt.style.use("seaborn-v0_8-darkgrid")

        plt.plot(x, ta,  marker="o", linewidth=2.2, label="Train")
        plt.plot(x, va,  marker="s", linewidth=2.2, label="Validation")
        plt.plot(x, tsa, marker="^", linewidth=2.2, label="Test")

        ax = plt.gca()
        ax.set_xlim(1, max(2, n))
        ax.set_xticks(np.arange(1, n+1))
        ax.set_ylim(0, 100)
        ax.set_yticks(np.arange(0, 101, 10))

        ax.set_title("Model Accuracy", fontsize=16, weight="bold")
        ax.set_xlabel("Epoch", fontsize=14, weight="bold", labelpad=8)
        ax.set_ylabel("Accuracy (%)", fontsize=14, weight="bold", labelpad=8)

        ax.tick_params(axis="both", labelsize=12, width=1.5)
        for spine in ax.spines.values():
            spine.set_linewidth(1.5)

        ax.legend(frameon=True, fontsize=12, loc="lower right", borderpad=0.6)
        ax.grid(True, linestyle="--", linewidth=0.1, alpha=0.9, color="gray")

        if not os.path.exists('Protokolle'):
            os.makedirs('Protokolle')
        if not os.path.exists(os.path.join("Protokolle", self.datum)):
            os.makedirs(os.path.join("Protokolle", self.datum))

        outpath = os.path.join("Protokolle", self.datum, f"protokoll_{self.datum}_{self.time}_metrics.png")

        plt.tight_layout()
        plt.savefig(outpath, dpi=200, bbox_inches="tight", pad_inches=0.8)
        plt.close()


