import toml

#Methode die ein erzeugtes Objekt dieser Klasse zurückgibt
_toml_reader_instance = None

def GetTomlReader():
    global _toml_reader_instance
    if _toml_reader_instance is None:
        _toml_reader_instance = TomlReader()
    return _toml_reader_instance

# Konstruktor für die Klasse TomlReader
class TomlReader:
    def __init__(self):
        self.file_path = "./Konfig.toml"
        self.config = self.load_config()

    # Lädt die Konfiguration aus der TOML-Datei
    def load_config(self):
        try:
            return toml.load(self.file_path)
        except Exception as e:
            print(f"Fehler beim Laden der TOML-Datei: {e}")
            return None

    # Gibt den Wert für einen bestimmten Schlüssel zurück
    def get_value(self, key):
        if self.config and key in self.config:
            return self.config[key]
        else:
            print(f"Schlüssel '{key}' nicht gefunden.")
            return None

    # Zu Schreiben des Wertes in eine Schlüssel
    def set_value(self, key, value):
        if self.config is not None:
            self.config[key] = value
            try:
                with open(self.file_path, 'w') as f:
                    toml.dump(self.config, f)
                print(f"Wert für '{key}' erfolgreich gesetzt.")
            except Exception as e:
                print(f"Fehler beim Schreiben in die TOML-Datei: {e}")
        else:
            print("Konfiguration ist nicht geladen.")

    # Liest den dataset_path aus der Konfiguration
    def get_dataset_path(self):
        return self.get_value("dataset_path")

    # Liest den data_dir aus der Konfiguration
    def get_data_dir(self):
        return self.get_value("data_dir")