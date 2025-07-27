# import pandas as pd
from pathlib import Path
import shutil

# === Pfade anpassen ===
csv_path = Path("labels.csv")                  # CSV mit Spalten: filename,label
source_dir = Path("unsorted_images")           # Ordner mit den unsortierten Bildern
target_dir = Path("processed_images")          # Zielordner für sortierte Bilder

# === CSV einlesen ===
# df = pd.read_csv(csv_path)

# === Zielordner erstellen ===
target_dir.mkdir(parents=True, exist_ok=True)

# === Bilder sortieren ===
# for _, row in df.iterrows():
#     img_name = row["filename"]
#     label = row["label"]

#     src = source_dir / img_name
#     dst_folder = target_dir / label
#     dst_folder.mkdir(parents=True, exist_ok=True)
#     dst = dst_folder / img_name

#     if src.exists():
#         shutil.copy2(src, dst)
#     else:
#         print(f"❌ Datei nicht gefunden: {src}")

print("✅ Sortierung abgeschlossen!")
