from Tools import download_and_extract_dataset

class DrSkinner:
    def __init__(self):
        print("Dr. Skinner initialisiert.")

    def start(self):
        print("Dr. Skinner läuft.")

if __name__ == "__main__":
    sk = DrSkinner()
    sk.start()
    download_and_extract_dataset("pacificrm/skindiseasedataset", "./skindiseasedataset")