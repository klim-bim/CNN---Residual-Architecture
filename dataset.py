import os


root = rb"C:\Users\stelg\Documents\GitHub\Dr.-Skinner\skindisease_custom\SkinDisease\SkinDisease\train"

def subdir_lister(root):
    for subdir in os.listdir(root):
        path = os.path.join(root, subdir)
        if os.path.isdir(path):
            count = len([f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))])
            print(f"{subdir}: {count} Dateien")


def filter_labels (root, min_photos):
    filtered_classes = []
    for subdir in os.listdir(root):
        dirpath = os.path.join(root, subdir)
        if os.path.isdir(dirpath):
            files = [f for f in os.listdir(dirpath) if os.path.isfile(os.path.join(dirpath, f))]
            if len(files) > min_photos:
                filtered_classes.append(subdir)
                print(f"{subdir}")
    return filtered_classes

root = r"C:\Users\stelg\Documents\GitHub\Dr.-Skinner\skindisease_custom\SkinDisease\SkinDisease\train"
filter_labels(root, 600)