import os
import TomlReader
import pathlib
import shutil


TomlLeser = TomlReader.GetTomlReader()
root = TomlLeser.get_value("train_data_path")

def class_finder():
    class_dict = {}
    for subdir in os.listdir(root):
        path = os.path.join(root, subdir)
        if os.path.isdir(path):
            samples_class = [f for f in os.listdir(path) if os.path.isfile(os.path.join(path, f))]
            count_samples = len(samples_class)
            class_dict[subdir] = count_samples
        
    num_classes = len(class_dict.items())
    count_images = sum(class_dict.values())
    #print(num_classes)

    return "\n".join(f"{k}: {v}" for k, v in class_dict.items()), num_classes, count_images



def filter_classes (root, min_photos, max_photos):
    filtered_classes = {}
    for subdir in os.listdir(root):
        dirpath = os.path.join(root, subdir)
        if os.path.isdir(dirpath):
            files = [f for f in os.listdir(dirpath) if os.path.isfile(os.path.join(dirpath, f))]
            if min_photos < len(files) < max_photos:
                filtered_classes[subdir] = len(files)
    #print(f"{filtered_classes}")

    return filtered_classes


def filtered_classes_loader(root, min_photos, max_photos):
    dummy_root = "./skindisease_custom/SkinDisease/SkinDiseasetmp/filtered_dataset"
    filtered_classes = filter_classes(root, min_photos, max_photos)
    if os.path.exists(dummy_root):
        shutil.rmtree(dummy_root)
    os.makedirs(dummy_root, exist_ok=True)

    for cls in filtered_classes:
        src = os.path.normpath(os.path.join(root, cls))
        dst = os.path.normpath(os.path.join(dummy_root, cls))
        os.symlink(src, dst)
    
    print(filtered_classes)
    print("Ordner im Dummy:", os.listdir(dummy_root))
    return dummy_root