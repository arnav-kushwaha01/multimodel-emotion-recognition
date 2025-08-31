import os
import shutil

def delete_pycache_folders(root_dir):
    for dirpath, dirnames, filenames in os.walk(root_dir):
        if "__pycache__" in dirnames:
            pycache_path = os.path.join(dirpath, "__pycache__")
            print(f"Deleting: {pycache_path}")
            shutil.rmtree(pycache_path)

# Replace '.' with your root project directory if needed
delete_pycache_folders(".")
