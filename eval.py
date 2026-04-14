import kagglehub
import shutil
import os

# Download dataset
path = kagglehub.dataset_download("sorokin/nvarc-synthetic-puzzles")
print("Downloaded to cache:", path)

# Move it into your repo
dest = os.path.join(os.path.dirname(__file__), "data")
shutil.copytree(path, dest, dirs_exist_ok=True)
print("Copied to repo:", dest)