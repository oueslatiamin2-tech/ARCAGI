"""
FOR iteration:

    1. Train proxy on current synthetic dataset

    2. Evaluate on ARC eval

    3. Extract hard puzzles

    4. Ask LLM:
        "what kind of puzzles should I generate?"

    5. Convert LLM output → strategy

    6. Generate new puzzles using strategy

    7. Add to dataset
    🧩 Generator = Program With Slots
    """

import os
import json
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt

from torch.utils.data import Dataset, DataLoader


# =========================================================
# PATHS
# =========================================================
train_path = r"C:\Users\ouesl\ARC-AGI-2\data\training"
#train_path = r"C:\dev\FP\data\nvarc_training"
eval_path = r"C:\Users\ouesl\ARC-AGI-2\data\evaluation"
test_path = r"C:\Users\ouesl\ARC-AGI-2\data\training"


# =========================================================
# LOAD ARC TASK
# =========================================================

def load_arc_task_by_id(task_id, path):
    file_path = os.path.join(path, f"{task_id}.json")
    with open(file_path) as f:
        data = json.load(f)
    return data


def load_arc_pairs(path):
    task_ids = [f.replace('.json', '') for f in os.listdir(path) if f.endswith('.json')]

    pairs = []

    for task_id in task_ids:
        task_data = load_arc_task_by_id(task_id, path)

        for pair in task_data["train"]:
            pairs.append((pair["input"], pair["output"]))

    return pairs

def load_arc_test_pairs(path):
    task_ids = [f.replace('.json', '') for f in os.listdir(path) if f.endswith('.json')]

    pairs = []

    for task_id in task_ids:
        task_data = load_arc_task_by_id(task_id, path)

        for pair in task_data["test"]:
            pairs.append((pair["input"], pair["output"]))

    return pairs

"""
use this to load nvarc
def load_arc_pairs(root_path):
    pairs = []

    # iterate over task dirs (e.g. f8a8fe49/)
    for task_name in os.listdir(root_path):
        task_dir = os.path.join(root_path, task_name)
        if not os.path.isdir(task_dir):
            continue

        # iterate over all json files inside the task dir
        for fname in os.listdir(task_dir):
            if not fname.endswith('.json'):
                continue

            fpath = os.path.join(task_dir, fname)
            with open(fpath) as f:
                samples = json.load(f)  # list of {input, output}

            for sample in samples:
                pairs.append((sample["input"], sample["output"]))

    return pairs
"""

# =========================================================
# ONE HOT ENCODING
# =========================================================
def to_one_hot(grid, num_colors=10):
    grid = torch.tensor(grid, dtype=torch.long)
    H, W = grid.shape

    one_hot = torch.zeros(num_colors, H, W)

    for c in range(num_colors):
        one_hot[c] = (grid == c)

    return one_hot


# =========================================================
# DATASET
# =========================================================
class ARCDataset(Dataset):
    def __init__(self, pairs):
        self.pairs = pairs

    def __len__(self):
        return len(self.pairs)

    def __getitem__(self, idx):
        inp, out = self.pairs[idx]

        inp = to_one_hot(inp)
        inp = torch.tensor(inp, dtype=torch.long) 
       # inp = inp.unsqueeze(0)  
       
        out = torch.tensor(out, dtype=torch.long)

        return inp.float(), out.long()


# =========================================================
# MODEL
# =========================================================
class ProxyModel(nn.Module):
    def __init__(self, num_colors=10):
        super().__init__()

        self.conv1 = nn.Conv2d(10
                               , 32, 3, padding=1)
        self.conv2 = nn.Conv2d(32, 64, 3, padding=1)
        self.conv3 = nn.Conv2d(64, num_colors, 1)
    def positional_encoding(self,x):
      B, C, H, W = x.shape
      device = x.device

    # row and column indices normalized to [0,1]
      rows = torch.linspace(0, 1, H, device=device).unsqueeze(1).repeat(1, W)   # (H, W)
      cols = torch.linspace(0, 1, W, device=device).unsqueeze(0).repeat(H, 1)   # (H, W)

      rows = rows.unsqueeze(0).expand(B, -1, -1)  # (B, H, W)
      cols = cols.unsqueeze(0).expand(B, -1, -1)  # (B, H, W)

      x = torch.cat([x, rows.unsqueeze(1), cols.unsqueeze(1)], dim=1)  # (B, 3, H, W)
      return x

    def forward(self, x):
        #x  = self.positional_encoding(x)
        x = F.relu(self.conv1(x))
        x = F.relu(self.conv2(x))
        x = self.conv3(x)
        return x


# =========================================================
# TRAIN
# =========================================================

def train_model(model, dataloader, optimizer, device):
    model.train()
    total_loss = 0
    for x, y in dataloader:
        
        
        x = x.to(device)


        y = y.to(device)

        optimizer.zero_grad()

        pred = model(x)

        # Resize prediction to match target grid
        pred = F.interpolate(pred, size=y.shape[-2:], mode='bilinear', align_corners=False)        

        loss = F.cross_entropy(pred, y)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()

    return total_loss / len(dataloader)



# =========================================================
# EVALUATE
# =========================================================
def evaluate_model(model, dataloader, device):
    model.eval()

    correct_pixels = 0
    total_pixels = 0
    exact_matches = 0
    total_grids = 0

    with torch.no_grad():
        for x, y in dataloader:
            x = x.to(device)
            y = y.to(device)

            pred = model(x)

            # Resize prediction
            pred = F.interpolate(pred, size=y.shape[-2:], mode='bilinear', align_corners=False)

            pred = torch.argmax(pred, dim=1)

            correct_pixels += (pred == y).sum().item()
            total_pixels += y.numel()

            exact_matches += (pred == y).all().item()
            total_grids += 1

    pixel_acc = correct_pixels / total_pixels
    grid_acc = exact_matches / total_grids

    return pixel_acc, grid_acc



# =========================================================
# VISUALIZE
# =========================================================
def visualize_prediction(x, y, pred):
    input_grid = torch.argmax(x, dim=0).cpu().numpy()
    target_grid = y.cpu().numpy()
    pred_grid = pred.cpu().numpy()

    fig, axs = plt.subplots(1, 3, figsize=(9, 3))

    axs[0].imshow(input_grid, cmap='tab10', vmin=0, vmax=9)
    axs[0].set_title("Input")

    axs[1].imshow(target_grid, cmap='tab10', vmin=0, vmax=9)
    axs[1].set_title("Target")

    axs[2].imshow(pred_grid, cmap='tab10', vmin=0, vmax=9)
    axs[2].set_title("Prediction")

    for ax in axs:
        ax.axis("off")

    plt.show()


# =========================================================
# MAIN
# =========================================================
"""""
def main():
    print("Loading ARC data...")

    train_pairs = load_arc_pairs(train_path)
    eval_pairs = load_arc_pairs(train_path)  # using same for now

    train_dataset = ARCDataset(train_pairs)
    eval_dataset = ARCDataset(eval_pairs)

    train_loader = DataLoader(train_dataset, batch_size=1, shuffle=True)
    eval_loader = DataLoader(eval_dataset, batch_size=1, shuffle=False)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    model = ProxyModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    print("trial number 3 - 200 epochs, as the fitness score is getting higher and loss is getting lower " \
    "still trying to get a good basleine for the fitness score, and num of epochs")

    print("Start training...")

    for epoch in range(100):
        loss = train_model(model, train_loader, optimizer, device)
        pixel_acc, grid_acc = evaluate_model(model, eval_loader, device)

        print(f"Epoch {epoch}")
        print("Loss:", loss)
        print("Pixel Acc:", pixel_acc)
        print("Grid Acc:", grid_acc)
        print("-----------")

    # Visualize one prediction
    model.eval()
    with torch.no_grad():
        for x, y in eval_loader:
            x = x.to(device)
            y = y.to(device)

            pred = model(x)
            pred = F.interpolate(pred, size=y.shape[-2:], mode='bilinear', align_corners=False)
            pred = torch.argmax(pred, dim=1)

            visualize_prediction(x[0], y[0], pred[0])
            break

"""

# EVALUATION ENTRYPOINT FOR EVOLUTION
def evaluate(input_dict=None):
    """
    This is the standard function used by the evolution loop.
    Returns a dict with at least a 'score' key.

    input_dict can contain extra params if needed (e.g., batch size, epochs)
    """
    # Optional params
    batch_size = input_dict.get("batch_size", 1) if input_dict else 1
    epochs = input_dict.get("epochs", 1) if input_dict else 100
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load data
    train_pairs = load_arc_pairs(train_path)
    eval_pairs = load_arc_pairs(eval_path)  # proper eval set

    train_dataset = ARCDataset(train_pairs)
    test_dataset = ARCDataset(load_arc_test_pairs(test_path))
    eval_dataset = ARCDataset(eval_pairs)

    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)
    #eval_loader = DataLoader(eval_dataset, batch_size=batch_size, shuffle=False)

    # Initialize model
    model = ProxyModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Train
    for epoch in range(epochs):
        train_model(model, train_loader, optimizer, device)

    # Evaluate
    pixel_acc, grid_acc = evaluate_model(model, test_loader, device)

    # Return as dict
    return {"score": f"{grid_acc:.4f}", "pixel_acc": f"{pixel_acc:.2f}"}


# =========================================================
# OPTIONAL: SANDBOX TEST
# =========================================================
if __name__ == "__main__":
    results = evaluate({"batch_size": 1, "epochs": 1})
    #Fitness evaluation results: {'score': '0.0170', 'pixel_acc': '0.78'} this run on a 10 epochs with origginal dataset 
    print("Fitness evaluation results:", results)

