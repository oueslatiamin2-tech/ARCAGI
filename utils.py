from matplotlib import colors
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator
import numpy as np
import json
import os

CMAP = colors.ListedColormap([
    "#000000", "#0074D9", "#FF4136", "#2ECC40", "#FFDC00",
    "#AAAAAA", "#F012BE", "#FF851B", "#7FDBFF", "#870C25",
])
NORM = colors.Normalize(vmin=0, vmax=9)

def plot_grid(ax, array, title):
    ax.imshow(array, cmap=CMAP, norm=NORM)
    ax.yaxis.set_major_locator(FixedLocator([y - 0.5 for y in range(array.shape[0])]))
    ax.xaxis.set_major_locator(FixedLocator([x - 0.5 for x in range(array.shape[1])]))
    ax.set_yticklabels(range(array.shape[0]))
    ax.set_xticklabels(range(array.shape[1]))
    ax.set_ylabel("Y")
    ax.set_xlabel("X")
    ax.grid(color="white")
    ax.set_title(title)

def plot_puzzle(puzzle_path, save_dir=None):
    with open(puzzle_path, "r") as f:
        pairs = json.load(f)

    puzzle_name = os.path.splitext(os.path.basename(puzzle_path))[0]

    # default save next to the json file
    #if save_dir is None:
     #   save_dir = os.path.dirname(puzzle_path)

    for i, pair in enumerate(pairs):
        input_grid  = np.array(pair["input"],  dtype=np.uint8)
        output_grid = np.array(pair["output"], dtype=np.uint8)

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 5))
        plot_grid(ax1, input_grid,  title="Input")
        plot_grid(ax2, output_grid, title="Output")
        fig.suptitle(f"{puzzle_name} — Pair {i+1}", fontsize=13)
        plt.tight_layout()

        #save_path = os.path.join(save_dir, f"{puzzle_name}_pair{i+1}.png")
        #plt.savefig(save_path, dpi=150, bbox_inches="tight")
        #print(f"Saved: {save_path}")

        plt.show()
        plt.close()

plot_puzzle(r"C:\dev\FP\data\nvarc_training\f8a8fe49\f8a8fe49_0ca9ddb6.json")