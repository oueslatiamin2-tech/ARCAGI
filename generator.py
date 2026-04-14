# generator.py
import torch
from transformers import pipeline
import random
import copy

# Import your evaluation functions
from arc_eval import ARCDataset, ProxyModel, train_model, evaluate_model, to_one_hot
from torch.utils.data import DataLoader
import torch.nn.functional as F

# =========================================================
# LLM SETUP
# =========================================================
MODEL_ID = "openai/gpt-oss-20b"

llm_pipe = pipeline(
    "text-generation",
    model=MODEL_ID,
    torch_dtype="auto",
    device_map="auto",  # will pick your GPU
)


# =========================================================
# GENERATE PUZZLES FROM LLM
# =========================================================
def generate_puzzle(prompt, max_tokens=256):
    """
    Ask the LLM to generate a new puzzle (or a small set of puzzles)
    in some predefined JSON-like format.
    """
    output = llm_pipe(prompt, max_new_tokens=max_tokens)
    text = output[0]["generated_text"]
    # TODO: add parsing from text to puzzle dict
    # Example: [{"input": [[0,1],[2,0]], "output": [[1,0],[0,2]]}]
    try:
        puzzles = eval(text)  # unsafe but simple for prototype
        if isinstance(puzzles, list):
            return puzzles
    except Exception as e:
        print("Error parsing LLM output:", e)
    
    return []


# =========================================================
# FITNESS SCORE
# =========================================================
def score_puzzles(puzzles, device="cpu", batch_size=1, epochs=10):
    """
    Train proxy on generated puzzles, return accuracy as fitness.
    """
    if len(puzzles) == 0:
        return 0.0  # no puzzles = 0 fitness

    # Convert puzzles to dataset
    dataset = ARCDataset(puzzles)
    loader = DataLoader(dataset, batch_size=batch_size, shuffle=True)

    model = ProxyModel().to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-3)

    # Train briefly for fitness scoring
    for _ in range(epochs):
        train_model(model, loader, optimizer, device)

    # Evaluate
    pixel_acc, grid_acc = evaluate_model(model, loader, device)
    return grid_acc  # you can also combine pixel_acc if you want


# =========================================================
# MAIN LOOP
# =========================================================
def run_generation_cycle(prompt_strategy, num_candidates=5, device="cuda"):
    """
    Generate multiple puzzle candidates from LLM, score them, and pick the best.
    """
    best_score = -1
    best_puzzle_set = None

    for _ in range(num_candidates):
        puzzles = generate_puzzle(prompt_strategy)
        score = score_puzzles(puzzles, device=device)
        print(f"Candidate score: {score}, #puzzles: {len(puzzles)}")

        if score > best_score:
            best_score = score
            best_puzzle_set = puzzles

    return best_score, best_puzzle_set


# =========================================================
# TEST RUN
# =========================================================
if __name__ == "__main__":
    prompt = "Generate a set of ARC puzzles with 2x2 or 3x3 grids, numbers 0-9, JSON format."

    best_score, best_puzzles = run_generation_cycle(prompt)
    print("Best fitness score:", best_score)
    print("Example puzzle:", best_puzzles[0] if best_puzzles else None)
