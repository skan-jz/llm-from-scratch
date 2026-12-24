import os
import sys
import torch

from config.settings import settings
from src.core.engine import CustomGPTModel
from src.services.tokenizer import CharacterTokenizer, TextDataset


@torch.no_grad()
def estimate_loss(model, dataset):
    """Compute average loss across train/val splits without updating gradients."""
    out = {}
    model.eval()

    for split in ["train", "val"]:
        losses = torch.zeros(settings.EVAL_ITERS)
        for k in range(settings.EVAL_ITERS):
            X, Y = dataset.get_batch(split)
            _, loss = model(X, Y)
            losses[k] = loss.item()
        out[split] = losses.mean().item()

    model.train()
    return out


def run_training():
    if not os.path.exists(settings.DATASET_PATH):
        os.makedirs(os.path.dirname(settings.DATASET_PATH), exist_ok=True)
        print(f"ERROR: Dataset not found at '{settings.DATASET_PATH}'.")
        print("Please place your training text file at 'data/input.txt' and rerun.")
        sys.exit(1)

    print(f"Loading training data from: {settings.DATASET_PATH} ...")
    with open(settings.DATASET_PATH, "r", encoding="utf-8") as f:
        corpus_text = f.read()

    if len(corpus_text) <= settings.BLOCK_SIZE * 2:
        print(f"ERROR: The text inside '{settings.DATASET_PATH}' is too short for BLOCK_SIZE={settings.BLOCK_SIZE}.")
        sys.exit(1)

    print("Initializing Tokenizer and Data Pipeline...")
    tokenizer = CharacterTokenizer(corpus_text)
    dataset = TextDataset(corpus_text, tokenizer)

    print(f"Vocabulary Size: {tokenizer.vocab_size} distinct characters.")
    print(f"Total Dataset Characters: {len(corpus_text)}")
    print(f"Target Execution Device: {settings.DEVICE}")

    model = CustomGPTModel(vocab_size=tokenizer.vocab_size).to(settings.DEVICE)
    optimizer = torch.optim.AdamW(model.parameters(), lr=settings.LEARNING_RATE)

    print("Beginning optimization loop...")
    for step in range(settings.MAX_ITERS):
        if step % settings.EVAL_INTERVAL == 0 or step == settings.MAX_ITERS - 1:
            losses = estimate_loss(model, dataset)
            print(f"Step {step:4d}: Train Loss = {losses['train']:.4f} | Val Loss = {losses['val']:.4f}")

        xb, yb = dataset.get_batch("train")
        _, loss = model(xb, yb)

        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        optimizer.step()

    os.makedirs(os.path.dirname(settings.WEIGHTS_PATH), exist_ok=True)
    torch.save(
        {
            "model_state_dict": model.state_dict(),
            "vocab_size": tokenizer.vocab_size,
            "chars": tokenizer.chars,
        },
        settings.WEIGHTS_PATH,
    )
    print(f"\nTraining completed. Weights successfully written to: {settings.WEIGHTS_PATH}")

    print("\n--- Generating Sample Text from New Weights ---")
    model.eval()
    start_context = torch.zeros((1, 1), dtype=torch.long, device=settings.DEVICE)
    with torch.no_grad():
        generated_tokens = model.generate(start_context, max_new_tokens=200)[0].tolist()
    print(tokenizer.decode(generated_tokens))


if __name__ == "__main__":
    run_training()