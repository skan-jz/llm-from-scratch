import torch
from config.settings import settings

class CharacterTokenizer:
    """ A simple character-level tokenizer built from scratch """
    def __init__(self, text: str):
        self.chars = sorted(list(set(text)))
        self.vocab_size = len(self.chars)
        
        # Build lookup tables mapping characters to integers and vice versa
        self.stoi = {ch: i for i, ch in enumerate(self.chars)}
        self.itos = {i: ch for i, ch in enumerate(self.chars)}

    def encode(self, string: str) -> list[int]:
        """ Encodes a raw text string into a list of integers """
        return [self.stoi[c] for c in string if c in self.stoi]

    def decode(self, indices: list[int]) -> str:
        """ Decodes a list of integer token IDs back into a string """
        return ''.join([self.itos[i] for i in indices])


class TextDataset:
    """ Manages loading raw text files and prepping tensor training batches """
    def __init__(self, text_content: str, tokenizer: CharacterTokenizer):
        self.tokenizer = tokenizer
        # Convert text dataset into a long integer PyTorch tensor
        self.data = torch.tensor(tokenizer.encode(text_content), dtype=torch.long)
        
        # Train / validation split (90% training, 10% validation)
        n = int(0.9 * len(self.data))
        self.train_data = self.data[:n]
        self.val_data = self.data[n:]

    def get_batch(self, split: str) -> tuple[torch.Tensor, torch.Tensor]:
        """ Generates a small batch of data containing inputs (X) and targets (Y) """
        data_set = self.train_data if split == 'train' else self.val_data
        
        # Guard clause if dataset is smaller than required window size
        if len(data_set) <= settings.BLOCK_SIZE:
            raise ValueError(f"Dataset segment length ({len(data_set)}) must be greater than block_size ({settings.BLOCK_SIZE}).")

        # Generate random starting indices for the batch sequences
        ix = torch.randint(len(data_set) - settings.BLOCK_SIZE, (settings.BATCH_SIZE,))
        
        # Stack sequences horizontally into individual matrices
        x = torch.stack([data_set[i : i + settings.BLOCK_SIZE] for i in ix])
        y = torch.stack([data_set[i + 1 : i + settings.BLOCK_SIZE + 1] for i in ix])
        
        # Dispatch matrices directly to target hardware processing target (CPU or GPU)
        x, y = x.to(settings.DEVICE), y.to(settings.DEVICE)
        return x, y