
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import Dataset


class AiriDataset(Dataset):
    def __init__(self, file_path, sequence_length=512):
        self.file_path = Path(file_path)
        self.sequence_length = sequence_length

        if not self.file_path.exists():
            raise FileNotFoundError(
                f"Dataset not found: {self.file_path}"
            )

        if self.file_path.stat().st_size % 2 != 0:
            raise ValueError("Invalid token file size.")

        self.tokens = np.memmap(
            self.file_path,
            dtype=np.uint16,
            mode="r"
        )

        if len(self.tokens) <= sequence_length:
            raise ValueError("Not enough training tokens.")

    def __len__(self):
        return len(self.tokens) - self.sequence_length - 1

    def __getitem__(self, index):
        start = index
        end = start + self.sequence_length + 1

        sequence = np.array(
            self.tokens[start:end],
            dtype=np.int64
        )

        input_ids = torch.from_numpy(sequence[:-1].copy())
        targets = torch.from_numpy(sequence[1:].copy())

        return input_ids, targets
