
import argparse
import json
from pathlib import Path

import torch
from torch.utils.data import DataLoader

from airi.model import AiriModel
from airi.dataset import AiriDataset


ROOT = Path(__file__).resolve().parents[2]


def train(args):
    config_path = ROOT / "configs" / "model.json"

    with open(config_path, "r", encoding="utf-8") as file:
        config = json.load(file)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Airi training device: {device}")

    dataset = AiriDataset(
        ROOT / "data" / "processed" / "train.bin",
        sequence_length=config["max_sequence_length"]
    )

    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0
    )

    model = AiriModel(config).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        weight_decay=0.1
    )

    model.train()
    step = 0

    checkpoint_dir = ROOT / "checkpoints"
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    while step < args.steps:
        for input_ids, targets in loader:
            input_ids = input_ids.to(device)
            targets = targets.to(device)

            optimizer.zero_grad(set_to_none=True)

            _, loss = model(input_ids, targets)

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(), 1.0
            )

            optimizer.step()
            step += 1

            if step % 20 == 0:
                print(
                    f"Step {step}/{args.steps} "
                    f"| Loss: {loss.item():.4f}"
                )

            if step % args.save_every == 0:
                torch.save(
                    {
                        "step": step,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict()
                    },
                    checkpoint_dir / "latest.pt"
                )

            if step >= args.steps:
                break

    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict()
        },
        checkpoint_dir / "latest.pt"
    )

    print("Airi training completed!")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--save-every", type=int, default=100)

    args = parser.parse_args()
    train(args)
