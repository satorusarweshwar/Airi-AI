
from pathlib import Path
import sentencepiece as spm


ROOT = Path(__file__).resolve().parents[2]

DATA_DIR = ROOT / "data" / "raw"
OUTPUT_DIR = ROOT / "artifacts" / "tokenizer"


def train_tokenizer():
    files = sorted(DATA_DIR.glob("*.txt"))

    if not files:
        raise FileNotFoundError(
            "No training text found in data/raw/"
        )

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    input_files = ",".join(str(path) for path in files)

    spm.SentencePieceTrainer.train(
        input=input_files,
        model_prefix=str(OUTPUT_DIR / "airi"),
        model_type="unigram",
        vocab_size=16000,
        character_coverage=0.9995,
        pad_id=0,
        unk_id=1,
        bos_id=2,
        eos_id=3,
        hard_vocab_limit=False,
        shuffle_input_sentence=True
    )

    print("Airi tokenizer training completed.")
    print(f"Tokenizer saved in: {OUTPUT_DIR}")


if __name__ == "__main__":
    train_tokenizer()
