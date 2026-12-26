
import sentencepiece as spm


class AiriTokenizer:
    def __init__(self, model_path):
        self.processor = spm.SentencePieceProcessor(
            model_file=model_path
        )

    def encode(self, text):
        return self.processor.encode(
            text,
            out_type=int
        )

    def decode(self, token_ids):
        return self.processor.decode(token_ids)

    @property
    def vocab_size(self):
        return self.processor.vocab_size()


if __name__ == "__main__":
    print("Airi tokenizer module loaded.")
