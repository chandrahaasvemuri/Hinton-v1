
from tokenizers import Tokenizer, models, trainers
from tokenizers import pre_tokenizers, decoders

# Create a BPE tokenizer
tokenizer = Tokenizer(models.BPE(unk_token="[UNK]"))

# Split text into byte-level units
tokenizer.pre_tokenizer = pre_tokenizers.ByteLevel(
    add_prefix_space=False
)

tokenizer.decoder = decoders.ByteLevel()

# Configure tokenizer training
trainer = trainers.BpeTrainer(
    vocab_size=2048,
    min_frequency=2,
    special_tokens=["[PAD]", "[UNK]", "[BOS]", "[EOS]"],
    initial_alphabet=pre_tokenizers.ByteLevel.alphabet()
)

# Train using TinyStories
tokenizer.train(["train.txt"], trainer)

# Save the trained tokenizer
tokenizer.save("tokenizer.json")

# Test the tokenizer
text = "Once upon a time, there was a little robot."
encoded = tokenizer.encode(text)

print("Original:", text)
print("Tokens:", encoded.tokens)
print("Token IDs:", encoded.ids)
print("Decoded:", tokenizer.decode(encoded.ids))
print("Vocabulary size:", tokenizer.get_vocab_size())
