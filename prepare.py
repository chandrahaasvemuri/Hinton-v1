
import numpy as np
from tokenizers import Tokenizer

tokenizer = Tokenizer.from_file("tokenizer.json")
eos = tokenizer.token_to_id("[EOS]")

for split in ["train", "validation"]:

    with open(f"{split}.txt", encoding="utf-8") as f:
        stories = f.read().split("\n\n")

    token_ids = []

    for story in stories:
        if story.strip():
            token_ids.extend(tokenizer.encode(story).ids)
            token_ids.append(eos)

    data = np.array(token_ids, dtype=np.uint16)
    data.tofile(f"{split}.bin")

    print(f"{split}: {len(data):,} tokens")
    print(f"Size: {data.nbytes / 1024**2:.2f} MB")
