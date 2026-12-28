from datasets import load_dataset

dataset = load_dataset(
    "roneneldan/TinyStories",
    streaming=True
)

for split, count in [("train", 10000), ("validation", 1000)]:

    with open(f"{split}.txt", "w", encoding="utf-8") as f:

        for story in dataset[split].take(count):
            f.write(story["text"] + "\n\n")

    print(f"{split} downloaded!")