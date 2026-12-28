
import torch
import numpy as np

device = "mps" if torch.backends.mps.is_available() else "cpu"

batch_size = 8
block_size = 128

train_data = np.memmap(
    "train.bin", dtype=np.uint16, mode="r"
)

val_data = np.memmap(
    "validation.bin", dtype=np.uint16, mode="r"
)


def get_batch(split="train"):

    data = train_data if split == "train" else val_data

    ix = torch.randint(
        len(data) - block_size, (batch_size,)
    ).tolist()

    x = torch.stack([
        torch.from_numpy(
            data[i:i + block_size].astype(np.int64)
        )
        for i in ix
    ])

    y = torch.stack([
        torch.from_numpy(
            data[i + 1:i + block_size + 1].astype(np.int64)
        )
        for i in ix
    ])

    return x.to(device), y.to(device)


if __name__ == "__main__":

    x, y = get_batch()

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Target shape:", y.shape)
    print("Input:", x[0][:10])
    print("Target:", y[0][:10])
