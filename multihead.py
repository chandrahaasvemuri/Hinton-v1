
import torch
import torch.nn as nn

from attention import Head
from embeddings import Embeddings
from batch import get_batch, device

n_embd = 128
n_head = 4
head_size = n_embd // n_head


class MultiHeadAttention(nn.Module):

    def __init__(self):
        super().__init__()

        self.heads = nn.ModuleList([
            Head(head_size) for _ in range(n_head)
        ])

        self.projection = nn.Linear(n_embd, n_embd)

    def forward(self, x):

        out = torch.cat(
            [head(x) for head in self.heads],
            dim=-1
        )

        return self.projection(out)


if __name__ == "__main__":

    embedding = Embeddings().to(device)
    attention = MultiHeadAttention().to(device)

    x, y = get_batch()

    x = embedding(x)
    output = attention(x)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("Parameters:",
          sum(p.numel() for p in attention.parameters()))
