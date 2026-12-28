
import torch
import torch.nn as nn
import torch.nn.functional as F

from embeddings import Embeddings
from batch import get_batch, device

n_embd = 128
head_size = 32


class Head(nn.Module):

    def __init__(self, head_size):
        super().__init__()

        self.query = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.key = nn.Linear(
            n_embd, head_size, bias=False
        )

        self.value = nn.Linear(
            n_embd, head_size, bias=False
        )

    def forward(self, x):

        q = self.query(x)
        k = self.key(x)
        v = self.value(x)

        out = F.scaled_dot_product_attention(
            q.unsqueeze(1),
            k.unsqueeze(1),
            v.unsqueeze(1),
            is_causal=True
        )

        return out.squeeze(1)


if __name__ == "__main__":

    embedding = Embeddings().to(device)
    attention = Head(head_size).to(device)

    x, y = get_batch()

    x = embedding(x)
    output = attention(x)

    print("Device:", device)
    print("Embedding shape:", x.shape)
    print("Attention shape:", output.shape)

    print("Attention parameters:",
          sum(p.numel() for p in attention.parameters()))
