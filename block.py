
import torch
import torch.nn as nn

from multihead import MultiHeadAttention
from feedforward import FeedForward

n_embd = 128


class Block(nn.Module):

    def __init__(self):
        super().__init__()

        self.attention = MultiHeadAttention()
        self.ffn = FeedForward()

        self.ln1 = nn.LayerNorm(n_embd)
        self.ln2 = nn.LayerNorm(n_embd)

    def forward(self, x):

        x = x + self.attention(self.ln1(x))

        x = x + self.ffn(self.ln2(x))

        return x


if __name__ == "__main__":

    from batch import get_batch, device
    from embeddings import Embeddings

    embedding = Embeddings().to(device)
    block = Block().to(device)

    x, y = get_batch()

    x = embedding(x)
    output = block(x)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("Block parameters:",
          sum(p.numel() for p in block.parameters()))
