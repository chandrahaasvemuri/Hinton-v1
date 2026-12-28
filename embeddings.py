
import torch
import torch.nn as nn
from batch import get_batch, device

vocab_size = 2048
block_size = 128
n_embd = 128


class Embeddings(nn.Module):

    def __init__(self):
        super().__init__()

        self.token_embedding = nn.Embedding(
            vocab_size, n_embd
        )

        self.position_embedding = nn.Embedding(
            block_size, n_embd
        )

    def forward(self, idx):

        B, T = idx.shape

        tok_emb = self.token_embedding(idx)

        positions = torch.arange(T, device=idx.device)

        pos_emb = self.position_embedding(positions)

        x = tok_emb + pos_emb

        return x


if __name__ == "__main__":

    model = Embeddings().to(device)

    x, y = get_batch()

    output = model(x)

    print("Device:", device)
    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("First token ID:", x[0, 0].item())
    print("First token vector:", output[0, 0, :10])

    print("Parameters:",
          sum(p.numel() for p in model.parameters()))
