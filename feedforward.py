
import torch
import torch.nn as nn

n_embd = 128


class FeedForward(nn.Module):

    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(n_embd, 4 * n_embd),
            nn.GELU(),
            nn.Linear(4 * n_embd, n_embd)
        )

    def forward(self, x):
        return self.net(x)


if __name__ == "__main__":

    from batch import device

    model = FeedForward().to(device)

    x = torch.randn(8, 128, 128, device=device)

    output = model(x)

    print("Input shape:", x.shape)
    print("Output shape:", output.shape)

    print("Parameters:",
          sum(p.numel() for p in model.parameters()))
