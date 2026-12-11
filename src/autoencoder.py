
import torch
import torch.nn as nn


class FraudAutoencoder(nn.Module):

    def __init__(self, input_dim=30):
        super().__init__()

        # Encoder: compress transaction features
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 24),
            nn.ReLU(),

            nn.Linear(24, 16),
            nn.ReLU(),

            nn.Linear(16, 8),
            nn.ReLU()
        )

        # Decoder: reconstruct original features
        self.decoder = nn.Sequential(
            nn.Linear(8, 16),
            nn.ReLU(),

            nn.Linear(16, 24),
            nn.ReLU(),

            nn.Linear(24, input_dim)
        )

    def forward(self, x):
        encoded = self.encoder(x)
        reconstructed = self.decoder(encoded)
        return reconstructed
