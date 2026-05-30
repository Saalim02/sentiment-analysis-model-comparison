import torch

import torch.nn as nn


class ANNModel(nn.Module):


    def __init__(

        self,

        vocab_size,

        embedding_dim,

        hidden_dim,

        output_dim
    ):


        super().__init__()


        self.embedding = nn.Embedding(

            vocab_size,

            embedding_dim
        )


        self.fc1 = nn.Linear(

            embedding_dim,

            hidden_dim
        )


        self.relu = nn.ReLU()


        self.fc2 = nn.Linear(

            hidden_dim,

            output_dim
        )


    def forward(self, x):


        embedded = self.embedding(x)


        pooled = embedded.mean(dim=1)


        hidden = self.fc1(pooled)


        activated = self.relu(hidden)


        output = self.fc2(activated)


        return output