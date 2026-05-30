import torch

from models.lstm_model import LSTMModel


sample_input = torch.tensor(

    [

        [1, 2, 3, 0, 0],

        [4, 5, 6, 7, 0]
    ]
)


model = LSTMModel(

    vocab_size=100,

    embedding_dim=16,

    hidden_dim=8,

    output_dim=2
)


output = model(sample_input)


print(output)

print(output.shape)