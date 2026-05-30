import torch

import torch.nn as nn

from torch.utils.data import DataLoader

from dataset import IMDBDataset

from models.ann_model import ANNModel

from training.trainer import train_model

from training.evaluator import evaluate_model


sample_features = [

    [1, 2, 3, 0, 0],

    [4, 5, 6, 7, 0],

    [8, 9, 10, 11, 12],

    [13, 14, 15, 0, 0]
]


sample_labels = [1, 0, 1, 0]


dataset = IMDBDataset(

    sample_features,

    sample_labels
)


dataloader = DataLoader(

    dataset,

    batch_size=2,

    shuffle=True
)


model = ANNModel(

    vocab_size=100,

    embedding_dim=16,

    hidden_dim=8,

    output_dim=2
)


criterion = nn.CrossEntropyLoss()


optimizer = torch.optim.Adam(

    model.parameters(),

    lr=0.001
)


loss = train_model(

    model,

    dataloader,

    criterion,

    optimizer
)


accuracy = evaluate_model(

    model,

    dataloader
)


print("Training Loss:", loss)

print("Accuracy:", accuracy)