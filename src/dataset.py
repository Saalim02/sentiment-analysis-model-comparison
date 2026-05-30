import torch

from torch.utils.data import Dataset


class IMDBDataset(Dataset):


    def __init__(self, features, labels):


        self.features = features

        self.labels = labels


    def __len__(self):


        return len(self.features)


    def __getitem__(self, index):


        feature = torch.tensor(self.features[index], dtype=torch.long)

        label = torch.tensor(self.labels[index], dtype=torch.long)


        return feature, label