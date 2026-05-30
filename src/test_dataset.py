from dataset import IMDBDataset
from torch.utils.data import DataLoader


sample_features = [

    [1, 2, 3, 0, 0],

    [4, 5, 6, 7, 0]
]


sample_labels = [1, 0]


dataset = IMDBDataset(sample_features, sample_labels)
dataloader = DataLoader(

    dataset,

    batch_size=2,

    shuffle=True
)

for batch_features, batch_labels in dataloader:    

    print(batch_features)

    print(batch_labels)

    print(batch_features.shape)

    print(batch_labels.shape)

    print("-----")




