import torch


def train_model(

    model,

    dataloader,

    criterion,

    optimizer,
    
    device
):


    model.train()


    total_loss = 0


    for batch_features, batch_labels in dataloader:
        
        batch_features = batch_features.to(device)
        
        batch_labels = batch_labels.to(device)


        optimizer.zero_grad()


        outputs = model(batch_features)


        loss = criterion(outputs, batch_labels)


        loss.backward()


        optimizer.step()


        total_loss += loss.item()


    average_loss = total_loss / len(dataloader)


    return average_loss