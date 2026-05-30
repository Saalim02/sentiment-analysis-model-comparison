import torch


def evaluate_model(

    model,

    dataloader,

    device
):


    model.eval()


    correct_predictions = 0

    total_predictions = 0


    with torch.no_grad():


        for batch_features, batch_labels in dataloader:


            batch_features = batch_features.to(device)

            batch_labels = batch_labels.to(device)


            outputs = model(batch_features)


            predicted_classes = torch.argmax(

                outputs,

                dim=1
            )


            correct_predictions += (

                predicted_classes == batch_labels

            ).sum().item()


            total_predictions += batch_labels.size(0)


    accuracy = (

        correct_predictions / total_predictions
    )


    return accuracy