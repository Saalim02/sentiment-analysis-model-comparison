from datasets import load_dataset
import random
import torch
import torch.nn as nn

from torch.utils.data import DataLoader

from preprocessing.text_cleaner import clean_text
from preprocessing.tokenizer import tokenize
from preprocessing.vocabulary import Vocabulary
from preprocessing.padding import pad_sequences
from utils.vocab_utils import save_vocab
from dataset import IMDBDataset

from models.ann_model import ANNModel

from training.trainer import train_model
from training.evaluator import evaluate_model

from config import MAX_SEQUENCE_LENGTH
from config import EMBEDDING_DIM
from config import HIDDEN_DIM
from config import OUTPUT_DIM
from config import BATCH_SIZE
from config import LEARNING_RATE
from config import EPOCHS


device = torch.device(
    "cuda" if torch.cuda.is_available()
    else "cpu"
)


imdb_dataset = load_dataset("imdb")


train_reviews = imdb_dataset["train"]["text"]
train_labels = imdb_dataset["train"]["label"]

test_reviews = imdb_dataset["test"]["text"]
test_labels = imdb_dataset["test"]["label"]


train_data = list(zip(train_reviews, train_labels))

random.shuffle(train_data)




train_reviews, train_labels = zip(*train_data)


test_data = list(zip(test_reviews, test_labels))

random.shuffle(test_data)




test_reviews, test_labels = zip(*test_data)


# =========================
# TRAIN PREPROCESSING
# =========================

train_tokenized_sentences = []

for review in train_reviews:

    cleaned_text = clean_text(review)

    tokens = tokenize(cleaned_text)

    train_tokenized_sentences.append(tokens)


# =========================
# BUILD VOCAB
# =========================

vocab = Vocabulary()

vocab.build_vocabulary(train_tokenized_sentences)


# =========================
# TRAIN NUMERICALIZATION
# =========================

train_numericalized_sentences = []

for sentence in train_tokenized_sentences:

    numericalized_sentence = vocab.numericalize(sentence)

    train_numericalized_sentences.append(
        numericalized_sentence
    )


# =========================
# TEST PREPROCESSING
# =========================

test_tokenized_sentences = []

for review in test_reviews:

    cleaned_text = clean_text(review)

    tokens = tokenize(cleaned_text)

    test_tokenized_sentences.append(tokens)


# =========================
# TEST NUMERICALIZATION
# =========================

test_numericalized_sentences = []

for sentence in test_tokenized_sentences:

    filtered_sentence = []

    for word in sentence:

        if word in vocab.word_to_index:

            filtered_sentence.append(
                vocab.word_to_index[word]
            )

    test_numericalized_sentences.append(
        filtered_sentence
    )


# =========================
# PADDING
# =========================

train_padded_sequences = pad_sequences(

    train_numericalized_sentences,

    MAX_SEQUENCE_LENGTH
)


test_padded_sequences = pad_sequences(

    test_numericalized_sentences,

    MAX_SEQUENCE_LENGTH
)


# =========================
# DATASETS
# =========================

train_dataset = IMDBDataset(

    train_padded_sequences,

    train_labels
)


test_dataset = IMDBDataset(

    test_padded_sequences,

    test_labels
)


# =========================
# DATALOADERS
# =========================

train_loader = DataLoader(

    train_dataset,

    batch_size=BATCH_SIZE,

    shuffle=True
)


test_loader = DataLoader(

    test_dataset,

    batch_size=BATCH_SIZE,

    shuffle=False
)


# =========================
# MODEL
# =========================

vocab_size = len(vocab.word_to_index) + 1


model = ANNModel(

    vocab_size=vocab_size,

    embedding_dim=EMBEDDING_DIM,

    hidden_dim=HIDDEN_DIM,

    output_dim=OUTPUT_DIM
)


model = model.to(device)




# =========================
# LOSS + OPTIMIZER
# =========================

criterion = nn.CrossEntropyLoss()

optimizer = torch.optim.Adam(

    model.parameters(),

    lr=LEARNING_RATE
)


# =========================
# TRAINING LOOP
# =========================

for epoch in range(EPOCHS):

    training_loss = train_model(

        model,

        train_loader,

        criterion,

        optimizer,

        device
    )


    accuracy = evaluate_model(

        model,

        test_loader,

        device
    )


    print(f"Epoch {epoch+1}")

    print(f"Loss: {training_loss:.4f}")

    print(f"Accuracy: {accuracy:.4f}")

    print("-------------------")


# =========================
# SAVE MODEL
# =========================

torch.save(

    model.state_dict(),

    "saved_models/ann_model.pth"
)

print("Model Saved Successfully")


# =========================
# SAVE VOCAB
# =========================

save_vocab(

    vocab,

    "saved_models/vocab.pkl"
)

print("Vocabulary Saved Successfully")

print(f"Epoch {epoch+1}")

print(f"Loss: {training_loss:.4f}")

print(f"Accuracy: {accuracy:.4f}")

print("-------------------")

print(train_labels[:20])

print(test_labels[:20])

print(len(train_dataset))

print(len(test_dataset))

print("Train Reviews:", len(train_padded_sequences))

print("Test Reviews:", len(test_padded_sequences))

print(
    "First Sequence Length:",
    len(train_padded_sequences[0])
)

print(
    "Vocabulary Size:",
    len(vocab.word_to_index)
)