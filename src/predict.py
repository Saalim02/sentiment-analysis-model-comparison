import torch

from models.ann_model import ANNModel

from preprocessing.text_cleaner import clean_text

from preprocessing.tokenizer import tokenize

from preprocessing.padding import pad_sequences

from utils.vocab_utils import load_vocab

from config import MAX_SEQUENCE_LENGTH

from config import EMBEDDING_DIM

from config import HIDDEN_DIM

from config import OUTPUT_DIM


device = torch.device(

    "cuda" if torch.cuda.is_available()

    else "cpu"
)


# =========================
# LOAD VOCAB
# =========================

vocab = load_vocab(

    "saved_models/vocab.pkl"
)


# =========================
# LOAD MODEL
# =========================

vocab_size = len(vocab.word_to_index) + 1


model = ANNModel(

    vocab_size=vocab_size,

    embedding_dim=EMBEDDING_DIM,

    hidden_dim=HIDDEN_DIM,

    output_dim=OUTPUT_DIM
)


model.load_state_dict(

    torch.load(

        "saved_models/ann_model.pth",

        map_location=device
    )
)


model = model.to(device)

model.eval()


# =========================
# CUSTOM INPUT
# =========================

review = input(

    "Enter Movie Review: "
)


# =========================
# PREPROCESSING
# =========================

cleaned_text = clean_text(review)

tokens = tokenize(cleaned_text)


numericalized_tokens = []


for word in tokens:


    if word in vocab.word_to_index:


        numericalized_tokens.append(

            vocab.word_to_index[word]
        )


padded_sequence = pad_sequences(

    [numericalized_tokens],

    MAX_SEQUENCE_LENGTH
)


input_tensor = torch.tensor(

    padded_sequence,

    dtype=torch.long
).to(device)


# =========================
# PREDICTION
# =========================

with torch.no_grad():


    output = model(input_tensor)


    prediction = torch.argmax(

        output,

        dim=1
    ).item()


# =========================
# RESULT
# =========================

if prediction == 1:

    print("Positive Review")

else:

    print("Negative Review")