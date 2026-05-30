import pickle


def save_vocab(vocab, filepath):


    with open(filepath, "wb") as file:


        pickle.dump(vocab, file)



def load_vocab(filepath):


    with open(filepath, "rb") as file:


        vocab = pickle.load(file)


    return vocab