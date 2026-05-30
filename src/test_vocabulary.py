from preprocessing.text_cleaner import clean_text

from preprocessing.tokenizer import tokenize

from preprocessing.vocabulary import Vocabulary


sample_sentences = [

    "I love this movie",

    "This movie is amazing",

    "I hate bad movies"
]


cleaned_sentences = []


for sentence in sample_sentences:


    cleaned_text = clean_text(sentence)

    tokens = tokenize(cleaned_text)

    cleaned_sentences.append(tokens)


vocab = Vocabulary()

vocab.build_vocabulary(cleaned_sentences)


print(vocab.word_to_index)


sample_tokens = tokenize(clean_text("I love movie"))


numericalized_text = vocab.numericalize(sample_tokens)


print(numericalized_text)