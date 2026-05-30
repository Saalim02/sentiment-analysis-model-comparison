from preprocessing.text_cleaner import clean_text

from preprocessing.tokenizer import tokenize


sample_text = "I LOVE this Movie!!! 100%"


cleaned_text = clean_text(sample_text)

tokens = tokenize(cleaned_text)

print(tokens)