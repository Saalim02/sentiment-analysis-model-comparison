from preprocessing.padding import pad_sequences


sample_sequences = [

    [1, 2],

    [1, 2, 3, 4],

    [1]
]


padded_output = pad_sequences(sample_sequences, max_length=6)


print(padded_output)