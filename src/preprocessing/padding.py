def pad_sequences(sequences, max_length):


    padded_sequences = []


    for sequence in sequences:


        padded_sequence = sequence[:max_length]


        while len(padded_sequence) < max_length:


            padded_sequence.append(0)


        padded_sequences.append(padded_sequence)


    return padded_sequences