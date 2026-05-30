class Vocabulary:


    def __init__(self):

        self.word_to_index = {}

        self.index_to_word = {}

        self.current_index = 1


    def build_vocabulary(self, tokenized_sentences):


        for sentence in tokenized_sentences:


            for word in sentence:


                if word not in self.word_to_index:


                    self.word_to_index[word] = self.current_index


                    self.index_to_word[self.current_index] = word


                    self.current_index += 1


    def numericalize(self, tokens):


        return [self.word_to_index[word] for word in tokens]