class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.special_tokens = special_tokens

    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):

        vocab = _vocab_file(vocab_filepath, special_tokens)
        merges = _merges_file(merges_filepath)
        special_tokens = special_tokens
        return Tokenizer(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        '''
        encode input text into a sequence of tokenID's
        '''
        NotImplemented
    
    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        '''
        Given iterable strings, give generator of token ids that is lazy
        '''
        NotImplemented
    
    def decode(self, ids: list[int]) -> str:
        '''
        Decode sequence of token ids into text
        '''
        NotImplemented




def _vocab_file(vocab_filepath) -> dict[int, bytes]:
    '''
    Given serialized vocab file returns,
    give dictionary object
    '''
    NotImplemented 
