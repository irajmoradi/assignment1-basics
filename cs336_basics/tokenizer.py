from __future__ import annotations
import regex as re
import pickle


def _special_token(
    text: str,
    special_tokens: list[str]) -> list[str]:
    '''
    From a string, it breaks it up into 
    >>> _special_token("string1special_tokenstring2", ["special_token"])
    ['string1', 'special_token', 'string2']
    '''
    safe_tokens = map(re.escape, special_tokens)
    safe_pat = "(" + "|".join(safe_tokens) + ")"
    docs = re.split(safe_pat, text)
    return docs
    


def _pretokenize(
    text: str
) -> list[list[bytes]]:
    """
    Given a string/set of text, this function seperates it into seperate words, then turns them into individual bytes
    
    >>> _pretokenize("How are")[0]
    [b'H', b'o', b'w']
    >>> _pretokenize("How are")[1]
    [b' ', b'a', b'r', b'e']
    >>> len(_pretokenize("How are you doing today you"))
    6
    """
    ret_list = []
    
    #Pulled from pdf
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    for pretoken in re.finditer(PAT, text):
        byte_list = []
        encoded_word = pretoken.group().encode("utf-8")

        encoded_bytes = list(encoded_word)
        byte_list = [bytes([x]) for x in encoded_bytes]
       
        ret_list.append(byte_list)

    return ret_list


#Taken straight from train_bpe.py, perhaps should just important, but important I think to just have in here
def _word_merge(
    word_to_merge: list[bytes],
    pair_to_merge: tuple[bytes, bytes],
) -> tuple[list[bytes], list[tuple[bytes, bytes]]]:
    """
    Given word represented as list of bytes, I want to combine a given pair. I also want it to return list of pairs.
    >>> _word_merge([b'l', b'o', b'w', b'e'], (b'o', b'w'))[0]
    [b'l', b'ow', b'e']
    >>> _word_merge([b'l', b'o', b'w', b'e', b'o', b'w'], (b'o', b'w'))[0]
    [b'l', b'ow', b'e', b'ow']
    >>> _word_merge([b'o', b'w', b'e', b'r'], (b'o', b'w'))[0]
    [b'ow', b'e', b'r']
    >>> _word_merge([b'o', b'w', b'e', b'r'], (b'o', b'w'))[1]
    [(b'ow', b'e'), (b'e', b'r')]
    """

    # ok this should be two pointer
    ret_val = []
    left_pointer = 0
    right_pointer = 1
    while right_pointer < len(word_to_merge):
        if word_to_merge[left_pointer] == pair_to_merge[0] and word_to_merge[right_pointer] == pair_to_merge[1]:
            ret_val = ret_val + [pair_to_merge[0] + pair_to_merge[1]]
            left_pointer += 2
            right_pointer += 2
        else:
            ret_val = ret_val + [word_to_merge[left_pointer]]
            left_pointer += 1
            right_pointer += 1
        if left_pointer == len(word_to_merge) - 1:
            ret_val = ret_val + [word_to_merge[left_pointer]]
    
    pairs = []
    for i in range(len(ret_val) - 1):
        new_pair = (ret_val[i], ret_val[i+1])
        pairs.append(new_pair)
    return ret_val, pairs



def _apply_all_merges(
    pretoken: list[bytes],
    merges: list[tuple[bytes, bytes]],
    position_map: dict[tuple[bytes, bytes], int] | None,
    ) -> list[bytes]:
    '''
    Given list of merges in historical order
    applies each merge to the pretoken from "left to right"
    Primarily want speed implementation, since otherwise its arbitrary, ill probably create running list of pairs, thus will have _merge chance to help
    >>> _apply_all_merges([b't', b'h', b'e'], [(b't', b'h'), (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')])
    [b'the']
    >>> _apply_all_merges([b't', b'h', b'e'], [ (b' ', b'c'), (b' ', b'a'), (b'th', b'e'), (b' a', b't')])
    [b't', b'h', b'e']
    '''
    if position_map is None:
        pairs = []
        for i in range(len(pretoken) - 1):
            new_pair = (pretoken[i], pretoken[i+1])
            pairs.append(new_pair)
        for i in range(len(merges)):
            if merges[i] in pairs:
                pretoken, pairs = _word_merge(pretoken, merges[i])
    else:
        pairs = []
        for i in range(len(pretoken) - 1):
            new_pair = (pretoken[i], pretoken[i+1])
            pairs.append(new_pair)
        last_merge = -100
        min_num = min((position_map[x] for x in pairs if x in position_map), default=-100000000)
        
        while min_num > last_merge:
            min_pair = merges[min_num]
            pretoken, pairs = _word_merge(pretoken, min_pair)
            last_merge = position_map[min_pair]
            min_num = min((position_map[x] for x in pairs if x in position_map), default = -100000000)
        
    return pretoken

def _vocab_convert(
    reversed_vocab: dict[bytes, int],
    byte_seq: list[bytes],
) -> list[int]:
    '''
    Given list of bytes, return list of token ID's

    >>> _vocab_convert({0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}, [b'the'])
    [9]
    >>> _vocab_convert({0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}, [b' at', b'e'])
    [10, 3]

    '''
    #Reverse dictionary since we are looking up reversed
    # Adds space complexity but speeds up maybe?
    retlist = []
    for byte in byte_seq:
        retlist.append(reversed_vocab[byte])
    return retlist

def _vocab_decode(
    vocab: dict[int, bytes],
    token_seq: list[int],
) -> str:
    '''
    Turn token_sequence into string
    >>> vocab = {0: b' ', 1: b'a', 2: b'c', 3: b'e', 4: b'h', 5: b't', 6: b'th', 7: b' c', 8: b' a', 9: b'the', 10: b' at'}
    >>> _vocab_decode(vocab, [10, 3])
    ' ate'
    '''
    retlist = bytes()
    for token in token_seq:
        retlist = retlist + vocab[token]
    return retlist.decode("utf-8", errors="replace")

def _merges_file(merges_filepath) -> list[tuple[bytes, bytes]]:
    with open(merges_filepath, 'rb') as file:
        data = pickle.load(file)
    
    return data

def _vocab_file(vocab_filepath) -> dict[int, bytes]:
    '''
    Given serialized vocab file returns,
    give dictionary object
    '''
    with open(vocab_filepath, 'rb') as file:
        data = pickle.load(file)
    
    return data



class Tokenizer:
    def __init__(self, vocab, merges, special_tokens=None):
        self.vocab = vocab
        self.merges = merges
        self.position_map = None
        self.reversed_vocab = None
        self.special_tokens = special_tokens
        if special_tokens is not None:
            special_tokens = sorted(special_tokens, key = len, reverse=True)
            self.special_tokens = special_tokens
            for special_token in special_tokens:
                if special_token.encode("utf-8") not in self.vocab.values():
                    current_max = max(self.vocab.keys())
                    self.vocab[current_max + 1] = special_token.encode("utf-8")
    
    @classmethod
    def from_files(cls, vocab_filepath, merges_filepath, special_tokens=None):

        vocab = _vocab_file(vocab_filepath)
        merges = _merges_file(merges_filepath)
        special_tokens = special_tokens
        
        return Tokenizer(vocab, merges, special_tokens)

    def encode(self, text: str) -> list[int]:
        '''
        encode input text into a sequence of tokenID's
        '''
        #Need to add special_token handling
        if self.reversed_vocab is None: 
            reversed_vocab = {v: k for k, v in self.vocab.items()}
            self.reversed_vocab = reversed_vocab
        reversed_vocab = self.reversed_vocab

        if self.position_map is None:
            position_map = {}
            for i, merge in enumerate(self.merges):
                position_map[merge] = i
            self.position_map = position_map
        
        seq_ids = []
        if self.special_tokens is not None:
            split_text = _special_token(text, self.special_tokens)
           
            for split in split_text:
                if split in self.special_tokens:
                    seq_ids.extend(_vocab_convert(reversed_vocab, [split.encode("utf-8")]))
                else: 
                    for pretoken in _pretokenize(split):
                        encoded_text = _apply_all_merges(pretoken, self.merges, self.position_map)
                        seq_ids.extend(_vocab_convert(reversed_vocab, encoded_text))
        else:
            for pretoken in _pretokenize(text):
                    encoded_text = _apply_all_merges(pretoken, self.merges, self.position_map)
                    seq_ids.extend(_vocab_convert(reversed_vocab, encoded_text))
        
        return seq_ids
          
    def encode_iterable(self, iterable: Iterable[str]) -> Iterable[int]:
        '''
        Given iterable strings, give generator of token ids that is lazy
        '''
        for string in iterable:
            ids = self.encode(string)
            for _id in ids:
                yield _id

    
    def decode(self, ids: list[int]) -> str:
        '''
        Decode sequence of token ids into text
        '''
        return _vocab_decode(self.vocab, ids)




