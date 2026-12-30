from typing import BinaryIO
## Vocab Init
import regex as re
from collections import defaultdict
from itertools import repeat
from multiprocessing import Process
from concurrent.futures import ProcessPoolExecutor
import time
import copy
import os
def vocab_init() -> dict[int, bytes]:
    """
    Create one to one mapping from byte to integer, returning a dictionary
    >>> vocab_init()[222] == bytes([222])
    True
    """
    ret_dict = {}
    for byte_val in range(0, 256):
        ret_dict[byte_val] = bytes([byte_val])
    return ret_dict



def pretokenize(
    text: str
) -> dict[str, int]:
    """
    Given a string/set of text, this function seperates it into seperate words,
    then finds the frequency, returning a frequency dictionary of pretokens and how many times it appears
    in a given corpus
    >>> pretokenize("How are you doing today you")[" you"]
    2
    >>> pretokenize("How are you you today you")[" you"]
    3
    >>> pretokenize("How are you doing today you")[" doing"]
    1
    """
    ret_dict = {}
    #Pulled from pdf
    PAT = r"""'(?:[sdmt]|ll|ve|re)| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+"""
    for pretoken in re.finditer(PAT, text):
        ret_dict[pretoken.group()] = ret_dict.get(pretoken.group(), 0) + 1
    return ret_dict



def word_pair_init(
    word_to_freq: dict[str, int]
) -> tuple[dict[tuple[bytes, bytes], int], dict[tuple[bytes, bytes], list[list[bytes]]], dict[str, list[bytes]]]:
    """
    Initialization for bpe_merge function later on. Given initial pretoken to frequency mapping, want to make mappings for pair to word and pair frequency

    Returns initial pair_freq as first value, and pair to word as second output

    >>> word_pair_init({"low": 5, "lower": 2, "widest": 3, "newest": 6})[0][("o".encode("utf-8"), "w".encode("utf-8"))]
    7
    >>> word_pair_init({"low": 5, "lower": 2, "widest": 3, "newest": 6})[0][("e".encode("utf-8"), "r".encode("utf-8"))]
    2
    >>> len(word_pair_init({"low": 5, "lower": 2, "widest": 3, "newest": 6})[1][("o".encode("utf-8"), "w".encode("utf-8"))])
    2
    """
    word_to_bword = {}
    pair_to_word = {}
    pair_freq = {}
    for word in word_to_freq:
        encoded_word = word.encode("utf-8")
        for i in range(len(encoded_word) - 1):
            new_pair = (encoded_word[i:i+1], encoded_word[i+1:i+2])
            new_freq = word_to_freq[word]
            encoded_bytes = list(encoded_word)
            encoded_bytes = [bytes([x]) for x in encoded_bytes]
            word_to_bword[word] = encoded_bytes
            if word not in pair_to_word.get(new_pair, []):
                pair_to_word[new_pair] = pair_to_word.get(new_pair, []) + [word]
            pair_freq[new_pair] = pair_freq.get(new_pair, 0) + new_freq
    #print(pair_freq)
    return pair_freq, pair_to_word, word_to_bword

# Sad to seperate this function since I thought I can speed up by doing both increment and merge at same time
def word_merge(
    word_to_merge: list[bytes],
    pair_to_merge: tuple[bytes, bytes],
) -> list[bytes]:
    """
    Given word represented as list of bytes, I want to combine a given pair
    >>> word_merge([b'l', b'o', b'w', b'e'], (b'o', b'w'))
    [b'l', b'ow', b'e']
    >>> word_merge([b'l', b'o', b'w', b'e', b'o', b'w'], (b'o', b'w'))
    [b'l', b'ow', b'e', b'ow']
    >>> word_merge([b'o', b'w', b'e', b'r'], (b'o', b'w'))
    [b'ow', b'e', b'r']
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
    
    return ret_val

def adjacent_pair(
    effected_word: list[bytes],
    merged_word: list[bytes],
    pair: tuple[bytes, bytes],
    merged_pair: bytes,
) -> tuple[list[bytes], list[bytes]]:
    """
    From a word, and what was just merged, I want to return list of pairs, prefix and postfix based, that have been effected
    >>> adjacent_pair([b'l', b'o', b'w', b'e', b'o', b'w', b'p', b'o'], [b'l', b'ow', b'e', b'ow', b'p', b'o'], (b'o', b'w'), b'ow')
    ([b'l', b'e'], [b'e', b'p'])
    >>> adjacent_pair([b'o', b'w', b'e'], [b'ow', b'e'], (b'o', b'w'), b'ow')
    ([], [b'e'])
    """
    prefix_list = []
    suffix_list = []
    for i in range(len(merged_word)):
        if i < (len(merged_word) - 1):
            if merged_word[i+1] == merged_pair:
                prefix_list.append(merged_word[i])
        if i > 0:
            if merged_word[i-1] == merged_pair:
                suffix_list.append(merged_word[i])
    return prefix_list, suffix_list

def all_pairs(
    preword: list[bytes],
    postword: list[bytes],
) -> tuple[list[tuple[bytes, bytes]], list[tuple[bytes, bytes]]]:
    """ 
    Efficiency more like bad
    first list is all pairs in old word, thus we dec
    second list is all pairs in new word, we inc
    """
    dec_words = []
    inc_words = []
    for i in range(len(preword) - 1):
        new_pair = (preword[i], preword[i+1])
        dec_words.append(new_pair)
    for i in range(len(postword) - 1):
        new_pair = (postword[i], postword[i+1])
        inc_words.append(new_pair)
    return dec_words, inc_words
def bpe_merge(
    word_to_freq: dict[str, int],
    vocab: dict[bytes, int],
    final_vocab: int,
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
    """
    Given a dictionary showing word (as list bytes) to pair, 
    pair freq is each pair and their frequency
    word_to_pair is what words correlate to which pair
    >>> len(bpe_merge({"low": 5}, {0:b'l', 1 : b'o', 2:b'w'}, 4)[0])
    4
    >>> bpe_merge({"lowow": 5}, {0:b'l', 1 : b'o', 2:b'w'}, 4)[0][3]
    b'ow'
    """

    # Ok, im making a word to bword map
    pair_freq, pair_to_word, word_to_bword = word_pair_init(word_to_freq)
    #print(word_to_bword)
    merge_list = []
    if max(vocab) == final_vocab:
        return vocab, merge_list
    # Step one, find highest value in dictionary
    while max(vocab.keys()) + 1 != final_vocab:
        #print(len(vocab))
        # Find max value
        max_freq = max(pair_freq.values())
        max_pairs = []
        for pairr in pair_freq:
            if pair_freq[pairr] == max_freq:
                max_pairs.append(pairr)
        max_pair = max(max_pairs)
        #Create merged token
        merge_list.append(max_pair)
        merged = max_pair[0] + max_pair[1]
        # Add to vocab
        vocab[max(vocab.keys()) + 1] = merged
        # Hmmm, what now
        # Ok so i have merged, now I need to update all the frequencies
        # Ok look at pair, and find all effected words
       # print(len(pair_to_word.keys()))
        check_words = pair_to_word[max_pair]
        # See each word
        fixed_check_words = copy.deepcopy(check_words)
        for word in check_words:
           # print(word)
            prebword = word_to_bword[word]
           # print(prebword)
            merged_word = word_merge(prebword, max_pair)
           # print(merged_word)
            dec_pairs, inc_pairs = all_pairs(prebword, merged_word)
            inc_amnt = word_to_freq[word]
            for dec in dec_pairs:
                pair_freq[dec] = pair_freq.get(dec, 0) - inc_amnt
            for inc in inc_pairs:
                pair_freq[inc] = pair_freq.get(inc, 0) + inc_amnt
                if word not in pair_to_word.get(inc, []):
                    pair_to_word[inc] = pair_to_word.get(inc, []) + [word]
           
                
            #print(merged_word)
            word_to_bword[word] = merged_word
            
        pair_freq.pop(max_pair)
        #Whopsie, have to fix all words in fixed_check_words, across pair_to_word


        
    return vocab, merge_list


def find_chunk_boundaries(
    file: BinaryIO,
    desired_num_chunks: int,
    split_special_token: bytes,
) -> list[int]:
    """
    Chunk the file into parts that can be counted independently.
    May return fewer chunks if the boundaries end up overlapping.
    """
    assert isinstance(split_special_token, bytes), "Must represent special token as a bytestring"

    # Get total file size in bytes
    file.seek(0, os.SEEK_END)
    file_size = file.tell()
    file.seek(0)

    chunk_size = file_size // desired_num_chunks

    # Initial guesses for chunk boundary locations, uniformly spaced
    # Chunks start on previous index, don't include last index
    chunk_boundaries = [i * chunk_size for i in range(desired_num_chunks + 1)]
    chunk_boundaries[-1] = file_size

    mini_chunk_size = 4096  # Read ahead by 4k bytes at a time

    for bi in range(1, len(chunk_boundaries) - 1):
        initial_position = chunk_boundaries[bi]
        file.seek(initial_position)  # Start at boundary guess
        while True:
            mini_chunk = file.read(mini_chunk_size)  # Read a mini chunk

            # If EOF, this boundary should be at the end of the file
            if mini_chunk == b"":
                chunk_boundaries[bi] = file_size
                break

            # Find the special token in the mini chunk
            found_at = mini_chunk.find(split_special_token)
            if found_at != -1:
                chunk_boundaries[bi] = initial_position + found_at
                break
            initial_position += mini_chunk_size

    # Make sure all boundaries are unique, but might be fewer than desired_num_chunks
    return sorted(set(chunk_boundaries))




def multi_function(
start_end: tuple[any, any],
filename: str,
special_tokens: list[str],
) -> dict[str: int]:
    """
     For the multiprocessing
    """
    start = start_end[0]
    end = start_end[1]
    with open(filename, "rb") as f:
        f.seek(start)
        chunk = f.read(end - start).decode("utf-8", errors="ignore")
    
    safe_tokens = map(re.escape, special_tokens)
    safe_pat = "|".join(safe_tokens)
    docs = re.split(safe_pat, chunk)
    
    full_freq = {}
    for doc in docs:
        int_dict = pretokenize(doc)
        for word in int_dict:
            full_freq[word] = full_freq.get(word, 0) + int_dict[word]
    return full_freq


def train_bpe(
    input_path: str,
    vocab_size: int,
    special_tokens: list[str]
) -> tuple[dict[int, bytes], list[tuple[bytes, bytes]]]:
# ## Usage
    with open(input_path, "rb") as f:
         num_processes = 20
         boundaries = find_chunk_boundaries(f, num_processes, b"<|endoftext|>")
    processes = []
    #     # The following is a serial implementation, but you can parallelize this
    #     # by sending each start/end pair to a set of processes.
    list_of_chunks = zip(boundaries[:-1], boundaries[1:])
    with ProcessPoolExecutor(max_workers=num_processes) as exe:
        #for start, end in zip(boundaries[:-1], boundaries[1:]):
        results = exe.map(multi_function, list_of_chunks, repeat(input_path), repeat(special_tokens))

    #         f.seek(start)
    #         chunk = f.read(end - start).decode("utf-8", errors="ignore")
    #         # Run pre-tokenization on your chunk and store the counts for each pre-tok
    
    # merge all chunks into one huge thing
    full_pretoken = {}
    for result in results:
        for pretoken in result:
            full_pretoken[pretoken] = full_pretoken.get(pretoken, 0) + result[pretoken]
    #print(full_pretoken)

    # Create initial vocab
    vocab = vocab_init()
    # add special tokens to vocab
    for stok in special_tokens:
        vocab[max(vocab.keys()) + 1] = stok.encode("utf-8")
    vocab, merges = bpe_merge(full_pretoken, vocab, vocab_size)
    #print(len(vocab), len(merges))
    return vocab, merges

