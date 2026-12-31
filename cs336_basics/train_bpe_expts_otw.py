from cs336_basics.train_bpe import *
import json
import os
import pickle

vocab, merges = train_bpe(r'/home/iraj/projects/winter/assignment1-basics/data/owt_train.txt', 32000, ["<|endoftext|>"])
with open("merges_owtt.pkl", "wb") as file:
    pickle.dump(merges, file)

with open("vocab_owtt.pkl", "wb") as file:
    pickle.dump(vocab, file)
longest = 0
longest_val = []
for byte in vocab.values():
    if len(byte) >= longest:
        longest = len(byte)
        longest_val = byte
print("Longest Vocab: ", longest_val, " length ", longest)