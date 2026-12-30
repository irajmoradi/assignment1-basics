from cs336_basics.train_bpe import *
import json
import os
import pickle

vocab, merges = train_bpe(r'/home/iraj/projects/winter/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt', 10000, ["<|endoftext|>"])
with open("merges.pkl", "wb") as file:
    pickle.dump(merges, file)

with open("vocab.pkl", "wb") as file:
    pickle.dump(vocab, file)
longest = 0
longest_val = []
for byte in vocab.values():
    if len(byte) >= longest:
        longest = len(byte)
        longest_val = byte
print("Longest Vocab: ", longest_val, " length ", longest)