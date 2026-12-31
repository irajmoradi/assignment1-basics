import regex as re
from cs336_basics.tokenizer import *
import random
import time
import numpy as np
ram = random.randint(1, 240)
start = 100*ram
end = start + 100000
input_path = r"/home/iraj/projects/winter/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt"
with open(input_path, "rb") as f:
    f.seek(start)
    chunk = f.read(end - start).decode("utf-8", errors="ignore")

ts_docs = re.split("<\|endoftext\|>", chunk)[:100]


input_path = r"/home/iraj/projects/winter/assignment1-basics/data/owt_valid.txt"
with open(input_path, "rb") as f:
    f.seek(start)
    chunk = f.read(end - start).decode("utf-8", errors="ignore")

owt_docs = re.split("<\|endoftext\|>", chunk)[:100]




merge_path = r'/home/iraj/projects/winter/assignment1-basics/merges_owtt.pkl'
vocab_path = r'/home/iraj/projects/winter/assignment1-basics/vocab_owtt.pkl'
owt_tokenizer = Tokenizer.from_files(vocab_path, merge_path)
merge_path_ts = r'/home/iraj/projects/winter/assignment1-basics/merges.pkl'
vocab_ts = r'/home/iraj/projects/winter/assignment1-basics/vocab.pkl'
ts_tokenizer = Tokenizer.from_files(vocab_ts, merge_path_ts)
avg = []

pile = 825000000000

for _token, tokeniz in [("owt_tok", owt_tokenizer), ("ts_tok", ts_tokenizer)]:
    for _text, docs in [("owt_docs", owt_docs), ("ts_docs", ts_docs)]:
        avg = []
        time_per_byte = []
        for i, doc in enumerate(docs):
            #print(doc.encode("utf-8"))
            #print(new_tokenizer.encode(doc))
            #print(len(doc.encode("utf-8"))/len(ts_tokenizer.encode(doc)))
            #print(i)
            
            start = time.perf_counter()
            tokeniz.encode(doc)
            end=time.perf_counter()
            doc_len = len(doc.encode("utf-8"))
            time_per_byte.append(doc_len/(end-start))
            avg.append(len(doc.encode("utf-8"))/len(tokeniz.encode(doc)))
        
        print(_token, _text)
        print("Compression_ratio:, ", sum(avg)/len(avg))
        print("byte/second", sum(time_per_byte)/len(time_per_byte) )
        print("Pile Esimate in Sec: ", pile/(sum(time_per_byte)/len(time_per_byte)))

arr = np.fromiter(owt_tokenizer.encode_iterable(owt_docs), dtype='uint16')
np.save("test", arr)



train_owt = r'/home/iraj/projects/winter/assignment1-basics/data/owt_train.txt'

with open(train_owt, 'r', encoding="utf-8") as f:
    arr = np.fromiter(owt_tokenizer.encode_iterable(f), dtype='uint16')
np.save("owl_seq_train", arr)

val_owt = r'/home/iraj/projects/winter/assignment1-basics/data/owt_valid.txt'

with open(val_owt, 'r', encoding="utf-8") as f:
    arr = np.fromiter(owt_tokenizer.encode_iterable(f), dtype='uint16')
np.save("owl_seq_val", arr)


ts_val = r'/home/iraj/projects/winter/assignment1-basics/data/TinyStoriesV2-GPT4-valid.txt'
with open(ts_val, 'r', encoding="utf-8") as f:
    arr = np.fromiter(ts_tokenizer.encode_iterable(f), dtype='uint16')
np.save("ts_seq_val", arr)


ts_train = r'/home/iraj/projects/winter/assignment1-basics/data/TinyStoriesV2-GPT4-train.txt'
with open(ts_train, 'r', encoding="utf-8") as f:
    arr = np.fromiter(ts_tokenizer.encode_iterable(f), dtype='uint16')
np.save("ts_seq_train", arr)