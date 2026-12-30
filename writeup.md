# Assignment 1 Write Up
 

## Problem Unicode1

### Question A) What Unicode Character does `chr(0)` return?

It returns `\x00` which appears to be the null character.

### Question B) How does this character’s string representation (__repr__()) differ from its printed representation?

Printing just leaves a blank space, or blank line, while the repr representation is the `\x00` representation I say. 
Perhaps this is byte representation vs printed representation? 

### Question C) What happens when this character occurs in text? 

It seemingly adds nothing to the printed representation inside the text, but adds an invisible character in its return representation. Its a character that does not have visible showing in the text. 


## Problem Unicode2


### Question A) What are some reasons to prefer training our tokenizer on UTF-8 encoded bytes, rather than UTF-16 or UTF-32?

```
>>> test = "how are yall doin'g today"
>>> utf8_encoded = test.encode("utf-8")
>>> utf16_encoded = test.encode("utf-16")
>>> utf32_encoded = test.encode("utf-32")
>>> print(len(utf8_encoded))
25
>>> print(len(utf16_encoded))
52
>>> print(len(utf32_encoded))
104
```

This suggests that UTF-8 ensures we have less bytes representing a string, which helps with efficiency as we will have less tokens we will have to deal with pre-merging. 


### Question B) Consider the following (incorrect) function, which is intended to decode a UTF-8 byte string into a Unicode string. Why is this function incorrect? Provide an example of an input byte string that yields incorrect results.

```
>>> decode_utf8_bytes_to_str_wrong("こんにちは".encode("utf-8"))
Traceback (most recent call last):
  File "<python-input-18>", line 1, in <module>
    decode_utf8_bytes_to_str_wrong("こんにちは".encode("utf-8"))
    ~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^
  File "<python-input-14>", line 2, in decode_utf8_bytes_to_str_wrong
    return "".join([bytes([b]).decode("utf-8") for b in bytestring])
                    ~~~~~~~~~~~~~~~~~^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode byte 0xe3 in position 0: unexpected end of data
```
This function is incorrect because it presumes one byte corresponds to one unicode character, but in fact there are cases in which many bytes are needed for one unicode character, an assumption implied in the list comprehension that decoding byte by byte is same as decoding entire list. 

### Question C) Give a two-byte sequence that does not decode to any Unicode character(s).

```
>>> b'\x81\xaf'.decode("utf-8")
Traceback (most recent call last):
  File "<python-input-28>", line 1, in <module>
    b'\x81\xaf'.decode("utf-8")
    ~~~~~~~~~~~~~~~~~~^^^^^^^^^
UnicodeDecodeError: 'utf-8' codec can't decode byte 0x81 in position 0: invalid start byte
```

This fails since \x81 is not a starting byte for a unicode, it presumably can only be in the middle or end of a representation of a unicode character. 




## Problem Train_BPE_Tinystories


### Question A) 



11.1 seconds of system time, 221.64 seconds of user time
51.93 seconds of wall clock time
The longest word/token is b' responsibility' with length 15. 
656 MB of memory. 

### Question B) 


The part that takes is this line ` if pair_freq[pairr] == max_freq:`, suggesting that we are looping through lots of pairs. This suggests a better data structure may be needed, but I dont want to deal with tie breaking behavior in a heap.