
from transformers import GPT2Tokenizer

# Load the pretrained GPT-2 tokenizer
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")

# First sentence
phrase = "Artificial intelligence is metamorphosing the world!"

# 1. Tokenize the sentence
tokens = tokenizer.tokenize(phrase)

print("=== PART 1: TOKENIZATION ===")
print("Original sentence:", phrase)
print("Tokens:", tokens)
print("Number of tokens:", len(tokens))

# 2. Convert tokens into token IDs
token_ids = tokenizer.encode(phrase, add_special_tokens=False)

print("\n=== PART 2: TOKEN IDS ===")
print("Token IDs:", token_ids)

# Decode each token ID individually
print("\nIndividual token decoding:")
for tid in token_ids:
    txt = tokenizer.decode([tid])
    print(tid, repr(txt))

# 3. Display tokens, IDs and decoded values together
print("\n=== PART 3: TOKEN DETAILS ===")
for token, tid in zip(tokens, token_ids):
    print(f"Token: {repr(token):25} | ID: {tid:6} | Decoded: {repr(tokenizer.decode([tid]))}")

# 4. Tokenize the second sentence
phrase2 = (
    "GPT models use BPE tokenization to process unusual words "
    "like antidisestablishmentarianism."
)

tokens2 = tokenizer.tokenize(phrase2)

print("\n=== PART 4: LONG WORD TOKENIZATION ===")
print("Original sentence:", phrase2)
print("Tokens:", tokens2)
print("Number of tokens:", len(tokens2))

# Isolate the long word to inspect its subword units
long_word = "antidisestablishmentarianism"
long_word_tokens = tokenizer.tokenize(" " + long_word)

print("\nLong word:", long_word)
print("Sub-tokens:", long_word_tokens)
print("Number of sub-tokens:", len(long_word_tokens))
