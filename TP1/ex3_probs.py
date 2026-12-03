
import math
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# Load GPT-2 and its tokenizer
print("Loading GPT-2...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.eval()

# Use GPU if available
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)
print("Device:", device)


def analyze_sentence(phrase, show_token_probabilities=False):
    """Compute conditional probabilities, log-probability and perplexity."""

    inputs = tokenizer(phrase, return_tensors="pt").to(device)
    input_ids = inputs["input_ids"][0]

    with torch.no_grad():
        outputs = model(**inputs)
        logits = outputs.logits

    # Convert logits into probabilities and log-probabilities
    probs = torch.softmax(logits, dim=-1)
    log_probs = torch.log_softmax(logits, dim=-1)

    total_logp = 0.0
    n = 0

    print(f"\nSentence: {phrase}")
    print("Tokens:", tokenizer.convert_ids_to_tokens(input_ids.tolist()))

    if show_token_probabilities:
        print("\nConditional probabilities:")
        for t in range(1, len(input_ids)):
            tok_id = input_ids[t].item()
            p = probs[0, t - 1, tok_id].item()
            tok_txt = tokenizer.decode([tok_id])
            print(t, repr(tok_txt), f"{p:.6e}")

    # Calculate the total log-probability
    for t in range(1, len(input_ids)):
        tok_id = input_ids[t].item()
        lp = log_probs[0, t - 1, tok_id].item()
        total_logp += lp
        n += 1

    # Calculate average negative log-probability and perplexity
    avg_neg_logp = -total_logp / n
    ppl = math.exp(avg_neg_logp)

    print("\nTotal log-probability:", total_logp)
    print("Average negative log-probability:", avg_neg_logp)
    print("Perplexity:", ppl)
    print("Number of predicted tokens:", n)

    return {
        "logp": total_logp,
        "perplexity": ppl,
        "avg_neg_logp": avg_neg_logp
    }


# PART 1: Conditional probabilities and perplexity
print("\n" + "=" * 60)
print("PART 1: ENGLISH SENTENCE")
print("=" * 60)

sentence_1 = "Artificial intelligence is fascinating."
result_1 = analyze_sentence(sentence_1, show_token_probabilities=True)


# PART 2: Compare word order
print("\n" + "=" * 60)
print("PART 2: WORD ORDER COMPARISON")
print("=" * 60)

sentence_2 = "Artificial fascinating intelligence is."
result_2 = analyze_sentence(sentence_2)

print("\nComparison:")
print("Original sentence perplexity:", result_1["perplexity"])
print("Reordered sentence perplexity:", result_2["perplexity"])


# PART 3: French sentence
print("\n" + "=" * 60)
print("PART 3: FRENCH SENTENCE")
print("=" * 60)

sentence_3 = "L'intelligence artificielle est fascinante."
result_3 = analyze_sentence(sentence_3)

print("\nLanguage comparison:")
print("English perplexity:", result_1["perplexity"])
print("Reordered English perplexity:", result_2["perplexity"])
print("French perplexity:", result_3["perplexity"])


# PART 4: Predict the next token
print("\n" + "=" * 60)
print("PART 4: NEXT TOKEN PREDICTION")
print("=" * 60)

prefix = "Artificial intelligence is"
inp = tokenizer(prefix, return_tensors="pt").to(device)

with torch.no_grad():
    out = model(**inp)
    logits2 = out.logits

# Get the logits at the last input position
last_logits = logits2[0, -1, :]
last_probs = torch.softmax(last_logits, dim=-1)

topk = 10
vals, idx = torch.topk(last_probs, k=topk)

print(f"\nPrefix: {prefix}")
print("\nTop 10 most probable next tokens:")

for rank, (p, tid) in enumerate(zip(vals.tolist(), idx.tolist()), start=1):
    print(rank, repr(tokenizer.decode([tid])), f"{p:.6e}")

print("\nExercise 3 completed successfully!")
