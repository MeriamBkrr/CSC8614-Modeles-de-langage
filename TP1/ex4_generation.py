
import time
import torch
from transformers import GPT2LMHeadModel, GPT2Tokenizer

# ============================================================
# 1. INITIALIZATION
# ============================================================

SEED = 42

torch.manual_seed(SEED)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(SEED)

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

print("Loading GPT-2...")
tokenizer = GPT2Tokenizer.from_pretrained("gpt2")
model = GPT2LMHeadModel.from_pretrained("gpt2")
model.to(device)
model.eval()

prompt = "The future of artificial intelligence is"
inputs = tokenizer(prompt, return_tensors="pt").to(device)

print("Device:", device)
print("Seed:", SEED)
print("Prompt:", prompt)


# ============================================================
# 2. GREEDY DECODING
# ============================================================

print("\n" + "=" * 65)
print("PART 1: GREEDY DECODING")
print("=" * 65)

print("Three greedy generations:")

for i in range(1, 4):
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_length=50,
            do_sample=False,
            pad_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(outputs[0], skip_special_tokens=True)
    print(f"\nGreedy generation {i}:")
    print(text)


# ============================================================
# 3. SAMPLING: TEMPERATURE, TOP-K AND TOP-P
# ============================================================

print("\n" + "=" * 65)
print("PART 2: SAMPLING")
print("=" * 65)

def generate_once(seed):
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=50,
            do_sample=True,
            temperature=0.7,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )

    return tokenizer.decode(out[0], skip_special_tokens=True)


sampling_results = {}

for s in [1, 2, 3, 4, 5]:
    text = generate_once(s)
    sampling_results[s] = text
    print(f"\nSEED {s}")
    print(text)
    print("-" * 50)


# ============================================================
# 4. REPETITION PENALTY COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("PART 3: REPETITION PENALTY")
print("=" * 65)

comparison_seed = 42

# Without repetition penalty
torch.manual_seed(comparison_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(comparison_seed)

with torch.no_grad():
    out_without_penalty = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        repetition_penalty=1.0,
        pad_token_id=tokenizer.eos_token_id
    )

# With repetition penalty
torch.manual_seed(comparison_seed)
if torch.cuda.is_available():
    torch.cuda.manual_seed_all(comparison_seed)

with torch.no_grad():
    out_with_penalty = model.generate(
        **inputs,
        max_length=50,
        do_sample=True,
        temperature=0.7,
        top_k=50,
        top_p=0.95,
        repetition_penalty=2.0,
        pad_token_id=tokenizer.eos_token_id
    )

text_without = tokenizer.decode(
    out_without_penalty[0], skip_special_tokens=True
)
text_with = tokenizer.decode(
    out_with_penalty[0], skip_special_tokens=True
)

print("\nWithout repetition penalty (1.0):")
print(text_without)

print("\nWith repetition penalty (2.0):")
print(text_with)


# ============================================================
# 5. TEMPERATURE COMPARISON
# ============================================================

print("\n" + "=" * 65)
print("PART 4: TEMPERATURE COMPARISON")
print("=" * 65)

for temperature in [0.1, 2.0]:
    torch.manual_seed(42)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(42)

    with torch.no_grad():
        out = model.generate(
            **inputs,
            max_length=50,
            do_sample=True,
            temperature=temperature,
            top_k=50,
            top_p=0.95,
            pad_token_id=tokenizer.eos_token_id
        )

    text = tokenizer.decode(out[0], skip_special_tokens=True)

    print(f"\nTemperature = {temperature}")
    print(text)


# ============================================================
# 6. BEAM SEARCH WITH 5 BEAMS
# ============================================================

print("\n" + "=" * 65)
print("PART 5: BEAM SEARCH (5 BEAMS)")
print("=" * 65)

with torch.no_grad():
    out_beam = model.generate(
        **inputs,
        max_length=50,
        num_beams=5,
        do_sample=False,
        early_stopping=True,
        pad_token_id=tokenizer.eos_token_id
    )

txt_beam = tokenizer.decode(out_beam[0], skip_special_tokens=True)
print("\nBeam search (5 beams):")
print(txt_beam)


# ============================================================
# 7. BEAM SEARCH TIMING: 5, 10 AND 20 BEAMS
# ============================================================

print("\n" + "=" * 65)
print("PART 6: BEAM SEARCH TIMING")
print("=" * 65)

for num_beams in [5, 10, 20]:

    # Synchronize GPU before starting the timer
    if torch.cuda.is_available():
        torch.cuda.synchronize()

    start_time = time.perf_counter()

    with torch.no_grad():
        output = model.generate(
            **inputs,
            max_length=50,
            num_beams=num_beams,
            do_sample=False,
            early_stopping=True,
            pad_token_id=tokenizer.eos_token_id
        )

    if torch.cuda.is_available():
        torch.cuda.synchronize()

    elapsed_time = time.perf_counter() - start_time

    generated_text = tokenizer.decode(
        output[0], skip_special_tokens=True
    )

    print(f"\nNumber of beams: {num_beams}")
    print(f"Generation time: {elapsed_time:.4f} seconds")
    print(generated_text)


print("\n" + "=" * 65)
print("EXERCISE 4 COMPLETED SUCCESSFULLY!")
print("=" * 65)
