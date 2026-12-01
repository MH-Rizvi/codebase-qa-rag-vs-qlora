
import torch
from pathlib import Path
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
)
from peft import PeftModel

BASE_MODEL = "mistralai/Mistral-7B-Instruct-v0.2"

ADAPTER_PATH = Path("checkpoints/run_001/epoch_2")

print("=" * 55)
print("LOCAL MISTRAL MODEL LOADING TEST")
print("=" * 55)

print(f"GPU: {torch.cuda.get_device_name(0)}")
print(f"Available VRAM: {torch.cuda.mem_get_info(0)[0] / 1024**3:.2f} GB")

# Original Run 001 quantization configuration
quantization_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.float16,
    bnb_4bit_use_double_quant=True,
)

print("\nLoading tokenizer...")

tokenizer = AutoTokenizer.from_pretrained(BASE_MODEL)

print("\nLoading base model in 4-bit...")

base_model = AutoModelForCausalLM.from_pretrained(
    BASE_MODEL,
    quantization_config=quantization_config,
    torch_dtype=torch.float16,
    device_map="auto",
    low_cpu_mem_usage=True,
)

print("\nBase model loaded successfully!")

print("\nLoading Run 001 Epoch 2 adapter...")

model = PeftModel.from_pretrained(
    base_model,
    ADAPTER_PATH,
    is_trainable=False,
)

model.eval()

print("\nAdapter loaded successfully!")

print("\nTesting generation...")

prompt = (
    "<s>[INST] @RoutAura. "
    "What is RoutAura, and who are its primary target users? "
    "[/INST]"
)

inputs = tokenizer(prompt, return_tensors="pt").to("cuda")

with torch.inference_mode():
    outputs = model.generate(
        **inputs,
        max_new_tokens=80,
        do_sample=False,
    )

response = tokenizer.decode(
    outputs[0][inputs["input_ids"].shape[1]:],
    skip_special_tokens=True,
)

print("\nMODEL RESPONSE:")
print(response)

print("\nGPU MEMORY:")
print(f"Allocated: {torch.cuda.memory_allocated() / 1024**3:.2f} GB")
print(f"Reserved:  {torch.cuda.memory_reserved() / 1024**3:.2f} GB")

print("\nMODEL LOADING TEST COMPLETED!")
