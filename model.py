"""Model loading and batched generation."""
import torch
from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer

BASE_MODEL = "HuggingFaceTB/SmolLM2-360M-Instruct"


def device() -> str:
    if torch.cuda.is_available():
        return "cuda"
    if torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def precision() -> dict:
    """Mixed-precision flags for the trainer. A free Colab T4 uses fp16."""
    if not torch.cuda.is_available():
        return {"bf16": False, "fp16": False}
    bf16 = torch.cuda.is_bf16_supported(include_emulation=False)
    return {"bf16": bf16, "fp16": not bf16}


def load_tokenizer(name):
    tokenizer = AutoTokenizer.from_pretrained(name)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    return tokenizer


def load_model(name, adapter=None, load_4bit=False):
    """Load a base model. If an adapter is given, merge it into the weights."""
    kwargs = {"dtype": torch.float32}
    if load_4bit:
        if adapter:
            raise ValueError("--load-4bit is only supported without an adapter")
        from transformers import BitsAndBytesConfig
        compute = torch.bfloat16 if precision()["bf16"] else torch.float16
        kwargs = {
            "quantization_config": BitsAndBytesConfig(
                load_in_4bit=True, bnb_4bit_quant_type="nf4",
                bnb_4bit_compute_dtype=compute, bnb_4bit_use_double_quant=True),
            "device_map": {"": 0},
        }
    model = AutoModelForCausalLM.from_pretrained(name, **kwargs)
    if adapter:
        model = PeftModel.from_pretrained(model, adapter).merge_and_unload()
    return model


@torch.no_grad()
def generate(model, tokenizer, prompts, batch_size=16, max_new_tokens=128):
    """Greedy decoding for a list of chat prompts."""
    model.to(device()).eval()
    side, tokenizer.padding_side = tokenizer.padding_side, "left"
    replies = []
    for start in range(0, len(prompts), batch_size):
        texts = [tokenizer.apply_chat_template(p, tokenize=False, add_generation_prompt=True)
                 for p in prompts[start:start + batch_size]]
        batch = tokenizer(texts, return_tensors="pt", padding=True,
                          add_special_tokens=False).to(device())
        out = model.generate(**batch, max_new_tokens=max_new_tokens, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
        replies += tokenizer.batch_decode(out[:, batch["input_ids"].shape[1]:],
                                          skip_special_tokens=True)
    tokenizer.padding_side = side
    return replies
