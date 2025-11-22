#!/usr/bin/env python3
"""
Test a trained persona LoRA adapter.

Usage:
    python test_persona.py --persona dog --message "Hey, how are you?"
    python test_persona.py --persona dog  # Interactive mode
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import types
from pathlib import Path

# Disable torch.compile and prevent bitsandbytes issues (same as training)
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
os.environ["DISABLE_BITSANDBYTES_AUTO_INSTALL"] = "1"

# Patch import system to prevent bitsandbytes import
_original_import = __builtins__.__import__

def _patched_import(name, globals=None, locals=None, fromlist=(), level=0):
    if name == "bitsandbytes" or (name and name.startswith("bitsandbytes")):
        if name not in sys.modules:
            dummy = types.ModuleType(name)
            dummy.__version__ = "0.0.0"
            dummy.nn = types.ModuleType("nn")
            dummy.optim = types.ModuleType("optim")
            dummy.cuda_setup = types.ModuleType("cuda_setup")
            
            class DummyLinear8bitLt:
                pass
            class DummyLinear4bit:
                pass
            
            dummy.nn.Linear8bitLt = DummyLinear8bitLt
            dummy.nn.Linear4bit = DummyLinear4bit
            
            sys.modules[name] = dummy
            sys.modules[f"{name}.nn"] = dummy.nn
            sys.modules[f"{name}.optim"] = dummy.optim
            sys.modules[f"{name}.cuda_setup"] = dummy.cuda_setup
        return sys.modules[name]
    return _original_import(name, globals, locals, fromlist, level)

if isinstance(__builtins__, dict):
    __builtins__["__import__"] = _patched_import
else:
    __builtins__.__import__ = _patched_import

import torch

# Disable torch.compile
try:
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.disable = True
except:
    pass

if hasattr(torch, "compile"):
    _original_torch_compile = torch.compile
    def _noop_compile(func=None, *args, **kwargs):
        if func is not None:
            return func
        def decorator(f):
            return f
        return decorator
    torch.compile = _noop_compile

from peft import PeftModel
from transformers import AutoModelForCausalLM, AutoTokenizer


def load_persona_model(persona_key: str, adapter_dir: Path, base_model: str):
    """Load base model and LoRA adapter."""
    print(f"Loading base model: {base_model}")
    tokenizer = AutoTokenizer.from_pretrained(base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    model = AutoModelForCausalLM.from_pretrained(
        base_model,
        torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
        device_map="auto" if torch.cuda.is_available() else None,
    )
    
    if torch.cuda.is_available():
        model = model.to("cuda:0")
    
    print(f"Loading LoRA adapter from: {adapter_dir}")
    model = PeftModel.from_pretrained(model, str(adapter_dir))
    model.eval()
    
    # Load persona config
    config_file = adapter_dir / "persona_config.json"
    persona_config = None
    if config_file.exists():
        with open(config_file, 'r') as f:
            persona_config = json.load(f)
    
    return model, tokenizer, persona_config


def generate_response(
    model,
    tokenizer,
    message: str,
    persona_config: dict = None,
    max_new_tokens: int = 80,
    temperature: float = 0.7,
    top_p: float = 0.9,
):
    """Generate a response from the persona model."""
    # Build messages
    system_prompt = ""
    if persona_config:
        system_prompt = f"You are {persona_config.get('persona_name', '')}. {persona_config.get('persona_description', '')}"
    
    messages = []
    if system_prompt:
        messages.append({"role": "system", "content": system_prompt})
    messages.append({"role": "user", "content": message})
    
    # Apply chat template
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=True,
    )
    
    # Tokenize
    inputs = tokenizer(formatted, return_tensors="pt")
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda:0") for k, v in inputs.items()}
    
    # Generate
    with torch.no_grad():
        outputs = model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            temperature=temperature,
            top_p=top_p,
            do_sample=True,
            pad_token_id=tokenizer.eos_token_id,
            repetition_penalty=1.2,  # Reduce repetition
            no_repeat_ngram_size=3,  # Prevent 3-gram repetition
        )
    
    # Extract only the newly generated tokens (after the input)
    input_length = inputs['input_ids'].shape[1]
    generated_tokens = outputs[0][input_length:]
    
    # Decode only the generated part
    response = tokenizer.decode(generated_tokens, skip_special_tokens=True)
    
    # Clean up response
    response = response.strip()
    
    # Remove special tokens
    if tokenizer.eos_token:
        response = response.replace(tokenizer.eos_token, "").strip()
    if tokenizer.pad_token:
        response = response.replace(tokenizer.pad_token, "").strip()
    
    # Remove any chat template artifacts that might leak through
    # Remove system/user/assistant tags if present
    response = response.replace("<|system|>", "").replace("</|system|>", "")
    response = response.replace("<|user|>", "").replace("</|user|>", "")
    response = response.replace("<|assistant|>", "").replace("</|assistant|>", "")
    
    # Remove any remaining formatting
    response = response.replace("<|", "").replace("|>", "")
    
    # Clean up extra whitespace
    response = " ".join(response.split())
    
    return response.strip()


def main():
    parser = argparse.ArgumentParser(description="Test a trained persona LoRA adapter")
    parser.add_argument(
        "--persona",
        type=str,
        required=True,
        choices=["dog", "cat", "bird"],
        help="Which persona to test",
    )
    parser.add_argument(
        "--adapter-dir",
        type=str,
        default="./lora-adapters",
        help="Directory containing LoRA adapters",
    )
    parser.add_argument(
        "--message",
        type=str,
        default=None,
        help="Message to send (if not provided, enters interactive mode)",
    )
    parser.add_argument(
        "--max-tokens",
        type=int,
        default=80,
        help="Maximum tokens to generate (default: 80 for shorter responses)",
    )
    parser.add_argument(
        "--temperature",
        type=float,
        default=0.7,
        help="Generation temperature",
    )
    parser.add_argument(
        "--top-p",
        type=float,
        default=0.9,
        help="Top-p sampling",
    )
    
    args = parser.parse_args()
    
    adapter_dir = Path(args.adapter_dir) / args.persona
    
    if not adapter_dir.exists():
        print(f"Error: Adapter directory not found: {adapter_dir}")
        print("Please train the persona first using train_single_persona.py")
        return
    
    # Load persona config to get base model
    config_file = adapter_dir / "persona_config.json"
    if config_file.exists():
        with open(config_file, 'r') as f:
            persona_config = json.load(f)
        base_model = persona_config.get("base_model", "TinyLlama/TinyLlama-1.1B-Chat-v1.0")
    else:
        # Default fallback
        base_model = "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
        persona_config = None
    
    print("=" * 60)
    print(f"Loading {args.persona} persona...")
    print("=" * 60)
    
    model, tokenizer, loaded_config = load_persona_model(
        args.persona,
        adapter_dir,
        base_model
    )
    
    if loaded_config:
        persona_config = loaded_config
        print(f"\nPersona: {persona_config.get('persona_name', args.persona)}")
        print(f"Base model: {persona_config.get('base_model', base_model)}")
    
    print("\n" + "=" * 60)
    print("Ready! Type your messages (or 'quit' to exit)")
    print("=" * 60 + "\n")
    
    # Interactive or single message mode
    if args.message:
        # Single message mode
        print(f"You: {args.message}")
        response = generate_response(
            model,
            tokenizer,
            args.message,
            persona_config,
            max_new_tokens=args.max_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
        )
        print(f"{args.persona.capitalize()}: {response}")
    else:
        # Interactive mode
        while True:
            try:
                message = input("You: ").strip()
                if not message:
                    continue
                if message.lower() in ['quit', 'exit', 'q']:
                    break
                
                response = generate_response(
                    model,
                    tokenizer,
                    message,
                    persona_config,
                    max_new_tokens=args.max_tokens,
                    temperature=args.temperature,
                    top_p=args.top_p,
                )
                print(f"{args.persona.capitalize()}: {response}\n")
            except KeyboardInterrupt:
                print("\nGoodbye!")
                break
            except Exception as e:
                print(f"Error: {e}")
                import traceback
                traceback.print_exc()


if __name__ == "__main__":
    main()

