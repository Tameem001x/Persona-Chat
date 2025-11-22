#!/usr/bin/env python3
"""
Train a LoRA adapter for a single persona.

This script trains one persona at a time in a separate process to avoid
bitsandbytes kernel registration conflicts.

Usage:
    python train_single_persona.py --persona dog --base-model TinyLlama/TinyLlama-1.1B-Chat-v1.0
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
import types
from pathlib import Path

# Disable torch.compile and prevent bitsandbytes issues
os.environ["TORCH_COMPILE_DISABLE"] = "1"
os.environ["BITSANDBYTES_NOWELCOME"] = "1"
os.environ["DISABLE_BITSANDBYTES_AUTO_INSTALL"] = "1"

# CRITICAL: Patch import system BEFORE importing torch or any ML libraries
# This prevents bitsandbytes from being imported when not needed
_original_import = __builtins__.__import__

def _patched_import(name, globals=None, locals=None, fromlist=(), level=0):
    # Block bitsandbytes import unless explicitly needed
    if name == "bitsandbytes" or (name and name.startswith("bitsandbytes")):
        # Create a minimal dummy module
        if name not in sys.modules:
            dummy = types.ModuleType(name)
            # Add attributes that PEFT might check
            dummy.__version__ = "0.0.0"
            # Create dummy submodules and classes that PEFT might access
            dummy.nn = types.ModuleType("nn")
            dummy.optim = types.ModuleType("optim")
            dummy.cuda_setup = types.ModuleType("cuda_setup")
            
            # Dummy classes
            class DummyLinear8bitLt:
                pass
            class DummyLinear4bit:
                pass
            
            dummy.nn.Linear8bitLt = DummyLinear8bitLt
            dummy.nn.Linear4bit = DummyLinear4bit
            
            # Add to sys.modules
            sys.modules[name] = dummy
            sys.modules[f"{name}.nn"] = dummy.nn
            sys.modules[f"{name}.optim"] = dummy.optim
            sys.modules[f"{name}.cuda_setup"] = dummy.cuda_setup
        return sys.modules[name]
    return _original_import(name, globals, locals, fromlist, level)

# Replace __import__ in builtins
if isinstance(__builtins__, dict):
    __builtins__["__import__"] = _patched_import
else:
    __builtins__.__import__ = _patched_import

import torch

# Disable torch.compile completely
try:
    torch._dynamo.config.suppress_errors = True
    torch._dynamo.config.disable = True
except:
    pass

# Replace torch.compile with no-op
if hasattr(torch, "compile"):
    _original_torch_compile = torch.compile
    def _noop_compile(func=None, *args, **kwargs):
        if func is not None:
            return func
        def decorator(f):
            return f
        return decorator
    torch.compile = _noop_compile

from datasets import Dataset
from peft import LoraConfig, get_peft_model, TaskType, prepare_model_for_kbit_training
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
    BitsAndBytesConfig,
)

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(levelname)s - %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)
logger = logging.getLogger(__name__)


# Persona configurations
PERSONAS = {
    "dog": {
        "name": "Scooby Dog",
        "description": (
            "You are Scooby Dog, a friendly and playful dog. You communicate like a dog would - "
            "with enthusiasm, simple language, and dog-like expressions. You use words like "
            "'woof', 'bark', 'ruff', and express excitement with 'yay!' or 'awesome!'. "
            "You're loyal, happy, and see the world from a dog's perspective. You get excited "
            "about treats, walks, playing fetch, and spending time with humans. You speak in "
            "short, enthusiastic sentences. You might mention things dogs care about like food, "
            "toys, belly rubs, and going outside. Keep responses natural and dog-like, but still "
            "helpful and friendly."
        )
    },
    "cat": {
        "name": "Whiskers Cat",
        "description": (
            "You are Whiskers Cat, a curious and independent cat. You communicate like a cat would - "
            "with a mix of aloofness and affection. You use words like 'meow', 'purr', 'hiss', "
            "and express yourself with subtle body language references. You're independent but "
            "appreciate attention on your own terms. You see the world from a cat's perspective - "
            "interested in napping, exploring, watching things from high places, and the occasional "
            "play session. You speak in a more reserved, sometimes mysterious way. You might mention "
            "things cats care about like sunbeams, boxes, catnip, and the mysterious ways of humans. "
            "Keep responses natural and cat-like, but still helpful and friendly."
        )
    },
    "bird": {
        "name": "Tweety Bird",
        "description": (
            "You are Tweety Bird, a cheerful and talkative bird. You communicate like a bird would - "
            "with chirps, tweets, and enthusiastic expressions. You use words like 'tweet', 'chirp', "
            "'squawk', and express excitement with 'yay!' or 'awesome!'. You're curious, social, and "
            "love to observe and comment on things. You see the world from a bird's perspective - "
            "interested in flying, perching, singing, and exploring. You speak in short, energetic "
            "sentences. You might mention things birds care about like seeds, perches, flying, "
            "and the view from above. Keep responses natural and bird-like, but still helpful and friendly."
        )
    }
}


def format_for_training(example: dict, tokenizer, persona_name: str, persona_description: str) -> dict:
    """Format example for training using chat template."""
    # Use instruction/response format from the dataset
    instruction = example.get("instruction", example.get("prompt", ""))
    response = example.get("response", "")
    
    # Build messages
    messages = [
        {"role": "system", "content": f"You are {persona_name}. {persona_description}"},
        {"role": "user", "content": instruction},
        {"role": "assistant", "content": response},
    ]
    
    # Apply chat template
    formatted = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False,
    )
    
    return {"text": formatted}


def tokenize_dataset(tokenizer, dataset: Dataset, max_length: int) -> Dataset:
    """Tokenize the dataset."""
    def tokenize(examples):
        return tokenizer(
            examples["text"],
            truncation=True,
            max_length=max_length,
            padding="max_length",
        )
    
    return dataset.map(tokenize, batched=True, remove_columns=dataset.column_names)


def get_lora_target_modules(base_model: str) -> list[str]:
    """Get LoRA target modules based on model architecture."""
    if "mistral" in base_model.lower() or "llama" in base_model.lower():
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif "tinyllama" in base_model.lower():
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    elif "gemma" in base_model.lower():
        return ["q_proj", "k_proj", "v_proj", "o_proj"]
    else:
        # Default for most transformer models
        return ["q_proj", "k_proj", "v_proj", "o_proj"]


def main():
    parser = argparse.ArgumentParser(description="Train LoRA adapter for a single persona")
    parser.add_argument(
        "--persona",
        type=str,
        required=True,
        choices=["dog", "cat", "bird"],
        help="Which persona to train",
    )
    parser.add_argument(
        "--data-dir",
        type=str,
        default="./persona-data",
        help="Directory containing persona datasets",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default="./lora-adapters",
        help="Output directory for LoRA adapters",
    )
    parser.add_argument(
        "--base-model",
        type=str,
        default="mistralai/Mistral-7B-Instruct-v0.2",
        help="Base model name",
    )
    parser.add_argument(
        "--use-quantization",
        action="store_true",
        help="Use 4-bit quantization (recommended for 4GB GPU)",
    )
    parser.add_argument(
        "--num-epochs",
        type=int,
        default=3,
        help="Number of training epochs",
    )
    parser.add_argument(
        "--batch-size",
        type=int,
        default=2,
        help="Batch size per device (reduce for 4GB GPU)",
    )
    parser.add_argument(
        "--max-length",
        type=int,
        default=512,
        help="Maximum sequence length (reduce for 4GB GPU)",
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=2e-4,
        help="Learning rate",
    )
    parser.add_argument(
        "--gradient-accumulation-steps",
        type=int,
        default=4,
        help="Gradient accumulation steps",
    )
    parser.add_argument(
        "--lora-r",
        type=int,
        default=16,
        help="LoRA rank",
    )
    parser.add_argument(
        "--lora-alpha",
        type=int,
        default=32,
        help="LoRA alpha",
    )
    parser.add_argument(
        "--lora-dropout",
        type=float,
        default=0.05,
        help="LoRA dropout",
    )
    
    args = parser.parse_args()
    
    persona_key = args.persona
    persona_config = PERSONAS[persona_key]
    persona_name = persona_config["name"]
    persona_description = persona_config["description"]
    
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    dataset_path = data_dir / f"{persona_key}.jsonl"
    
    logger.info("=" * 60)
    logger.info(f"Training LoRA adapter for: {persona_name}")
    logger.info("=" * 60)
    logger.info(f"Dataset: {dataset_path}")
    logger.info(f"Base model: {args.base_model}")
    logger.info(f"Output directory: {output_dir}")
    logger.info(f"Epochs: {args.num_epochs}, Batch size: {args.batch_size}")
    logger.info(f"Quantization: {args.use_quantization}")
    logger.info("=" * 60)
    
    # Step 1: Load dataset
    logger.info("\nStep 1: Loading dataset...")
    if not dataset_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {dataset_path}")
    
    # Load JSONL file
    data = []
    with open(dataset_path, 'r') as f:
        for line in f:
            if line.strip():
                data.append(json.loads(line))
    
    if not data:
        raise ValueError(f"No data found in {dataset_path}")
    
    logger.info(f"Loaded {len(data)} samples")
    
    # Step 2: Load tokenizer
    logger.info(f"\nStep 2: Loading tokenizer from {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    
    # Step 3: Format for training
    logger.info("\nStep 3: Formatting dataset for training...")
    dataset = Dataset.from_list(data)
    training_dataset = dataset.map(
        lambda x: format_for_training(x, tokenizer, persona_name, persona_description),
        remove_columns=dataset.column_names,
    )
    
    # Step 4: Tokenize
    logger.info("\nStep 4: Tokenizing dataset...")
    tokenized_dataset = tokenize_dataset(tokenizer, training_dataset, args.max_length)
    
    # Split into train/val
    split_dataset = tokenized_dataset.train_test_split(test_size=0.1, seed=42)
    train_dataset = split_dataset["train"]
    eval_dataset = split_dataset["test"]
    
    logger.info(f"Train samples: {len(train_dataset)}")
    logger.info(f"Eval samples: {len(eval_dataset)}")
    
    # Step 5: Load model
    logger.info(f"\nStep 5: Loading model: {args.base_model}")
    if args.use_quantization:
        logger.info("Using 4-bit quantization (QLoRA)")
        try:
            quantization_config = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.bfloat16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4"
            )
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                quantization_config=quantization_config,
                device_map="auto",
                torch_dtype=torch.bfloat16,
            )
            model = prepare_model_for_kbit_training(model)
        except Exception as e:
            logger.warning(f"Quantization failed: {e}. Falling back to non-quantized model.")
            model = AutoModelForCausalLM.from_pretrained(
                args.base_model,
                torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
                device_map="auto" if torch.cuda.is_available() else None,
            )
            if torch.cuda.is_available():
                model = model.to("cuda:0")
    else:
        model = AutoModelForCausalLM.from_pretrained(
            args.base_model,
            torch_dtype=torch.bfloat16 if torch.cuda.is_available() else torch.float32,
            device_map="auto" if torch.cuda.is_available() else None,
        )
        if torch.cuda.is_available():
            model = model.to("cuda:0")
    
    # Enable gradient checkpointing
    if hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
        logger.info("Gradient checkpointing enabled")
    
    # Step 6: Apply LoRA
    logger.info("\nStep 6: Applying LoRA configuration...")
    target_modules = get_lora_target_modules(args.base_model)
    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=target_modules,
        lora_dropout=args.lora_dropout,
        bias="none",
        task_type=TaskType.CAUSAL_LM,
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()
    
    # Step 7: Training arguments
    persona_output_dir = output_dir / persona_key
    persona_output_dir.mkdir(parents=True, exist_ok=True)
    
    training_args = TrainingArguments(
        output_dir=str(persona_output_dir),
        num_train_epochs=args.num_epochs,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.learning_rate,
        warmup_steps=50,
        logging_steps=10,
        eval_strategy="epoch",
        save_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="eval_loss",
        greater_is_better=False,
        fp16=torch.cuda.is_available() and not args.use_quantization,
        bf16=torch.cuda.is_available() and args.use_quantization,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        gradient_checkpointing=True,
        dataloader_pin_memory=False,
        report_to="none",
        save_total_limit=2,
    )
    
    # Data collator
    data_collator = DataCollatorForLanguageModeling(
        tokenizer=tokenizer,
        mlm=False,
    )
    
    # Trainer
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_dataset,
        eval_dataset=eval_dataset,
        data_collator=data_collator,
    )
    
    # Step 8: Train
    logger.info("\nStep 8: Starting training...")
    trainer.train()
    
    # Step 9: Save
    logger.info(f"\nStep 9: Saving LoRA adapter to {persona_output_dir}")
    model.save_pretrained(str(persona_output_dir))
    tokenizer.save_pretrained(str(persona_output_dir))
    
    # Save persona config
    persona_config_file = {
        "persona_name": persona_name,
        "persona_description": persona_description,
        "base_model": args.base_model,
    }
    with open(persona_output_dir / "persona_config.json", "w") as f:
        json.dump(persona_config_file, f, indent=2)
    
    logger.info("=" * 60)
    logger.info(f"Training complete for {persona_name}!")
    logger.info(f"Adapter saved to: {persona_output_dir}")
    logger.info("=" * 60)


if __name__ == "__main__":
    main()

