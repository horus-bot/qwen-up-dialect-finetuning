import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments
)
from datasets import load_dataset
from peft import LoraConfig, get_peft_model
from trl import SFTTrainer

MODEL_NAME = "Qwen/Qwen2-1.5B-Instruct"

TRAIN_PATH = "data/processed/train.json"
VAL_PATH = "data/processed/val.json"


def main():
    print("Loading tokenizer...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, trust_remote_code=True)

    print("Loading model in 4-bit...")
    model = AutoModelForCausalLM.from_pretrained(
        MODEL_NAME,
        load_in_4bit=True,
        device_map="auto",
        trust_remote_code=True
    )

    print("Applying LoRA...")
    lora_config = LoraConfig(
        r=16,
        lora_alpha=32,
        target_modules=["q_proj", "v_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM"
    )

    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print("Loading dataset...")
    dataset = load_dataset("json", data_files={
        "train": TRAIN_PATH,
        "validation": VAL_PATH
    })

    training_args = TrainingArguments(
        output_dir="adapters",
        per_device_train_batch_size=2,
        per_device_eval_batch_size=4,
        gradient_accumulation_steps=2,
        num_train_epochs=3,
        learning_rate=2e-4,
        logging_steps=20,
        evaluation_strategy="steps",
        eval_steps=200,
        save_strategy="epoch",
        fp16=True,
        report_to="none"
    )

    trainer = SFTTrainer(
        model=model,
        train_dataset=dataset["train"],
        eval_dataset=dataset["validation"],
        args=training_args,
        tokenizer=tokenizer,
        dataset_text_field="text"
    )

    print("Starting training...")
    trainer.train()

    print("Saving LoRA adapter...")
    model.save_pretrained("adapters/qwen-up-lora")

    print("Training complete.")


if __name__ == "__main__":
    main()