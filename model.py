"""
Medical Text Simplification with T5 + QLoRA + Semi-Supervised Learning
Dataset: cbasu/Med-EASi
"""

# ── Imports ────────────────────────────────────────────────────────────────
import os
import gc
import numpy as np
import torch
import evaluate
from datasets import load_dataset, Dataset, concatenate_datasets
from transformers import (
    T5ForConditionalGeneration,
    T5Tokenizer,
    Seq2SeqTrainingArguments,
    Seq2SeqTrainer,
    BitsAndBytesConfig,
)
from peft import get_peft_model, LoraConfig, TaskType, prepare_model_for_kbit_training


# ── Config ─────────────────────────────────────────────────────────────────
SCRIPT_DIR               = os.path.dirname(os.path.abspath(__file__))
OUTPUT_BASE              = os.path.join(SCRIPT_DIR, "med-easi-ssl")

MAX_INPUT_LEN            = 128
MAX_TARGET_LEN           = 128
LABELLED_RATIO           = 0.2
CONFIDENCE_THRESHOLD     = 0.75
SEMI_SUPERVISED_ITERATIONS = 3


# ── Utilities ──────────────────────────────────────────────────────────────
def free_memory():
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.synchronize()


# ── Model & tokeniser setup ────────────────────────────────────────────────
bnb_config = BitsAndBytesConfig(
    load_in_4bit=True,
    bnb_4bit_quant_type="nf4",
    bnb_4bit_compute_dtype=torch.bfloat16,
    bnb_4bit_use_double_quant=True,
)

# T5-base (250M params) fits comfortably in T4 VRAM with QLoRA (~1.2 GB)
model = T5ForConditionalGeneration.from_pretrained(
    "t5-base",
    quantization_config=bnb_config,
    device_map="auto",
)
model = prepare_model_for_kbit_training(model)
tokenizer = T5Tokenizer.from_pretrained("t5-base")

lora_config = LoraConfig(
    task_type=TaskType.SEQ_2_SEQ_LM,
    r=32,
    lora_alpha=64,
    lora_dropout=0.05,
    bias="none",
    target_modules=["q", "k", "v", "o", "wi_0", "wi_1", "wo"],
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

print(f"\nVRAM after model load: {torch.cuda.memory_allocated() / 1e9:.1f} GB used")


# ── Dataset ────────────────────────────────────────────────────────────────
dataset = load_dataset("cbasu/Med-EASi")


def preprocess(examples):
    inputs  = ["simplify: " + text for text in examples["Expert"]]
    targets = examples["Simple"]

    tokenized = tokenizer(
        inputs,
        text_target=targets,
        max_length=MAX_INPUT_LEN,
        max_target_length=MAX_TARGET_LEN,
        truncation=True,
        padding="max_length",
    )
    tokenized["labels"] = [
        [(t if t != tokenizer.pad_token_id else -100) for t in label]
        for label in tokenized["labels"]
    ]
    return tokenized


def preprocess_unlabelled(examples):
    inputs = ["simplify: " + text for text in examples["Expert"]]
    return tokenizer(
        inputs,
        max_length=MAX_INPUT_LEN,
        truncation=True,
        padding="max_length",
        return_tensors=None,
    )


# ── Semi-supervised data split ─────────────────────────────────────────────
train_data = dataset["train"].shuffle(seed=42)
n_labelled = int(len(train_data) * LABELLED_RATIO)

labelled_dataset   = train_data.select(range(n_labelled))
unlabelled_dataset = train_data.select(range(n_labelled, len(train_data)))

tokenized_labelled   = labelled_dataset.map(preprocess, batched=True,
                           remove_columns=labelled_dataset.column_names)
tokenized_val        = dataset["validation"].map(preprocess, batched=True,
                           remove_columns=dataset["validation"].column_names)
tokenized_test       = dataset["test"].map(preprocess, batched=True,
                           remove_columns=dataset["test"].column_names)
tokenized_unlabelled = unlabelled_dataset.map(preprocess_unlabelled, batched=True,
                           remove_columns=unlabelled_dataset.column_names)

print(f"Labelled:   {len(tokenized_labelled)}")
print(f"Unlabelled: {len(tokenized_unlabelled)}")
print(f"Validation: {len(tokenized_val)}")


# ── Metrics ────────────────────────────────────────────────────────────────
rouge = evaluate.load("rouge")


def compute_metrics(eval_pred):
    predictions, labels = eval_pred

    predictions = np.array(predictions, dtype=np.int32)
    labels      = np.array(labels,      dtype=np.int32)

    predictions = np.clip(predictions, 0, tokenizer.vocab_size - 1)

    decoded_preds  = tokenizer.batch_decode(predictions, skip_special_tokens=True)

    labels         = np.where(labels != -100, labels, tokenizer.pad_token_id)
    labels         = np.clip(labels, 0, tokenizer.vocab_size - 1)
    decoded_labels = tokenizer.batch_decode(labels, skip_special_tokens=True)

    decoded_preds  = [p.strip() for p in decoded_preds]
    decoded_labels = [l.strip() for l in decoded_labels]

    result = rouge.compute(
        predictions=decoded_preds,
        references=decoded_labels,
        use_stemmer=True,
    )
    return {k: round(v, 4) for k, v in result.items()}


# ── Training function ──────────────────────────────────────────────────────
def train_model(model, train_dataset, val_dataset, output_dir, num_epochs=3):
    args = Seq2SeqTrainingArguments(
        output_dir=output_dir,
        num_train_epochs=num_epochs,
        bf16=True,
        per_device_train_batch_size=2,
        per_device_eval_batch_size=2,
        gradient_accumulation_steps=16,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        learning_rate=3e-4,
        lr_scheduler_type="cosine",
        warmup_ratio=0.06,
        dataloader_num_workers=0,
        dataloader_pin_memory=False,
        save_strategy="epoch",
        eval_strategy="epoch",
        load_best_model_at_end=True,
        metric_for_best_model="rouge2",
        predict_with_generate=True,
        generation_max_length=128,
        generation_num_beams=2,
        generation_config=model.generation_config,
        report_to="none",
    )

    model.generation_config.max_new_tokens      = 128
    model.generation_config.forced_eos_token_id = tokenizer.eos_token_id
    model.generation_config.pad_token_id        = tokenizer.pad_token_id

    trainer = Seq2SeqTrainer(
        model=model,
        args=args,
        train_dataset=train_dataset,
        eval_dataset=val_dataset,
        processing_class=tokenizer,
        compute_metrics=compute_metrics,
    )

    free_memory()
    trainer.train()
    free_memory()
    return trainer


# ── Confidence scoring + pseudo-label generation ───────────────────────────
def compute_sequence_confidence(model, input_ids, attention_mask, generated_ids):
    with torch.no_grad():
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            labels=generated_ids,
        )
        confidence = np.exp(-outputs.loss.item())
    return confidence


def generate_pseudo_labels(model, unlabelled, confidence_threshold, batch_size=4):
    model.eval()
    accepted_input_ids, accepted_label_ids, accepted_attn_masks = [], [], []
    n_accepted = n_rejected = 0

    for i in range(0, len(unlabelled), batch_size):
        batch          = unlabelled[i : i + batch_size]
        input_ids      = torch.tensor(batch["input_ids"]).to("cuda")
        attention_mask = torch.tensor(batch["attention_mask"]).to("cuda")

        with torch.no_grad():
            generated = model.generate(
                input_ids=input_ids,
                attention_mask=attention_mask,
                max_length=MAX_TARGET_LEN,
                num_beams=2,
                early_stopping=True,
                no_repeat_ngram_size=3,
            )

        for j in range(len(input_ids)):
            single_input = input_ids[j].unsqueeze(0)
            single_mask  = attention_mask[j].unsqueeze(0)
            single_gen   = generated[j].unsqueeze(0)

            if single_gen.shape[1] < MAX_TARGET_LEN:
                pad = torch.full(
                    (1, MAX_TARGET_LEN - single_gen.shape[1]),
                    tokenizer.pad_token_id, device="cuda"
                )
                single_gen = torch.cat([single_gen, pad], dim=1)
            else:
                single_gen = single_gen[:, :MAX_TARGET_LEN]

            confidence = compute_sequence_confidence(
                model, single_input, single_mask, single_gen
            )

            if confidence >= confidence_threshold:
                label = single_gen[0].cpu().tolist()
                label = [(t if t != tokenizer.pad_token_id else -100) for t in label]
                accepted_input_ids.append(batch["input_ids"][j])
                accepted_attn_masks.append(batch["attention_mask"][j])
                accepted_label_ids.append(label)
                n_accepted += 1
            else:
                n_rejected += 1

        free_memory()

    print(f"  Accepted: {n_accepted} | Rejected: {n_rejected}")
    if n_accepted == 0:
        return None

    return Dataset.from_dict({
        "input_ids":      accepted_input_ids,
        "attention_mask": accepted_attn_masks,
        "labels":         accepted_label_ids,
    })


# ── Semi-supervised training loop ──────────────────────────────────────────
print("=== Phase 1: Labelled data only ===")
trainer = train_model(model, tokenized_labelled, tokenized_val,
                      os.path.join(OUTPUT_BASE, "phase-1"), num_epochs=3)

current_labelled     = tokenized_labelled
confidence_threshold = CONFIDENCE_THRESHOLD

for iteration in range(1, SEMI_SUPERVISED_ITERATIONS + 1):
    print(f"\n=== Semi-supervised iteration {iteration}/{SEMI_SUPERVISED_ITERATIONS} ===")
    free_memory()

    pseudo_dataset = generate_pseudo_labels(
        model=model,
        unlabelled=tokenized_unlabelled,
        confidence_threshold=confidence_threshold,
        batch_size=4,
    )

    if pseudo_dataset is None:
        print("No pseudo-labels met threshold. Stopping.")
        break

    free_memory()

    combined = concatenate_datasets([current_labelled, pseudo_dataset])
    print(f"  Combined size: {len(combined)}")

    trainer = train_model(model, combined, tokenized_val,
                          os.path.join(OUTPUT_BASE, f"iteration-{iteration}"),
                          num_epochs=2)

    confidence_threshold = min(confidence_threshold + 0.05, 0.95)
    current_labelled     = combined
    print(f"  Threshold raised to {confidence_threshold:.2f}")
    free_memory()


# ── Final test evaluation ──────────────────────────────────────────────────
print("=== Final test evaluation ===")
bert_score_metric = evaluate.load("bertscore")

test_inputs = dataset["test"]["Expert"]
test_refs   = dataset["test"]["Simple"]

model.eval()
all_preds = []

for i in range(0, len(test_inputs), 4):
    batch_texts = ["simplify: " + t for t in test_inputs[i:i+4]]
    inputs = tokenizer(batch_texts, return_tensors="pt", max_length=128,
                       truncation=True, padding=True).to("cuda")
    with torch.no_grad():
        out = model.generate(**inputs, max_length=128, num_beams=2,
                             no_repeat_ngram_size=3)
    all_preds.extend(tokenizer.batch_decode(out, skip_special_tokens=True))
    free_memory()

rouge_result = rouge.compute(predictions=all_preds, references=test_refs,
                              use_stemmer=True)
bert_result  = bert_score_metric.compute(predictions=all_preds,
               references=test_refs, lang="en",
               model_type="distilbert-base-uncased")

print("\nROUGE scores:")
for k, v in rouge_result.items():
    print(f"  {k}: {round(v, 4)}")
print(f"\nBERTScore F1: {round(np.mean(bert_result['f1']), 4)}")


# ── Merge adapters and save ────────────────────────────────────────────────
final_dir = os.path.join(OUTPUT_BASE, "final")
free_memory()
model = model.merge_and_unload()
model.save_pretrained(final_dir)
tokenizer.save_pretrained(final_dir)
print(f"Model saved to: {final_dir}")
