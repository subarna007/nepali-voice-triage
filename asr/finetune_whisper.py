"""Fine-tune Whisper on FLEURS Nepali (train split, validation for model selection).

Example (one T4 GPU, about 30-40 minutes for whisper-small):
    python -m asr.finetune_whisper --base openai/whisper-small --steps 1500 --out outputs/whisper-small-ne
"""

import argparse
import inspect
import random
from dataclasses import dataclass

import torch

from asr.fleurs import load_split
from asr.text_norm import normalize


class SpeechDataset(torch.utils.data.Dataset):
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


@dataclass
class Collator:
    processor: object
    decoder_start_token_id: int

    def __call__(self, batch):
        feats = self.processor.feature_extractor([b["audio"] for b in batch], sampling_rate=16000,
                                                 return_tensors="pt").input_features
        labels = self.processor.tokenizer([b["text"] for b in batch], padding=True, return_tensors="pt")
        ids = labels["input_ids"].masked_fill(labels["attention_mask"].ne(1), -100)
        if (ids[:, 0] == self.decoder_start_token_id).all():
            ids = ids[:, 1:]  # the model adds the start token itself
        return {"input_features": feats, "labels": ids}


def compat_kwargs(cls, **kwargs):
    """Map argument names that changed across transformers versions."""
    params = inspect.signature(cls.__init__).parameters
    if "eval_strategy" in kwargs and "eval_strategy" not in params:
        kwargs["evaluation_strategy"] = kwargs.pop("eval_strategy")
    if "processing_class" in kwargs and "processing_class" not in params:
        kwargs["tokenizer"] = kwargs.pop("processing_class")
    return kwargs


def main():
    from transformers import (Seq2SeqTrainer, Seq2SeqTrainingArguments,
                              WhisperForConditionalGeneration, WhisperProcessor)
    import jiwer

    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="openai/whisper-small")
    ap.add_argument("--out", default="outputs/whisper-small-ne")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--batch_size", type=int, default=16)
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--cache", default="fleurs_ne")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    processor = WhisperProcessor.from_pretrained(args.base)
    processor.tokenizer.set_prefix_tokens(language="nepali", task="transcribe")
    model = WhisperForConditionalGeneration.from_pretrained(args.base)
    model.generation_config.language = "ne"
    model.generation_config.task = "transcribe"
    model.generation_config.forced_decoder_ids = None
    model.config.forced_decoder_ids = None
    model.config.use_cache = False
    model.config.apply_spec_augment = True
    model.config.mask_time_prob = 0.05

    train = SpeechDataset(load_split("train", args.cache))
    valid = SpeechDataset(load_split("validation", args.cache))
    collator = Collator(processor, model.config.decoder_start_token_id)

    def compute_metrics(pred):
        ids = pred.predictions
        label_ids = pred.label_ids
        label_ids[label_ids == -100] = processor.tokenizer.pad_token_id
        hyps = [normalize(t) for t in processor.batch_decode(ids, skip_special_tokens=True)]
        refs = [normalize(t) for t in processor.batch_decode(label_ids, skip_special_tokens=True)]
        return {"wer": jiwer.wer(refs, hyps), "cer": jiwer.cer(refs, hyps)}

    targs = Seq2SeqTrainingArguments(**compat_kwargs(
        Seq2SeqTrainingArguments,
        output_dir=args.out,
        per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size,
        learning_rate=args.lr,
        warmup_steps=150,
        max_steps=args.steps,
        gradient_checkpointing=True,
        fp16=torch.cuda.is_available(),
        eval_strategy="steps",
        eval_steps=500,
        save_steps=500,
        save_total_limit=2,
        logging_steps=50,
        predict_with_generate=True,
        generation_max_length=225,
        load_best_model_at_end=True,
        metric_for_best_model="wer",
        greater_is_better=False,
        remove_unused_columns=False,
        dataloader_num_workers=2,
        report_to="none",
        seed=args.seed,
    ))
    trainer = Seq2SeqTrainer(**compat_kwargs(
        Seq2SeqTrainer,
        model=model,
        args=targs,
        train_dataset=train,
        eval_dataset=valid,
        data_collator=collator,
        compute_metrics=compute_metrics,
        processing_class=processor.feature_extractor,
    ))
    trainer.train()
    trainer.save_model(args.out)
    processor.save_pretrained(args.out)
    print("best checkpoint:", trainer.state.best_model_checkpoint)
    print("validation:", trainer.evaluate())


if __name__ == "__main__":
    main()
