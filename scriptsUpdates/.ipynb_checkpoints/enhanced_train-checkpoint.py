import os
# Reduce fragmentation before importing torch
os.environ["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"

import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from torch.amp import autocast, GradScaler

from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import StratifiedKFold

from transformers import get_linear_schedule_with_warmup, get_cosine_schedule_with_warmup

import enhanced_config as config
from enhanced_dataset import EnhancedDementiaDataset, get_processors
from enhanced_model import EnhancedFFGModel

def set_seeds(seed: int):
    import random
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class EnhancedDataCollator:
    """Prepares batches, including center-crop and optional time masking on waveform."""
    def __init__(self, acoustic_processor, linguistic_tokenizer, train_mode: bool):
        self.acoustic_processor = acoustic_processor
        self.linguistic_tokenizer = linguistic_tokenizer
        self.train_mode = train_mode
        self.max_len = int(config.SAMPLE_RATE * config.MAX_AUDIO_SECONDS)

    def _center_crop(self, arr: np.ndarray):
        if len(arr) <= self.max_len:
            return arr
        start = (len(arr) - self.max_len) // 2
        return arr[start:start + self.max_len]

    def _time_mask(self, arr: np.ndarray):
        # Simple time dropout masks; SpecAugment-like for raw waveform
        x = arr.copy()
        if not (self.train_mode and config.USE_SPECAUGMENT):
            return x
        L = len(x)
        mask_len = max(1, int(L * config.TIME_MASK_RATIO))
        for _ in range(config.N_TIME_MASKS):
            if L <= mask_len:
                break
            s = np.random.randint(0, L - mask_len)
            x[s:s + mask_len] = 0.0
        return x

    def __call__(self, features):
        raw_audio = [self._time_mask(self._center_crop(f["raw_audio"])) for f in features]
        texts = [f["transcription"] for f in features]
        prosodic_features = [f["prosodic_features"] for f in features]
        paralinguistic_features = [f["paralinguistic_features"] for f in features]
        labels = [f["label"] for f in features]

        acoustic_batch = self.acoustic_processor(
            raw_audio, sampling_rate=config.SAMPLE_RATE, padding=True, return_tensors="pt"
        )
        linguistic_batch = self.linguistic_tokenizer(
            texts, padding=True, truncation=True, max_length=128, return_tensors="pt"
        )
        prosodic_batch = torch.tensor(np.stack(prosodic_features), dtype=torch.float32)
        paralinguistic_batch = torch.tensor(np.stack(paralinguistic_features), dtype=torch.float32)
        labels_batch = torch.tensor(labels, dtype=torch.long)

        return {
            "acoustic_input_values": acoustic_batch.input_values,
            "linguistic_input_ids": linguistic_batch.input_ids,
            "linguistic_attention_mask": linguistic_batch.attention_mask,
            "prosodic_features": prosodic_batch,
            "paralinguistic_features": paralinguistic_batch,
            "label": labels_batch,
        }

def train_one_epoch(model, dataloader, optimizer, scheduler, criterion, device, scaler):
    model.train()
    total_loss, all_preds, all_labels = 0.0, [], []
    accum_steps = config.GRADIENT_ACCUMULATION_STEPS
    optimizer.zero_grad(set_to_none=True)

    for batch_idx, batch in enumerate(tqdm(dataloader, desc="Training")):
        acoustic_input = batch["acoustic_input_values"].to(device)
        linguistic_ids = batch["linguistic_input_ids"].to(device)
        linguistic_mask = batch["linguistic_attention_mask"].to(device)
        prosodic_features = batch["prosodic_features"].to(device)
        paralinguistic_features = batch["paralinguistic_features"].to(device)
        labels = batch["label"].to(device)

        with torch.amp.autocast('cuda', enabled=(device.type == "cuda")):
            logits = model(acoustic_input, linguistic_ids, linguistic_mask, prosodic_features, paralinguistic_features)
            loss = criterion(logits, labels) / accum_steps

        prev_scale = scaler.get_scale()
        scaler.scale(loss).backward()

        step_now = ((batch_idx + 1) % accum_steps == 0) or (batch_idx + 1 == len(dataloader))
        if step_now:
            scaler.unscale_(optimizer)
            nn.utils.clip_grad_norm_(model.parameters(), config.GRAD_CLIP_NORM)
            scaler.step(optimizer)
            scaler.update()
            if scheduler is not None and scaler.get_scale() >= prev_scale:
                scheduler.step()
            optimizer.zero_grad(set_to_none=True)

        # Bookkeeping
        total_loss += float(loss.item()) * accum_steps
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

        if device.type == "cuda" and (batch_idx % 10 == 0):
            torch.cuda.empty_cache()

    avg_loss = total_loss / max(1, len(dataloader))
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    return avg_loss, acc, f1

@torch.no_grad()
def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss, all_preds, all_labels = 0.0, [], []
    for batch in tqdm(dataloader, desc="Evaluating"):
        acoustic_input = batch["acoustic_input_values"].to(device)
        linguistic_ids = batch["linguistic_input_ids"].to(device)
        linguistic_mask = batch["linguistic_attention_mask"].to(device)
        prosodic_features = batch["prosodic_features"].to(device)
        paralinguistic_features = batch["paralinguistic_features"].to(device)
        labels = batch["label"].to(device)

        logits = model(acoustic_input, linguistic_ids, linguistic_mask, prosodic_features, paralinguistic_features)
        loss = criterion(logits, labels)
        total_loss += float(loss.item())
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.detach().cpu().numpy().tolist())
        all_labels.extend(labels.detach().cpu().numpy().tolist())

    avg_loss = total_loss / max(1, len(dataloader))
    acc = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    return avg_loss, acc, f1, all_preds, all_labels

def build_loaders(dataset, indices, batch_size, collator, shuffle):
    subset = Subset(dataset, indices)
    return DataLoader(subset,
                      batch_size=batch_size,
                      shuffle=shuffle,
                      collate_fn=collator,
                      num_workers=2,
                      pin_memory=(config.DEVICE == "cuda"),
                      drop_last=False)

def train_fold(fold, train_idx, val_idx, test_idx, dataset, acoustic_processor, linguistic_tokenizer, device):
    print(f"\n==================== FOLD {fold+1}/10 ====================")

    train_ds = Subset(EnhancedDementiaDataset(config.OUTPUT_CSV_PATH, augment=True), train_idx)
    val_ds   = Subset(EnhancedDementiaDataset(config.OUTPUT_CSV_PATH, augment=False), val_idx)
    test_ds  = Subset(EnhancedDementiaDataset(config.OUTPUT_CSV_PATH, augment=False), test_idx)

    train_coll = EnhancedDataCollator(acoustic_processor, linguistic_tokenizer, train_mode=True)
    eval_coll  = EnhancedDataCollator(acoustic_processor, linguistic_tokenizer, train_mode=False)

    train_loader = DataLoader(train_ds, batch_size=config.BATCH_SIZE, shuffle=True,
                              collate_fn=train_coll, num_workers=2, pin_memory=(device.type=="cuda"))
    val_loader   = DataLoader(val_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                              collate_fn=eval_coll, num_workers=2, pin_memory=(device.type=="cuda"))
    test_loader  = DataLoader(test_ds, batch_size=config.BATCH_SIZE, shuffle=False,
                              collate_fn=eval_coll, num_workers=2, pin_memory=(device.type=="cuda"))

    model = EnhancedFFGModel().to(device)
    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE, weight_decay=config.WEIGHT_DECAY)
    criterion = nn.CrossEntropyLoss()
    scaler = GradScaler('cuda', enabled=(device.type == "cuda"))

    steps_per_epoch = int(np.ceil(len(train_loader)))
    total_steps = (steps_per_epoch * config.EPOCHS) // config.GRADIENT_ACCUMULATION_STEPS
    warmup_steps = int(total_steps * config.WARMUP_RATIO)
    if config.USE_COSINE_SCHEDULE:
        scheduler = get_cosine_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                    num_training_steps=total_steps,
                                                    num_cycles=0.5)
    else:
        scheduler = get_linear_schedule_with_warmup(optimizer, num_warmup_steps=warmup_steps,
                                                    num_training_steps=total_steps)

    best_val_f1 = -1.0
    best_state = model.state_dict().copy()
    patience_counter = 0

    for epoch in range(config.EPOCHS):
        print(f"\n--- Fold {fold+1} | Epoch {epoch+1}/{config.EPOCHS} ---")

        # Progressive fine-tuning
        if (epoch + 1) == config.FINE_TUNE_START_EPOCH:
            model.enable_fine_tuning()

        tr_loss, tr_acc, tr_f1 = train_one_epoch(model, train_loader, optimizer, scheduler, criterion, device, scaler)
        print(f"Train: loss={tr_loss:.4f} acc={tr_acc:.4f} f1={tr_f1:.4f}")

        va_loss, va_acc, va_f1, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"Valid: loss={va_loss:.4f} acc={va_acc:.4f} f1={va_f1:.4f}")

        if va_f1 > best_val_f1 + 1e-4:
            best_val_f1 = va_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_counter = 0
            print(f"New best val F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            print(f"No improvement for {patience_counter} epoch(s).")
            if patience_counter >= config.PATIENCE:
                print("Early stopping triggered.")
                break

    model.load_state_dict(best_state)
    te_loss, te_acc, te_f1, te_preds, te_labels = evaluate(model, test_loader, criterion, device)
    print(f"\nFold {fold+1} Test: loss={te_loss:.4f} acc={te_acc:.4f} f1={te_f1:.4f}")
    print(f"\nClassification Report:\n{classification_report(te_labels, te_preds)}")

    os.makedirs(config.MODELS_DIR, exist_ok=True)
    torch.save(best_state, os.path.join(config.MODELS_DIR, f"fold_{fold+1}_best_model.pth"))
    if device.type == "cuda":
        torch.cuda.empty_cache()

    return {
        "fold": fold + 1,
        "test_accuracy": te_acc,
        "test_f1": te_f1,
        "test_loss": te_loss,
        "best_val_f1": best_val_f1,
        "confusion_matrix": confusion_matrix(te_labels, te_preds).tolist(),
    }

def main():
    set_seeds(config.RANDOM_SEED)
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")

    if not os.path.exists(config.OUTPUT_CSV_PATH):
        print("Metadata not found. Run enhanced_preprocess.py first.")
        return

    acoustic_processor, linguistic_tokenizer = get_processors()
    base_dataset = EnhancedDementiaDataset(config.OUTPUT_CSV_PATH, augment=False)

    labels = pd.read_csv(config.OUTPUT_CSV_PATH)["label"].values
    indices = np.arange(len(base_dataset))
    skf = StratifiedKFold(n_splits=config.K_FOLDS, shuffle=True, random_state=config.RANDOM_SEED)

    results = []
    for fold, (trainval_idx, test_idx) in enumerate(skf.split(indices, labels)):
        tv_labels = labels[trainval_idx]
        tv_idx = indices[trainval_idx]
        inner_skf = StratifiedKFold(n_splits=9, shuffle=True, random_state=config.RANDOM_SEED + fold)
        inner_splits = list(inner_skf.split(tv_idx, tv_labels))
        inner_train_idx_raw, inner_val_idx_raw = inner_splits[0]
        train_idx = tv_idx[inner_train_idx_raw]
        val_idx = tv_idx[inner_val_idx_raw]

        fold_result = train_fold(fold, train_idx, val_idx, indices[test_idx],
                                 base_dataset, acoustic_processor, linguistic_tokenizer, device)
        results.append(fold_result)

    os.makedirs(config.RESULTS_DIR, exist_ok=True)
    pd.DataFrame(results).to_csv(os.path.join(config.RESULTS_DIR, "10fold_results.csv"), index=False)
    print("\nSaved results to results/10fold_results.csv")

if __name__ == "__main__":
    main()

