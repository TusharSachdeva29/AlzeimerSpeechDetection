# Enhanced train.py with 10-fold cross-validation

import os
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Subset
from torch.optim import AdamW
from sklearn.metrics import accuracy_score, f1_score, classification_report, confusion_matrix
from sklearn.model_selection import KFold
from tqdm import tqdm
import pandas as pd
import numpy as np
import config
from enhanced_dataset import EnhancedDementiaDataset, get_processors
from enhanced_model import EnhancedFFGModel

class EnhancedDataCollator:
    def __init__(self, acoustic_processor, linguistic_tokenizer):
        self.acoustic_processor = acoustic_processor
        self.linguistic_tokenizer = linguistic_tokenizer
        
    def __call__(self, features):
        raw_audio = [f["raw_audio"] for f in features]
        texts = [f["transcription"] for f in features]
        prosodic_features = [f["prosodic_features"] for f in features]
        paralinguistic_features = [f["paralinguistic_features"] for f in features]
        labels = [f["label"] for f in features]
        
        # Process acoustic input
        acoustic_batch = self.acoustic_processor(
            raw_audio,
            sampling_rate=config.SAMPLE_RATE,
            padding=True,
            return_tensors="pt"
        )
        
        # Process linguistic input
        linguistic_batch = self.linguistic_tokenizer(
            texts,
            padding=True,
            truncation=True,
            max_length=128,
            return_tensors="pt"
        )
        
        # Stack feature vectors
        prosodic_batch = torch.stack([torch.from_numpy(f) for f in prosodic_features])
        paralinguistic_batch = torch.stack([torch.from_numpy(f) for f in paralinguistic_features])
        labels_batch = torch.tensor(labels, dtype=torch.long)
        
        return {
            "acoustic_input_values": acoustic_batch.input_values,
            "linguistic_input_ids": linguistic_batch.input_ids,
            "linguistic_attention_mask": linguistic_batch.attention_mask,
            "prosodic_features": prosodic_batch,
            "paralinguistic_features": paralinguistic_batch,
            "label": labels_batch
        }

def train_one_epoch(model, dataloader, optimizer, criterion, device):
    model.train()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    for batch in tqdm(dataloader, desc="Training"):
        # Move inputs to device
        acoustic_input = batch['acoustic_input_values'].to(device)
        linguistic_ids = batch['linguistic_input_ids'].to(device)
        linguistic_mask = batch['linguistic_attention_mask'].to(device)
        prosodic_features = batch['prosodic_features'].to(device)
        paralinguistic_features = batch['paralinguistic_features'].to(device)
        labels = batch['label'].to(device)
        
        optimizer.zero_grad()
        
        # Forward pass with enhanced features
        logits = model(acoustic_input, linguistic_ids, linguistic_mask, 
                      prosodic_features, paralinguistic_features)
        
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()
        
        total_loss += loss.item()
        preds = torch.argmax(logits, dim=1)
        all_preds.extend(preds.cpu().numpy())
        all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    return avg_loss, accuracy, f1

def evaluate(model, dataloader, criterion, device):
    model.eval()
    total_loss = 0
    all_preds = []
    all_labels = []
    
    with torch.no_grad():
        for batch in tqdm(dataloader, desc="Evaluating"):
            acoustic_input = batch['acoustic_input_values'].to(device)
            linguistic_ids = batch['linguistic_input_ids'].to(device)
            linguistic_mask = batch['linguistic_attention_mask'].to(device)
            prosodic_features = batch['prosodic_features'].to(device)
            paralinguistic_features = batch['paralinguistic_features'].to(device)
            labels = batch['label'].to(device)
            
            logits = model(acoustic_input, linguistic_ids, linguistic_mask,
                          prosodic_features, paralinguistic_features)
            
            loss = criterion(logits, labels)
            total_loss += loss.item()
            
            preds = torch.argmax(logits, dim=1)
            all_preds.extend(preds.cpu().numpy())
            all_labels.extend(labels.cpu().numpy())
    
    avg_loss = total_loss / len(dataloader)
    accuracy = accuracy_score(all_labels, all_preds)
    f1 = f1_score(all_labels, all_preds)
    
    return avg_loss, accuracy, f1, all_preds, all_labels

def train_fold(fold, train_indices, val_indices, test_indices, full_dataset, 
               acoustic_processor, linguistic_tokenizer, device):
    """Train a single fold of the 10-fold cross-validation"""
    
    print(f"\n{'='*20} FOLD {fold+1}/10 {'='*20}")
    print(f"Train size: {len(train_indices)}, Val size: {len(val_indices)}, Test size: {len(test_indices)}")
    
    # Create datasets for this fold
    train_dataset = Subset(full_dataset, train_indices)
    val_dataset = Subset(full_dataset, val_indices) 
    test_dataset = Subset(full_dataset, test_indices)
    
    # Create data loaders
    data_collator = EnhancedDataCollator(acoustic_processor, linguistic_tokenizer)
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE, 
                             shuffle=True, collate_fn=data_collator)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE, 
                           shuffle=False, collate_fn=data_collator)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE, 
                            shuffle=False, collate_fn=data_collator)
    
    # Initialize model and training components
    model = EnhancedFFGModel().to(device)
    optimizer = AdamW(model.parameters(), lr=config.LEARNING_RATE)
    criterion = nn.CrossEntropyLoss()
    
    best_val_f1 = 0
    best_model_state = None
    patience = 5
    patience_counter = 0
    
    # Training loop
    for epoch in range(config.EPOCHS):
        print(f"\n--- Fold {fold+1}, Epoch {epoch+1}/{config.EPOCHS} ---")
        
        train_loss, train_acc, train_f1 = train_one_epoch(model, train_loader, optimizer, criterion, device)
        print(f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.4f} | Train F1: {train_f1:.4f}")
        
        val_loss, val_acc, val_f1, _, _ = evaluate(model, val_loader, criterion, device)
        print(f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.4f} | Val F1: {val_f1:.4f}")
        
        # Early stopping and model saving
        if val_f1 > best_val_f1:
            best_val_f1 = val_f1
            best_model_state = model.state_dict().copy()
            patience_counter = 0
            print(f"New best validation F1: {best_val_f1:.4f}")
        else:
            patience_counter += 1
            if patience_counter >= patience:
                print(f"Early stopping at epoch {epoch+1}")
                break
    
    # Load best model and evaluate on test set
    model.load_state_dict(best_model_state)
    test_loss, test_acc, test_f1, test_preds, test_labels = evaluate(model, test_loader, criterion, device)
    
    print(f"\nFold {fold+1} Results:")
    print(f"Test Loss: {test_loss:.4f} | Test Acc: {test_acc:.4f} | Test F1: {test_f1:.4f}")
    print(f"Classification Report:\\n{classification_report(test_labels, test_preds)}")
    
    return {
        'fold': fold + 1,
        'test_accuracy': test_acc,
        'test_f1': test_f1,
        'test_loss': test_loss,
        'best_val_f1': best_val_f1,
        'confusion_matrix': confusion_matrix(test_labels, test_preds)
    }

def main():
    device = torch.device(config.DEVICE)
    print(f"Using device: {device}")
    
    # Check if metadata file exists
    if not os.path.exists(config.OUTPUT_CSV_PATH):
        print("Metadata file not found. Please run preprocess.py first.")
        return
    
    # Load processors and dataset
    acoustic_processor, linguistic_tokenizer = get_processors()
    full_dataset = EnhancedDementiaDataset(config.OUTPUT_CSV_PATH)
    
    print(f"Total dataset size: {len(full_dataset)}")
    
    # 10-fold cross-validation setup
    kfold = KFold(n_splits=10, shuffle=True, random_state=42)
    fold_results = []
    
    # Create indices array
    dataset_indices = np.arange(len(full_dataset))
    
    for fold, (temp_indices, test_indices) in enumerate(kfold.split(dataset_indices)):
        # Split temp_indices into 8 train + 1 validation
        train_val_split = int(0.889 * len(temp_indices))  # 8/9 for training, 1/9 for validation
        train_indices = temp_indices[:train_val_split]
        val_indices = temp_indices[train_val_split:]
        
        print(f"\\nFold {fold+1}: Train={len(train_indices)}, Val={len(val_indices)}, Test={len(test_indices)}")
        
        # Train this fold
        fold_result = train_fold(fold, train_indices, val_indices, test_indices,
                                full_dataset, acoustic_processor, linguistic_tokenizer, device)
        fold_results.append(fold_result)
    
    # Calculate and display overall results
    print(f"\\n{'='*50}")
    print("10-FOLD CROSS-VALIDATION RESULTS")
    print(f"{'='*50}")
    
    accuracies = [result['test_accuracy'] for result in fold_results]
    f1_scores = [result['test_f1'] for result in fold_results]
    
    print(f"Mean Test Accuracy: {np.mean(accuracies):.4f} ± {np.std(accuracies):.4f}")
    print(f"Mean Test F1-Score: {np.mean(f1_scores):.4f} ± {np.std(f1_scores):.4f}")
    
    print("\\nPer-fold results:")
    for result in fold_results:
        print(f"Fold {result['fold']:2d}: Acc={result['test_accuracy']:.4f}, F1={result['test_f1']:.4f}")
    
    # Save results to file
    results_df = pd.DataFrame(fold_results)
    results_path = "../results/10fold_results.csv"
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    results_df.to_csv(results_path, index=False)
    print(f"\\nResults saved to {results_path}")

if __name__ == "__main__":
    main()