#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Fine-tune IndicF5 with Telugu voice data
"""

import os
import torch
import argparse
import numpy as np
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter
from transformers import AutoModel, get_linear_schedule_with_warmup

class TTSDataset(torch.utils.data.Dataset):
    def __init__(self, metadata_file, base_path, sampling_rate=16000):
        self.sampling_rate = sampling_rate
        self.base_path = base_path
        
        # Load metadata file
        self.metadata = []
        with open(metadata_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 3:
                    wav_file = parts[0]
                    text = parts[1]
                    speaker_id = parts[2]
                    self.metadata.append((wav_file, text, speaker_id))
    
    def __len__(self):
        return len(self.metadata)
    
    def __getitem__(self, idx):
        wav_file, text, speaker_id = self.metadata[idx]
        wav_path = os.path.join(self.base_path, wav_file)
        
        # Load audio
        import soundfile as sf
        audio, sr = sf.read(wav_path)
        
        # Ensure audio is mono
        if len(audio.shape) > 1:
            audio = audio[:, 0]
        
        # Convert to float32 if needed
        if audio.dtype != np.float32:
            audio = audio.astype(np.float32)
        
        # Normalize audio
        if np.abs(audio).max() > 1.0:
            audio = audio / np.abs(audio).max()
        
        return {
            'audio': torch.from_numpy(audio),
            'text': text,
            'speaker_id': speaker_id
        }

def collate_fn(batch):
    # Get max audio length
    max_audio_len = max(item['audio'].shape[0] for item in batch)
    
    # Pad audio
    audio_batch = []
    for item in batch:
        audio = item['audio']
        padded_audio = F.pad(audio, (0, max_audio_len - audio.shape[0]))
        audio_batch.append(padded_audio)
    
    # Stack audio
    audio_batch = torch.stack(audio_batch)
    
    # Create text and speaker batches
    text_batch = [item['text'] for item in batch]
    speaker_batch = [item['speaker_id'] for item in batch]
    
    return {
        'audio': audio_batch,
        'text': text_batch,
        'speaker_id': speaker_batch
    }

def train_indicf5(args):
    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    
    # Load model
    print("Loading IndicF5 model...")
    model = AutoModel.from_pretrained(args.base_model, trust_remote_code=True)
    model = model.to(device)
    
    # Create datasets
    print("Creating datasets...")
    train_dataset = TTSDataset(args.train_metadata, args.wav_dir)
    val_dataset = TTSDataset(args.val_metadata, args.wav_dir)
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        collate_fn=collate_fn,
        num_workers=4
    )
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.learning_rate,
        betas=(0.9, 0.999),
        weight_decay=0.01
    )
    
    # Setup scheduler
    total_steps = len(train_loader) * args.epochs
    warmup_steps = int(total_steps * 0.1)
    scheduler = get_linear_schedule_with_warmup(
        optimizer,
        num_warmup_steps=warmup_steps,
        num_training_steps=total_steps
    )
    
    # Setup tensorboard
    writer = SummaryWriter(log_dir=args.log_dir)
    
    # Training loop
    global_step = 0
    
    print("Starting training...")
    for epoch in range(args.epochs):
        model.train()
        epoch_loss = 0
        
        for batch in train_loader:
            # Move batch to device
            audio = batch['audio'].to(device)
            text = batch['text']
            
            # Forward pass and loss calculation
            # Note: This is a placeholder - actual loss calculation depends on model's implementation
            loss = model.compute_loss(text, audio)
            
            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), args.grad_clip)
            optimizer.step()
            scheduler.step()
            
            epoch_loss += loss.item()
            global_step += 1
            
            # Log metrics
            if global_step % args.log_interval == 0:
                writer.add_scalar('Loss/train', loss.item(), global_step)
                print(f"Epoch {epoch}, Step {global_step}, Loss: {loss.item():.4f}")
            
            # Validation
            if global_step % args.eval_interval == 0:
                model.eval()
                val_loss = 0
                
                with torch.no_grad():
                    for val_batch in val_loader:
                        val_audio = val_batch['audio'].to(device)
                        val_text = val_batch['text']
                        
                        # Placeholder for validation loss calculation
                        val_batch_loss = model.compute_loss(val_text, val_audio)
                        val_loss += val_batch_loss.item()
                
                val_loss /= len(val_loader)
                writer.add_scalar('Loss/validation', val_loss, global_step)
                print(f"Validation loss: {val_loss:.4f}")
                
                # Save checkpoint
                checkpoint_path = os.path.join(args.checkpoint_dir, f"checkpoint_{global_step}.pt")
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'global_step': global_step,
                    'epoch': epoch,
                }, checkpoint_path)
                print(f"Saved checkpoint to {checkpoint_path}")
                
                # Also save latest
                latest_path = os.path.join(args.checkpoint_dir, "latest.pt")
                torch.save({
                    'model': model.state_dict(),
                    'optimizer': optimizer.state_dict(),
                    'scheduler': scheduler.state_dict(),
                    'global_step': global_step,
                    'epoch': epoch,
                }, latest_path)
                
                # Back to training mode
                model.train()
        
        # End of epoch
        print(f"Epoch {epoch} completed. Average loss: {epoch_loss / len(train_loader):.4f}")
    
    # Save final model
    final_path = os.path.join(args.checkpoint_dir, "final_model.pt")
    torch.save(model.state_dict(), final_path)
    print(f"Training completed. Saved final model to {final_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Fine-tune IndicF5 for Telugu voice data")
    
    # Data arguments
    parser.add_argument("--train-metadata", required=True, help="Path to training metadata CSV")
    parser.add_argument("--val-metadata", required=True, help="Path to validation metadata CSV")
    parser.add_argument("--wav-dir", required=True, help="Directory containing WAV files")
    
    # Model arguments
    parser.add_argument("--base-model", default="ai4bharat/IndicF5", help="Base IndicF5 model to use")
    
    # Training arguments
    parser.add_argument("--batch-size", type=int, default=8, help="Batch size")
    parser.add_argument("--learning-rate", type=float, default=1e-5, help="Learning rate")
    parser.add_argument("--epochs", type=int, default=100, help="Number of epochs")
    parser.add_argument("--grad-clip", type=float, default=1.0, help="Gradient clipping")
    
    # Logging arguments
    parser.add_argument("--log-dir", default="logs", help="Directory for tensorboard logs")
    parser.add_argument("--log-interval", type=int, default=10, help="Logging interval (steps)")
    parser.add_argument("--eval-interval", type=int, default=100, help="Evaluation interval (steps)")
    parser.add_argument("--checkpoint-dir", default="checkpoints", help="Directory for checkpoints")
    
    args = parser.parse_args()
    
    # Create directories
    os.makedirs(args.log_dir, exist_ok=True)
    os.makedirs(args.checkpoint_dir, exist_ok=True)
    
    train_indicf5(args)
