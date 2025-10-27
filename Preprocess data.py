#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Preprocess Telugu voice data for IndicF5 training
This script creates a metadata file from audio files and transcripts
"""

import os
import argparse
import pandas as pd
import librosa
import soundfile as sf
from tqdm import tqdm
import re

def clean_text(text):
    """Clean and normalize Telugu text"""
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    # Add more Telugu-specific text cleaning if needed
    return text

def process_dataset(wav_dir, transcript_file, output_dir, speaker_id="telugu_speaker"):
    """Process dataset and create metadata file"""
    
    if not os.path.exists(output_dir):
        os.makedirs(output_dir)
        
    # Create metadata DataFrame
    metadata = []
    
    # Read transcript file if provided
    transcripts = {}
    if transcript_file and os.path.exists(transcript_file):
        with open(transcript_file, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('|')
                if len(parts) >= 2:
                    file_id = parts[0]
                    text = parts[1]
                    transcripts[file_id] = clean_text(text)
    
    # Process audio files
    wav_files = [f for f in os.listdir(wav_dir) if f.endswith('.wav')]
    
    for wav_file in tqdm(wav_files):
        file_id = os.path.splitext(wav_file)[0]
        wav_path = os.path.join(wav_dir, wav_file)
        
        # Get duration
        try:
            y, sr = librosa.load(wav_path, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            
            # Skip files that are too long (> 20 seconds) or too short (< 1 second)
            if duration > 20 or duration < 1:
                print(f"Skipping {wav_file}: duration {duration:.2f}s outside range (1-20s)")
                continue
                
            # Get transcript
            if file_id in transcripts:
                text = transcripts[file_id]
            else:
                print(f"Warning: No transcript found for {file_id}, skipping")
                continue
                
            # Add to metadata
            metadata.append({
                'wav_file': wav_file,
                'text': text,
                'speaker_id': speaker_id,
                'duration': duration
            })
                
        except Exception as e:
            print(f"Error processing {wav_file}: {e}")
            continue
    
    # Create metadata file
    metadata_df = pd.DataFrame(metadata)
    
    # Save metadata
    metadata_path = os.path.join(output_dir, 'metadata.csv')
    metadata_df.to_csv(metadata_path, sep='|', index=False)
    
    print(f"Processed {len(metadata)} files")
    print(f"Metadata saved to {metadata_path}")
    
    # Create training/validation split
    train_ratio = 0.9
    train_size = int(len(metadata) * train_ratio)
    
    # Shuffle and split
    metadata_df = metadata_df.sample(frac=1, random_state=42)
    train_df = metadata_df[:train_size]
    val_df = metadata_df[train_size:]
    
    # Save splits
    train_path = os.path.join(output_dir, 'train.csv')
    val_path = os.path.join(output_dir, 'val.csv')
    
    train_df.to_csv(train_path, sep='|', index=False)
    val_df.to_csv(val_path, sep='|', index=False)
    
    print(f"Training set: {len(train_df)} files, saved to {train_path}")
    print(f"Validation set: {len(val_df)} files, saved to {val_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Preprocess Telugu voice data for IndicF5 training")
    parser.add_argument("--wav-dir", required=True, help="Directory containing WAV files")
    parser.add_argument("--transcript-file", help="File containing transcripts (format: file_id|text)")
    parser.add_argument("--output-dir", required=True, help="Output directory for metadata")
    parser.add_argument("--speaker-id", default="telugu_speaker", help="Speaker ID to use")
    
    args = parser.parse_args()
    
    process_dataset(args.wav_dir, args.transcript_file, args.output_dir, args.speaker_id)
