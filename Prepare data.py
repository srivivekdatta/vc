#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Prepare and organize Telugu voice data for IndicF5 fine-tuning
This script helps process raw recordings into the format needed for training
"""

import os
import argparse
import librosa
import soundfile as sf
import pandas as pd
from tqdm import tqdm
import numpy as np

def process_audio_files(input_dir, output_dir, target_sr=22050, min_duration=1.0, max_duration=15.0):
    """Process audio files for training"""
    os.makedirs(output_dir, exist_ok=True)
    
    processed_files = []
    skipped_files = 0
    
    # Get all audio files
    audio_files = []
    for root, _, files in os.walk(input_dir):
        for file in files:
            if file.endswith(('.wav', '.mp3', '.flac', '.m4a')):
                audio_files.append(os.path.join(root, file))
    
    print(f"Found {len(audio_files)} audio files")
    
    for audio_path in tqdm(audio_files):
        try:
            # Get filename without extension
            filename = os.path.splitext(os.path.basename(audio_path))[0]
            output_path = os.path.join(output_dir, f"{filename}.wav")
            
            # Load audio
            y, sr = librosa.load(audio_path, sr=None)
            duration = librosa.get_duration(y=y, sr=sr)
            
            # Skip if too short or too long
            if duration < min_duration or duration > max_duration:
                print(f"Skipping {audio_path}: duration {duration:.2f}s outside range ({min_duration}-{max_duration}s)")
                skipped_files += 1
                continue
            
            # Resample if necessary
            if sr != target_sr:
                y = librosa.resample(y, orig_sr=sr, target_sr=target_sr)
            
            # Convert to mono if needed
            if len(y.shape) > 1:
                y = librosa.to_mono(y)
            
            # Normalize audio
            y = y / np.max(np.abs(y)) * 0.9
            
            # Save as WAV
            sf.write(output_path, y, target_sr)
            
            processed_files.append({
                'filename': os.path.basename(output_path),
                'duration': duration,
                'original_path': audio_path
            })
            
        except Exception as e:
            print(f"Error processing {audio_path}: {e}")
            skipped_files += 1
    
    # Save processing report
    report_df = pd.DataFrame(processed_files)
    report_path = os.path.join(output_dir, '../processing_report.csv')
    report_df.to_csv(report_path, index=False)
    
    print(f"Processed {len(processed_files)} files, skipped {skipped_files} files")
    print(f"Total duration: {report_df['duration'].sum():.2f} seconds ({report_df['duration'].sum() / 3600:.2f} hours)")
    print(f"Processing report saved to {report_path}")
    
    return len(processed_files)

def create_transcript_template(output_dir, num_files):
    """Create a transcript template CSV file for manual filling"""
    template_path = os.path.join(output_dir, '../transcript_template.csv')
    
    # Get all WAV files in the output directory
    wav_files = [f for f in os.listdir(output_dir) if f.endswith('.wav')]
    wav_files.sort()
    
    # Create template DataFrame
    template_data = []
    for wav_file in wav_files:
        template_data.append({
            'filename': wav_file,
            'transcript': '',  # To be filled manually
        })
    
    template_df = pd.DataFrame(template_data)
    template_df.to_csv(template_path, index=False)
    
    print(f"Created transcript template with {len(template_data)} entries")
    print(f"Please fill the 'transcript' column with the spoken Telugu text")
    print(f"Template saved to {template_path}")

def create_metadata_from_transcript(transcript_file, wav_dir, output_dir, speaker_id="telugu_speaker"):
    """Create metadata file from filled transcript file"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Read transcript file
    transcript_df = pd.read_csv(transcript_file)
    
    # Create metadata
    metadata = []
    for _, row in transcript_df.iterrows():
        wav_file = row['filename']
        text = row['transcript']
        
        if not text or pd.isna(text):
            print(f"Warning: No transcript for {wav_file}, skipping")
            continue
        
        wav_path = os.path.join(wav_dir, wav_file)
        if not os.path.exists(wav_path):
            print(f"Warning: Audio file {wav_path} not found, skipping")
            continue
            
        # Get duration
        y, sr = librosa.load(wav_path, sr=None)
        duration = librosa.get_duration(y=y, sr=sr)
        
        metadata.append({
            'wav_file': wav_file,
            'text': text,
            'speaker_id': speaker_id,
            'duration': duration
        })
    
    # Create metadata DataFrame
    metadata_df = pd.DataFrame(metadata)
    
    # Save metadata
    metadata_path = os.path.join(output_dir, 'metadata.csv')
    metadata_df.to_csv(metadata_path, sep='|', index=False)
    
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
    
    print(f"Created metadata with {len(metadata)} entries")
    print(f"Training set: {len(train_df)} files, saved to {train_path}")
    print(f"Validation set: {len(val_df)} files, saved to {val_path}")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Prepare Telugu voice data for IndicF5 fine-tuning")
    subparsers = parser.add_subparsers(dest="command", help="Command to run")
    
    # Process audio files
    process_parser = subparsers.add_parser("process", help="Process and normalize audio files")
    process_parser.add_argument("--input-dir", required=True, help="Directory containing raw audio files")
    process_parser.add_argument("--output-dir", required=True, help="Output directory for processed WAV files")
    process_parser.add_argument("--target-sr", type=int, default=22050, help="Target sample rate")
    process_parser.add_argument("--min-duration", type=float, default=1.0, help="Minimum audio duration in seconds")
    process_parser.add_argument("--max-duration", type=float, default=15.0, help="Maximum audio duration in seconds")
    
    # Create transcript template
    template_parser = subparsers.add_parser("template", help="Create transcript template")
    template_parser.add_argument("--wav-dir", required=True, help="Directory containing processed WAV files")
    
    # Create metadata from transcript
    metadata_parser = subparsers.add_parser("metadata", help="Create metadata from transcript")
    metadata_parser.add_argument("--transcript-file", required=True, help="Transcript CSV file")
    metadata_parser.add_argument("--wav-dir", required=True, help="Directory containing processed WAV files")
    metadata_parser.add_argument("--output-dir", required=True, help="Output directory for metadata")
    metadata_parser.add_argument("--speaker-id", default="telugu_speaker", help="Speaker ID to use")
    
    args = parser.parse_args()
    
    if args.command == "process":
        num_files = process_audio_files(
            args.input_dir, 
            args.output_dir, 
            args.target_sr, 
            args.min_duration, 
            args.max_duration
        )
    elif args.command == "template":
        create_transcript_template(args.wav_dir, 0)
    elif args.command == "metadata":
        create_metadata_from_transcript(
            args.transcript_file,
            args.wav_dir,
            args.output_dir,
            args.speaker_id
        )
    else:
        parser.print_help()
