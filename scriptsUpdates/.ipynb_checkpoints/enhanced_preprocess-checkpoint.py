# Enhanced preprocess.py - Updated to work with enhanced_config.py

import os
import re
import pandas as pd
from tqdm import tqdm
import enhanced_config as config

def parse_cha_file(file_path):
    """
    Parses a .cha file to extract and concatenate all lines spoken by the participant (*PAR).
    It cleans the text by removing CHAT annotations, timestamps, and other noise.
    """
    participant_speech = []
    
    try:
        # Use 'errors=ignore' for robustness against potential encoding issues
        with open(file_path, 'r', encoding='utf-8', errors='ignore') as f:
            for line in f:
                # Process only lines from the Participant
                if line.startswith('*PAR:'):
                    # Extract text after the first tab, which separates the speaker tag from the speech
                    parts = line.strip().split('\t', 1)
                    if len(parts) < 2:
                        continue
                    
                    text = parts[1]
                    
                    # --- Text Cleaning using Regular Expressions ---
                    # Remove timestamps like <pause_duration>
                    text = re.sub(r'\s*\d+_\d+\s*', '', text)
                    
                    # Remove CHAT annotations like [+ exc], [//], etc.
                    text = re.sub(r'\[.*?\]', '', text)
                    
                    # Remove sound events like &=laugh
                    text = re.sub(r'&=\S+', '', text)
                    
                    # Remove pauses and other parenthesized annotations
                    text = re.sub(r'\(\..*?\)', '', text)
                    
                    # Remove incomplete utterance markers
                    text = text.replace('+...', '')
                    
                    # Remove word-level annotations like @o
                    text = re.sub(r'@\w', '', text)
                    
                    # Remove retracings and reformulations like [/] and [//]
                    text = re.sub(r'\[/+\]', '', text)
                    
                    # Remove filled pauses like "um", "uh" at word boundaries
                    text = re.sub(r'\b(um|uh|er|ah)\b', '', text, flags=re.IGNORECASE)
                    
                    # Remove special CHAT symbols
                    text = re.sub(r'[<>]', '', text)
                    text = text.replace('xxx', '')  # unintelligible speech
                    text = text.replace('www', '')  # incomplete words
                    
                    # Clean up punctuation spacing
                    text = re.sub(r'\s*([.!?,:;])\s*', r'\1 ', text)
                    
                    # Normalize whitespace to a single space
                    clean_text = ' '.join(text.split()).strip()
                    
                    # Add the cleaned text if it's not empty and meaningful
                    if clean_text and clean_text not in [".", "?", "!", ""]:
                        participant_speech.append(clean_text)
                        
    except FileNotFoundError:
        print(f"Warning: CHA file not found at {file_path}. Skipping.")
        return None
    except Exception as e:
        print(f"Error reading or parsing CHA file {file_path}: {e}")
        return None
    
    # Join all utterances into a single transcription string
    full_transcription = " ".join(participant_speech)
    
    # Final cleanup - remove extra spaces and ensure proper sentence structure
    full_transcription = re.sub(r'\s+', ' ', full_transcription).strip()
    
    return full_transcription if full_transcription else None

def validate_audio_file(audio_path):
    """
    Validates that the audio file exists and is accessible.
    Returns True if valid, False otherwise.
    """
    if not os.path.exists(audio_path):
        return False
    
    # Check if file size is reasonable (not empty, not too large)
    try:
        file_size = os.path.getsize(audio_path)
        if file_size < 1000:  # Less than 1KB likely corrupted
            print(f"Warning: Audio file {audio_path} is suspiciously small ({file_size} bytes)")
            return False
        if file_size > 100 * 1024 * 1024:  # Larger than 100MB might be problematic
            print(f"Warning: Audio file {audio_path} is very large ({file_size / (1024*1024):.1f} MB)")
    except OSError:
        return False
    
    return True

def create_enhanced_metadata_file():
    """
    Enhanced version that walks through the Pitt dataset directory, 
    finds audio/transcription pairs, validates files, assigns labels, 
    and saves the metadata to a CSV file with additional validation.
    """
    print("Starting enhanced preprocessing for the Pitt dataset...")
    print(f"Using configuration from enhanced_config.py")
    print(f"Target output: {config.OUTPUT_CSV_PATH}")
    
    pitt_dir = config.DATA_DIR
    metadata = []
    
    # Create output directory if it doesn't exist
    output_dir = os.path.dirname(config.OUTPUT_CSV_PATH)
    if output_dir and not os.path.exists(output_dir):
        os.makedirs(output_dir, exist_ok=True)
        print(f"Created output directory: {output_dir}")
    
    # Check if the base directory exists
    if not os.path.isdir(pitt_dir):
        print(f"\n!!! ERROR: Data directory not found at {os.path.abspath(pitt_dir)}")
        print("Please update the DATA_DIR path in enhanced_config.py")
        print("Expected structure:")
        print(f"{pitt_dir}/")
        print("├── control/")
        print("│   ├── audio/*.wav")
        print("│   └── transcripts/*.cha")
        print("└── dementia/")
        print("    ├── audio/*.wav")
        print("    └── transcripts/*.cha")
        return
    
    # Statistics tracking
    stats = {
        'control': {'total_audio': 0, 'valid_pairs': 0, 'missing_transcript': 0, 'invalid_audio': 0},
        'dementia': {'total_audio': 0, 'valid_pairs': 0, 'missing_transcript': 0, 'invalid_audio': 0}
    }
    
    # Process both 'control' and 'dementia' groups
    for group in ['control', 'dementia']:
        print(f"\n{'='*50}")
        print(f"Processing group: {group.upper()}")
        print(f"{'='*50}")
        
        audio_folder = os.path.join(pitt_dir, group, 'audio')
        transcript_folder = os.path.join(pitt_dir, group, 'transcripts')
        
        if not os.path.isdir(audio_folder):
            print(f"Warning: Audio folder not found for '{group}' at {audio_folder}")
            continue
            
        if not os.path.isdir(transcript_folder):
            print(f"Warning: Transcript folder not found for '{group}' at {transcript_folder}")
            continue
        
        # Assign label: 0 for control, 1 for dementia
        label = 0 if group == 'control' else 1
        
        # Get all audio files in the folder
        try:
            audio_files = [f for f in os.listdir(audio_folder) if f.endswith('.wav')]
            stats[group]['total_audio'] = len(audio_files)
            print(f"Found {len(audio_files)} audio files")
        except OSError as e:
            print(f"Error reading audio directory {audio_folder}: {e}")
            continue
        
        if not audio_files:
            print(f"No .wav files found in {audio_folder}")
            continue
        
        # Process each audio file
        for audio_filename in tqdm(audio_files, desc=f"Processing {group} files"):
            base_name = os.path.splitext(audio_filename)[0]
            audio_path = os.path.join(audio_folder, audio_filename)
            cha_path = os.path.join(transcript_folder, base_name + '.cha')
            
            # Validate audio file
            if not validate_audio_file(audio_path):
                stats[group]['invalid_audio'] += 1
                continue
            
            # Parse the corresponding .cha file to get the transcription
            transcription = parse_cha_file(cha_path)
            
            if transcription is None:
                stats[group]['missing_transcript'] += 1
                continue
            
            # Additional transcription validation
            if len(transcription.strip()) < 10:  # Too short to be meaningful
                print(f"Warning: Very short transcription for {base_name}: '{transcription}'")
                continue
            
            # Add to metadata if both audio and transcription are valid
            metadata.append({
                'file_path': os.path.abspath(audio_path),  # Store absolute path
                'transcription': transcription,
                'label': label,
                'group': group,
                'filename': base_name
            })
            stats[group]['valid_pairs'] += 1
    
    # Print processing statistics
    print(f"\n{'='*60}")
    print("PREPROCESSING STATISTICS")
    print(f"{'='*60}")
    
    total_valid = 0
    for group in ['control', 'dementia']:
        print(f"\n{group.upper()} Group:")
        print(f"  Total audio files found: {stats[group]['total_audio']}")
        print(f"  Valid audio-transcript pairs: {stats[group]['valid_pairs']}")
        print(f"  Missing/invalid transcripts: {stats[group]['missing_transcript']}")
        print(f"  Invalid audio files: {stats[group]['invalid_audio']}")
        total_valid += stats[group]['valid_pairs']
    
    if not metadata:
        print("\n!!! CRITICAL WARNING: No valid data pairs were processed.")
        print("Please check your directory structure and file integrity.")
        return
    
    # Create DataFrame with enhanced information
    df = pd.DataFrame(metadata)
    
    # Add some basic statistics to the dataframe
    df['transcription_length'] = df['transcription'].str.len()
    df['word_count'] = df['transcription'].str.split().str.len()
    
    # Save to CSV
    try:
        df.to_csv(config.OUTPUT_CSV_PATH, index=False)
        print(f"\n✓ SUCCESS: Enhanced metadata saved to {config.OUTPUT_CSV_PATH}")
        print(f"✓ Total valid samples processed: {len(df)}")
        print(f"✓ Control samples: {len(df[df['label'] == 0])}")
        print(f"✓ Dementia samples: {len(df[df['label'] == 1])}")
        print(f"✓ Average transcription length: {df['transcription_length'].mean():.1f} characters")
        print(f"✓ Average word count: {df['word_count'].mean():.1f} words")
        
        # Display sample of the data
        print(f"\nSample of processed data:")
        print(df[['filename', 'group', 'word_count', 'transcription_length']].head())
        
    except Exception as e:
        print(f"\n!!! ERROR: Failed to save metadata file: {e}")
        return
    
    print(f"\n{'='*60}")
    print("✓ Enhanced preprocessing completed successfully!")
    print(f"Ready to run: python enhanced_train.py")
    print(f"{'='*60}")

if __name__ == "__main__":
    create_enhanced_metadata_file()