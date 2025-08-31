import os
import librosa
import soundfile as sf
from tqdm import tqdm

def preprocess_audio(input_dir, output_dir):
    """Process LibriSpeech nested structure"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Traverse speaker folders
    for speaker_id in tqdm(os.listdir(input_dir), desc="Processing speakers"):
        speaker_path = os.path.join(input_dir, speaker_id)
        if not os.path.isdir(speaker_path):
            continue
            
        # Create speaker output directory
        speaker_out_path = os.path.join(output_dir, speaker_id)
        os.makedirs(speaker_out_path, exist_ok=True)
        
        # Traverse chapter folders
        for chapter_id in os.listdir(speaker_path):
            chapter_path = os.path.join(speaker_path, chapter_id)
            if not os.path.isdir(chapter_path):
                continue
                
            # Create chapter output directory
            chapter_out_path = os.path.join(speaker_out_path, chapter_id)
            os.makedirs(chapter_out_path, exist_ok=True)
            
            # Process each .flac file
            for file in os.listdir(chapter_path):
                if file.endswith('.flac'):
                    input_path = os.path.join(chapter_path, file)
                    output_path = os.path.join(chapter_out_path, file.replace('.flac', '.wav'))
                    
                    # Load and resample to 16kHz
                    audio, sr = librosa.load(input_path, sr=16000)
                    
                    # Normalize loudness
                    audio = librosa.util.normalize(audio)
                    
                    # Save as WAV
                    sf.write(output_path, audio, 16000)
    
    print(f"Preprocessed audio saved to {output_dir}")

if __name__ == "__main__":
    preprocess_audio("data/raw", "data/clean")