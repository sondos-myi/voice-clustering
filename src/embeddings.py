from speechbrain.pretrained import EncoderClassifier
import torch
import os
import numpy as np
from tqdm import tqdm

def extract_embeddings(input_dir, output_file):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    classifier = EncoderClassifier.from_hparams(
        source="speechbrain/spkrec-ecapa-voxceleb",
        savedir="pretrained_models/spkrec-ecapa-voxceleb",
        run_opts={"device": device}
    )

    embeddings = []
    speaker_ids = []
    utterance_ids = []

    for speaker_id in tqdm(os.listdir(input_dir), desc="Processing speakers"):
        speaker_path = os.path.join(input_dir, speaker_id)
        if not os.path.isdir(speaker_path):
            continue

        for chapter_id in os.listdir(speaker_path):
            chapter_path = os.path.join(speaker_path, chapter_id)
            if not os.path.isdir(chapter_path):
                continue

            for file in os.listdir(chapter_path):
                if not file.endswith('.wav'):
                    continue

                audio_path = os.path.join(chapter_path, file)
                signal = classifier.load_audio(audio_path)  # just one tensor
                embedding = classifier.encode_batch(signal).squeeze(0).cpu().numpy()
                embeddings.append(embedding)
                speaker_ids.append(speaker_id)
                utterance_ids.append(file.replace('.wav', ''))

    embeddings = np.array(embeddings)
    np.savez(output_file,
             embeddings=embeddings,
             speaker_ids=speaker_ids,
             utterance_ids=utterance_ids)

    print(f"Embeddings saved to {output_file}, shape: {embeddings.shape}")
