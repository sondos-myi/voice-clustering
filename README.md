# VoiceClustering

A comprehensive voice/speaker clustering system that automatically groups audio recordings by speaker identity using deep learning embeddings and machine learning clustering algorithms.

## Project Overview

VoiceClustering is designed to process audio datasets (like LibriSpeech) and automatically identify and group speakers based on their voice characteristics. The system uses state-of-the-art speaker embedding models and clustering algorithms to achieve high accuracy in speaker identification tasks.

## Features

- **Audio Preprocessing**: Converts FLAC to WAV, normalizes audio, and resamples to 16kHz
- **Speaker Embeddings**: Extracts high-dimensional voice representations using ECAPA-TDNN model
- **Multiple Clustering Algorithms**: Supports Agglomerative Clustering and K-Means with automatic optimization
- **Performance Evaluation**: Comprehensive metrics including Adjusted Rand Index, Silhouette Score, and Homogeneity
- **Interactive Visualization**: Jupyter notebook with interactive exploration of clustering results
- **Batch Processing**: Handles large datasets with progress tracking

## Architecture

The project follows a modular pipeline architecture:

1. **Data Preparation** (`src/preprocess.py`): Audio file conversion and normalization
2. **Feature Extraction** (`src/embeddings.py`): Speaker embedding generation using SpeechBrain
3. **Clustering** (`src/cluster.py`): Speaker grouping with evaluation metrics
4. **Analysis** (`notebooks/analysis.ipynb`): Interactive exploration and visualization

## Performance

On the LibriSpeech dev-clean dataset (40 speakers, 2,703 utterances):
- **K-Means Clustering**: ARI: 0.943, Silhouette: 0.316, Homogeneity: 0.979
- **Agglomerative Clustering**: ARI: 0.585, Silhouette: 0.198, Homogeneity: 0.782

## Installation

### Prerequisites
- Python 3.8+
- CUDA-compatible GPU (recommended for faster processing)
- wget (for downloading dataset)

### Setup
```bash
# Clone the repository
git clone https://github.com/sondos-myi/VoiceClustering.git
cd VoiceClustering

# Create virtual environment
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download pretrained models (automatically handled by SpeechBrain)
```

### Downloading the Dataset

The project uses the LibriSpeech dev-clean dataset. You can download it using:

```bash
# Download the dataset
wget https://www.openslr.org/resources/12/dev-clean.tar.gz

# Extract the dataset
tar -xzf dev-clean.tar.gz

# The extracted folder will be named 'LibriSpeech'
# Move it to the data directory
mv LibriSpeech data/raw 
```

**Dataset Details:**
- **Size**: ~337 MB compressed, ~1.1 GB uncompressed
- **Content**: 40 speakers, 2,703 utterances
- **Format**: FLAC audio files with transcriptions
- **Source**: [LibriSpeech OpenSLR](https://www.openslr.org/12/)

## Project Structure

```
VoiceClustering/
├── src/                    # Core source code
│   ├── preprocess.py      # Audio preprocessing pipeline
│   ├── embeddings.py      # Speaker embedding extraction
│   └── cluster.py         # Clustering algorithms
├── notebooks/             # Jupyter notebooks
│   └── analysis.ipynb     # Main analysis notebook
├── data/                  # Data directory
│   ├── raw/              # Raw audio files (FLAC)
│   ├── clean/            # Processed audio files (WAV)
│   ├── embeddings/       # Extracted embeddings
│   ├── clusters/         # Clustering results
│   └── results/          # Final results and metrics
├── pretrained_models/     # Downloaded model files
├── requirements.txt       # Python dependencies
└── README.md             # This file
```

## Usage

### Quick Start

1. **Prepare your audio data** in the `data/raw/` directory with the structure:
   ```
   data/raw/
   ├── speaker_id_1/
   │   ├── chapter_id_1/
   │   │   ├── audio1.flac
   │   │   └── audio2.flac
   │   └── chapter_id_2/
   └── speaker_id_2/
   ```

2. **Run the complete pipeline** (in Jupyter notebook):
   ```python
   # Preprocess audio
   from preprocess import preprocess_audio
   preprocess_audio("data/raw", "data/clean")
   
   # Extract embeddings
   from embeddings import extract_embeddings
   extract_embeddings("data/clean", "data/embeddings/embeddings.npz")
   
   # Perform clustering
   from cluster import cluster_speakers
   cluster_speakers("data/embeddings/embeddings.npz", "data/clusters")
   ```

3. **Or run the complete analysis notebook**:
   ```bash
   jupyter notebook notebooks/analysis.ipynb
   ```

### Command Line Options

Each script can be run independently with custom parameters:

```bash
# Custom preprocessing
python src/preprocess.py --input_dir custom/raw --output_dir custom/clean

# Custom embedding extraction
python src/embeddings.py --input_dir custom/clean --output_file custom/embeddings.npz

# Custom clustering
python src/cluster.py --embeddings_file custom/embeddings.npz --output_dir custom/clusters
```

## Configuration

The system automatically detects and uses:
- **GPU acceleration** when available
- **Optimal cluster count** using silhouette analysis
- **Best clustering algorithm** based on performance metrics

## Results

The system generates several output files:
- `clusters.txt`: Speaker-to-cluster assignments
- `clusters.png`: 2D visualization of clusters
- `confusion.png`: Confusion matrix analysis
- `kmeans_clusters.csv`: Final clustering results
