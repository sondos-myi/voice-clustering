import numpy as np
from sklearn.cluster import AgglomerativeClustering
import matplotlib.pyplot as plt
from sklearn.metrics import silhouette_score
import os
from collections import Counter

def cluster_speakers(embeddings_file, output_dir):
    """Cluster speakers with evaluation against actual speaker IDs"""
    os.makedirs(output_dir, exist_ok=True)
    
    # Load embeddings and metadata
    data = np.load(embeddings_file)
    embeddings = data['embeddings']
    speaker_ids = data['speaker_ids']
    utterance_ids = data['utterance_ids']
    
    # Get unique speakers and create mapping
    unique_speakers = list(set(speaker_ids))
    speaker_to_label = {speaker: i for i, speaker in enumerate(unique_speakers)}
    true_labels = [speaker_to_label[speaker] for speaker in speaker_ids]
    
    # Find optimal number of clusters
    best_score = -1
    best_n = 2
    
    for n_clusters in range(2, min(20, len(unique_speakers))):
        clusterer = AgglomerativeClustering(n_clusters=n_clusters)
        cluster_labels = clusterer.fit_predict(embeddings)
        score = silhouette_score(embeddings, cluster_labels)
        
        if score > best_score:
            best_score = score
            best_n = n_clusters
    
    print(f"Optimal clusters: {best_n} (silhouette score: {best_score:.3f})")
    print(f"Actual unique speakers: {len(unique_speakers)}")
    
    # Perform clustering with optimal number
    clusterer = AgglomerativeClustering(n_clusters=best_n)
    cluster_labels = clusterer.fit_predict(embeddings)
    
    # Save results
    results = []
    for speaker_id, utterance_id, cluster in zip(speaker_ids, utterance_ids, cluster_labels):
        results.append((speaker_id, utterance_id, cluster))
    
    with open(os.path.join(output_dir, "clusters.txt"), "w") as f:
        f.write("SpeakerID\tUtteranceID\tCluster\n")
        for speaker_id, utterance_id, cluster in results:
            f.write(f"{speaker_id}\t{utterance_id}\t{cluster}\n")
    
    # Evaluate clustering against true speaker labels
    from sklearn.metrics import adjusted_rand_score, homogeneity_score
    ari = adjusted_rand_score(true_labels, cluster_labels)
    homogeneity = homogeneity_score(true_labels, cluster_labels)
    
    print(f"Adjusted Rand Index: {ari:.3f}")
    print(f"Homogeneity Score: {homogeneity:.3f}")
    
    # Visualize clusters
    from sklearn.decomposition import PCA
    pca = PCA(n_components=2)
    reduced = pca.fit_transform(embeddings)
    
    plt.figure(figsize=(12, 10))
    scatter = plt.scatter(reduced[:, 0], reduced[:, 1], c=cluster_labels, cmap='viridis', alpha=0.6)
    plt.colorbar(scatter, label='Cluster')
    plt.title("Speaker Clusters (PCA Projection)")
    plt.savefig(os.path.join(output_dir, "clusters.png"))
    plt.close()
    
    # Create confusion matrix
    confusion = np.zeros((len(unique_speakers), best_n))
    for speaker, cluster in zip(true_labels, cluster_labels):
        confusion[speaker, cluster] += 1
    
    plt.figure(figsize=(10, 8))
    plt.imshow(confusion, cmap='Blues')
    plt.xlabel("Cluster")
    plt.ylabel("True Speaker")
    plt.title("Speaker-to-Cluster Assignment")
    plt.colorbar()
    plt.savefig(os.path.join(output_dir, "confusion.png"))
    plt.close()
    
    print(f"Clustering results saved to {output_dir}")

if __name__ == "__main__":
    cluster_speakers("data/embeddings/embeddings.npz", "data/clusters")