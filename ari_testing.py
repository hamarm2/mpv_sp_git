import numpy as np
from sklearn.cluster import DBSCAN, HDBSCAN
from sklearn.metrics import adjusted_rand_score
import pickle


def relabel_negatives(labels):
    labels = np.array(labels)
    neg_indices = np.where(labels == -1)[0]
    new_labels = np.arange(labels.max()+1, labels.max()+1+len(neg_indices))
    labels[neg_indices] = new_labels
    return labels

def run_DBSCAN(similarity, eps, minSamples=5):
    # Convert similarity (high is good) to distance (small is good)
    distance = (np.max(similarity) - np.maximum(similarity, 0)) / np.max(similarity)
    # Obtain predictions
    clustering = DBSCAN(eps=eps, metric='precomputed', min_samples=minSamples)
    clusters = clustering.fit(distance)
    # Relabel -1 clusters into separate clusters
    return relabel_negatives(clusters.labels_)

def run_HDBSCAN(similarity, minClusterSize=5, minSamples=None, clusterSelectionEpsilon=0.0, clusterSelectionMethod="eom"):
    # Convert similarity (high is good) to distance (small is good)
    distance = (np.max(similarity) - np.maximum(similarity, 0)) / np.max(similarity)
    # Obtain predictions
    clustering = HDBSCAN(min_cluster_size=minClusterSize, min_samples=minSamples, cluster_selection_epsilon=clusterSelectionEpsilon, metric='precomputed', cluster_selection_method=clusterSelectionMethod)
    clusters = clustering.fit(distance)
    # Relabel -1 clusters into separate clusters
    return relabel_negatives(clusters.labels_)

SPEC_NAME = 'lynx'
#SPEC_NAME = 'turt'
#SPEC_NAME = 'salam'

#MODEL = "mdesc"
#MODEL = "miew"

with open(r"D:\5ZS\MPV\data_pickled\train_labels_" + SPEC_NAME + r".pkl", 'rb') as file: labels = pickle.load(file)
#with open(r"D:\5ZS\MPV\data_pickled\train_feat_" + SPEC_NAME + "_" + MODEL + r".pkl", 'rb') as file: features = pickle.load(file)
with open(r"D:\5ZS\MPV\data_pickled\train_sim_" + SPEC_NAME + r"_merged.pkl", 'rb') as file: similarities = pickle.load(file)

#clusters = run_HDBSCAN(similarities, minClusterSize=4)
ari_score = adjusted_rand_score(labels, clusters)
print(ari_score)