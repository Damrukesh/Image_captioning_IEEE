
import numpy as np
import pickle
import os

def load_glove_embeddings(glove_file_path, pickle_path=None):
    """
    Loads GloVe embeddings from a text file into a dictionary.
    If pickle_path is provided and exists, loads from pickle for speed.
    Otherwise, loads from text and optionally saves to pickle.
    """
    if pickle_path and os.path.exists(pickle_path):
        with open(pickle_path, 'rb') as f:
            glove_embeddings = pickle.load(f)
        print(f"Loaded GloVe embeddings from {pickle_path}")
        return glove_embeddings
    print("Loading GloVe embeddings from text file...")
    glove_embeddings = {}
    with open(glove_file_path, 'r', encoding='utf8') as f:
        for line in f:
            values = line.strip().split()
            word = values[0]
            vector = np.asarray(values[1:], dtype='float32')
            glove_embeddings[word] = vector
    print(f"Loaded {len(glove_embeddings)} word vectors.")
    if pickle_path:
        with open(pickle_path, 'wb') as f:
            pickle.dump(glove_embeddings, f)
        print(f"Saved GloVe embeddings to {pickle_path}")
    return glove_embeddings

# Usage example:
if __name__ == "__main__":
    glove_path = 'glove_vectors.txt'
    pickle_path = 'glove_dict.pkl'
    glove_embeddings = load_glove_embeddings(glove_path, pickle_path)
    # Test lookup
    print(glove_embeddings.get("cat", None))
