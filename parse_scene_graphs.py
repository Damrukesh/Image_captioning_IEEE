import json

import numpy as np
from glove import load_glove_embeddings

def parse_scene_graphs(jsonl_path):
    """
    Parses a .jsonl file containing scene graphs.
    Returns a dict: {image_id: {'objects': [...], 'relations': [...]}}
    """
    sg_data = {}
    with open(jsonl_path, 'r', encoding='utf8') as f:
        for line in f:
            entry = json.loads(line)
            image_id = entry.get('image')
            # Safely extract object labels
            objects = [obj['label'] for obj in entry.get('objects', []) if 'label' in obj]
            relations = [rel['predicate'] for rel in entry.get('relations', [])]
            sg_data[image_id] = {'objects': objects, 'relations': relations}
    return sg_data

def get_scene_graph_embedding(objects, relations, glove_dict, dim=300):
    """
    Computes the average GloVe embedding for all objects and relations in a scene graph.
    Returns a fixed-size numpy array.
    """
    words = objects + relations
    vectors = [glove_dict[word] for word in words if word in glove_dict]
    if vectors:
        return np.mean(vectors, axis=0)
    else:
        return np.zeros(dim)

# Usage example
if __name__ == "__main__":
    sg_path = 'sg_raw.jsonl'
    glove_path = 'glove_vectors.txt'
    pickle_path = 'glove_dict.pkl'
    # Load GloVe
    glove_dict = load_glove_embeddings(glove_path, pickle_path)
    # Parse scene graphs
    scene_graphs = parse_scene_graphs(sg_path)
    # Compute embeddings for each image
    sg_embeddings = {}
    for img_id, data in scene_graphs.items():
        sg_embeddings[img_id] = get_scene_graph_embedding(data['objects'], data['relations'], glove_dict)
    # Save embeddings to pickle file
    import pickle
    with open('sg_embeddings.p', 'wb') as f:
        pickle.dump(sg_embeddings, f)
    print(f"Saved {len(sg_embeddings)} scene graph embeddings to sg_embeddings.p")

    # Print one example
    first_key = list(sg_embeddings.keys())[0]
    print(f"Image: {first_key}")
    print("Objects:", scene_graphs[first_key]['objects'])
    print("Relations:", scene_graphs[first_key]['relations'])
    print("Scene Graph Embedding (shape):", sg_embeddings[first_key].shape)
