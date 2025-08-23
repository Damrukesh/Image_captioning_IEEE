from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences
from keras.applications.xception import Xception
import os
from pickle import load
import numpy as np
from glove import load_glove_embeddings
from parse_scene_graphs import parse_scene_graphs, get_scene_graph_embedding
from PIL import Image
import matplotlib.pyplot as plt
import argparse
from tensorflow.keras.layers import Input, Dense, LSTM, Embedding, Dropout
from tensorflow.keras.layers import add
from tensorflow.keras.models import  Model, load_model


ap = argparse.ArgumentParser()
ap.add_argument('-i', '--image', required=True, help="Image")
args = vars(ap.parse_args())
img_path = args['image']

def extract_features(filename, model):
        try:
            image = Image.open(filename)
            
        except:
            print("ERROR: Couldn't open image! Make sure the image path and extension is correct")
            image = image.resize((299, 299))
            image = np.array(image)
            if image.shape[2] == 4:
                image = image[..., :3]
            image = np.expand_dims(image, axis=0)
            image = image / 127.5
            image = image - 1.0
            feature = model.predict(image)
            return feature[0]

def word_for_id(integer, tokenizer):
    for word, index in tokenizer.word_index.items():
        if index == integer:
            return word
    return None


def generate_desc(model, tokenizer, fused_feature, max_length):
    in_text = 'start'
    for i in range(max_length):
        sequence = tokenizer.texts_to_sequences([in_text])[0]
        sequence = pad_sequences([sequence], maxlen=max_length)
        pred = model.predict([np.expand_dims(fused_feature, axis=0), sequence], verbose=0)
        pred = np.argmax(pred)
        word = word_for_id(pred, tokenizer)
        if word is None:
            break
        in_text += ' ' + word
        if word == 'end':
            break
    return in_text

def define_model(vocab_size, max_length, fused_dim):
    inputs1 = Input(shape=(fused_dim,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)
    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')
    return model

# --- Fused Model Testing ---
max_length = 32  # or load from training
cnn_features = load(open("features.p", "rb"))
sg_embeddings = load(open("sg_embeddings.p", "rb"))
glove_dict = load_glove_embeddings("glove_vectors.txt", "glove_dict.pkl")
sg_data = parse_scene_graphs("sg_raw.jsonl")
tokenizer = load(open("tokenizer.p", "rb"))
vocab_size = len(tokenizer.word_index) + 1
image_id = os.path.basename(img_path)

# Try to use precomputed features if available
if image_id in cnn_features:
    cnn_feature = cnn_features[image_id][0]
else:
    xception_model = Xception(include_top=False, pooling="avg")
    cnn_feature = extract_features(img_path, xception_model)
sg_feature = sg_embeddings.get(image_id, None)
if sg_feature is None:
    # Try to compute scene graph embedding for test image
    sg_entry = sg_data.get(image_id, None)
    if sg_entry:
        objects = sg_entry['objects']
        relations = sg_entry['relations']
        sg_feature = get_scene_graph_embedding(objects, relations, glove_dict, dim=300)
    else:
        print(f"No scene graph found for {image_id}, using zero vector.")
        sg_feature = np.zeros(300)
fused_feature = np.concatenate([cnn_feature, sg_feature])
# Ensure fused_feature is exactly 2248-dim
expected_dim = 2248
if fused_feature.shape[0] > expected_dim:
    fused_feature = fused_feature[:expected_dim]
elif fused_feature.shape[0] < expected_dim:
    fused_feature = np.pad(fused_feature, (0, expected_dim - fused_feature.shape[0]), 'constant')
fused_dim = fused_feature.shape[0]

model = define_model(vocab_size, max_length, fused_dim)
model.load_weights('models2/best_sg_model.h5')

description = generate_desc(model, tokenizer, fused_feature, max_length)
print("\nGenerated Caption:")
print(description)
img = Image.open(img_path)
plt.imshow(img)
plt.title(description)
plt.axis('off')
plt.show()