import string
import numpy as np
from PIL import Image
import time
import os
from pickle import dump,load
import tensorflow as tf
import matplotlib.pyplot as plt
from keras.applications.xception import Xception,preprocess_input
from keras.preprocessing.image import load_img,img_to_array
from tensorflow.keras.preprocessing.sequence import pad_sequences
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.utils import to_categorical,get_file
from keras.layers import add,concatenate
from keras.models import Model,load_model
from keras.layers import Input,Dense,LSTM,Embedding,Dropout

from tqdm import tqdm,tqdm_notebook
tqdm().pandas()


def load_file(filename):
    file=open(filename,'r')
    text=file.read()
    file.close()
    return text


dataset_text = "Flickr8k_text"
dataset_images = "Flickr8k_Dataset/Flicker8k_Dataset"

def load_photos(filename):
    file = load_file(filename)
    photos = file.split("\n")[:-1]
    photos_present = [photo for photo in photos if os.path.exists(os.path.join(dataset_images, photo))]
    return photos_present


def load_clean_descriptions(filename, photos): 
    #loading clean_descriptions
    file = load_file(filename)
    descriptions = {}
    for line in file.split("\n"):
        words = line.split()
        if len(words)<1 :
            continue
        image, image_caption = words[0], words[1:]
        if image in photos:
            if image not in descriptions:
                descriptions[image] = []
            desc = '<start> ' + " ".join(image_caption) + ' <end>'
            descriptions[image].append(desc)
    return descriptions


def load_features(photos):
    #loading all features
    all_features = load(open("features.p","rb"))
    #selecting only needed features
    features = {k:all_features[k] for k in photos}
    return features

def load_sg_embeddings(photos):
    # Load all scene graph embeddings
    all_embeddings = load(open("sg_embeddings.p", "rb"))
    # Select only needed embeddings
    sg_embeds = {k: all_embeddings[k] for k in photos if k in all_embeddings}
    return sg_embeds

def fuse_features(cnn_features, sg_embeddings):
    fused = {}
    for k in cnn_features:
        if k in sg_embeddings:
            fused[k] = np.concatenate([cnn_features[k][0], sg_embeddings[k].flatten()])

    return fused


filename = dataset_text + "/Flickr_8k.trainImages.txt"
train_imgs = load_photos(filename)
train_descriptions = load_clean_descriptions("descriptions.txt", train_imgs)
train_cnn_features = load_features(train_imgs)
train_sg_embeddings = load_sg_embeddings(train_imgs)

# Fuse features
train_features = fuse_features(train_cnn_features, train_sg_embeddings)

# Filter out any images with incorrect fused feature shape
expected_dim = 2248
train_features = {k: v for k, v in train_features.items() if v.shape[0] == expected_dim}

def dict_to_list(descriptions):
    all_desc = []
    for key in descriptions.keys():
        [all_desc.append(d) for d in descriptions[key]]
    return all_desc

def create_tokenizer(descriptions):
    desc_list = dict_to_list(descriptions)
    tokenizer = Tokenizer()
    tokenizer.fit_on_texts(desc_list)
    return tokenizer

tokenizer = create_tokenizer(train_descriptions)
dump(tokenizer, open('tokenizer.p', 'wb'))
vocab_size = len(tokenizer.word_index) + 1
print(vocab_size)

def max_length(descriptions):
    desc_list = dict_to_list(descriptions)
    return max(len(d.split()) for d in desc_list)
    
max_length = max_length(train_descriptions)
print(max_length)


def data_generator(descriptions, features, tokenizer, max_length, fused_dim):
    def generator():
        while True:
            for key, description_list in descriptions.items():
                if key not in features:
                    continue  # Skip missing features
                feature = features[key]  # fused feature vector
                input_image, input_sequence, output_word = create_sequences(tokenizer, max_length, description_list, feature)
                for i in range(len(input_image)):
                    yield {'input_1': input_image[i], 'input_2': input_sequence[i]}, output_word[i]
    output_signature = (
        {
            'input_1': tf.TensorSpec(shape=(fused_dim,), dtype=tf.float32),
            'input_2': tf.TensorSpec(shape=(max_length,), dtype=tf.int32)
        },
        tf.TensorSpec(shape=(vocab_size,), dtype=tf.float32)
    )
    dataset = tf.data.Dataset.from_generator(
        generator,
        output_signature=output_signature
    )
    return dataset.batch(32)

def create_sequences(tokenizer, max_length, desc_list, feature):
    X1, X2, y = list(), list(), list()
    # walk through each description for the image
    for desc in desc_list:
        # encode the sequence
        seq = tokenizer.texts_to_sequences([desc])[0]
        # split one sequence into multiple X,y pairs
        for i in range(1, len(seq)):
            # split into input and output pair
            in_seq, out_seq = seq[:i], seq[i]
            # pad input sequence
            in_seq = pad_sequences([in_seq], maxlen=max_length)[0]
            # encode output sequence
            out_seq = to_categorical([out_seq], num_classes=vocab_size)[0]
            # store
            X1.append(feature)
            X2.append(in_seq)
            y.append(out_seq)
    return np.array(X1), np.array(X2), np.array(y)

#You can check the shape of the input and output for your model
# Determine fused feature dimension
fused_dim = next(iter(train_features.values())).shape[0]

# Now build dataset
dataset = data_generator(train_descriptions, train_features, tokenizer, max_length, fused_dim)
for (a, b) in dataset.take(1):
    print(a['input_1'].shape, a['input_2'].shape, b.shape)
    break

from keras.utils import plot_model


def define_model(vocab_size, max_length, fused_dim):
    # features from the fused vector squeezed from fused_dim to 256 nodes
    inputs1 = Input(shape=(fused_dim,), name='input_1')
    fe1 = Dropout(0.5)(inputs1)
    fe2 = Dense(256, activation='relu')(fe1)

    # LSTM sequence model
    inputs2 = Input(shape=(max_length,), name='input_2')
    se1 = Embedding(vocab_size, 256, mask_zero=True)(inputs2)
    se2 = Dropout(0.5)(se1)
    se3 = LSTM(256)(se2)

    # Merging both models
    decoder1 = add([fe2, se3])
    decoder2 = Dense(256, activation='relu')(decoder1)
    outputs = Dense(vocab_size, activation='softmax')(decoder2)

    # tie it together [image, seq] [word]
    model = Model(inputs=[inputs1, inputs2], outputs=outputs)
    model.compile(loss='categorical_crossentropy', optimizer='adam')

    # summarize model
    print(model.summary())

    return model



# train our model
print('Dataset: ', len(train_imgs))
print('Descriptions: train=', len(train_descriptions))
print('Photos: train=', len(train_features))
print('Vocabulary Size:', vocab_size)
print('Description Length: ', max_length)

model = define_model(vocab_size, max_length, fused_dim)
epochs = 10

def get_steps_per_epoch(train_descriptions):
    total_sequences = 0
    for img_captions in train_descriptions.values():
        for caption in img_captions:
            words = caption.split()
            total_sequences += len(words) - 1
    # Ensure at least 1 step, even if sequences < batch_size
    return max(1, total_sequences // 32)

# Update training loop
steps = get_steps_per_epoch(train_descriptions)

# making a directory models to save our models
from tensorflow.keras.callbacks import ModelCheckpoint

# Create a folder to save checkpoints
os.makedirs("models2", exist_ok=True)

# Define checkpoint callback
# ... existing code ...
checkpoint = ModelCheckpoint(
    "models2/best_sg_model.h5",
    save_best_only=True,
    monitor="loss",        # changed from val_loss
    mode="min",
    verbose=1
)

history = model.fit(
    dataset,
    epochs=epochs,
    steps_per_epoch=steps,
    callbacks=[checkpoint],
    verbose=1
)