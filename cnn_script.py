import tensorflow as tf
import os
import numpy as np
from matplotlib import pyplot as plt
import cv2 as cv


#avoir out of memory error
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu,True)

#Load img

data = tf.keras.utils.image_dataset_from_directory('./data')
data_iterator = data.as_numpy_iterator()
batch = data_iterator.next()
print(len(batch))

fig, ax = plt.subplots(ncols=4, figsize=(20,20))
for idx, img in enumerate(batch[0][:4]):
    ax[idx].imshow(img.astype(int))
    ax[idx].title.set_text(batch[1][idx])

