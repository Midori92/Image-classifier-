import tensorflow as tf
import os
import numpy as np
from matplotlib import pyplot as plt


#avoir out of memory error
gpus = tf.config.experimental.list_physical_devices("GPU")
for gpu in gpus:
    tf.config.experimental.set_memory_growth(gpu,True)

#print(os.listdir('./data/chat'))
#Load img
tf.keras.utils.image_dataset_from_directory('./data')

print(tf.__version__)