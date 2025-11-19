from pathlib import Path
import pickle
import random
import numpy as np
import json
import cv2
from copy import deepcopy
from isegm.data.base import ISDataset
from isegm.data.sample import DSample



packed_masks_path = '/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/LVIS/train/masks/000000000036.pickle'
with open(packed_masks_path, 'rb') as f:
    encoded_layers, objs_mapping = pickle.load(f)
    print('wwwww', [encoded_layers])
    print('qqqq', [objs_mapping])
    layers = [cv2.imdecode(x, cv2.IMREAD_UNCHANGED) for x in encoded_layers]
    print('333', layers)
    print('4444', len(layers))
    print('wwwwwwwwwwwwwwwww', layers[0].shape)

    # layers = [cv2.imdecode(x, cv2.IMREAD_UNCHANGED) for x in encoded_layers]
    # layers = np.stack(layers, axis=2)
    # print(layers.shape) #(428, 640, 3)


# masks_files = '/home/zoujie/CFR-ICL-Interactive-Segmentation-main/isegm_datasets/GrabCut2/train/images/21077.jpg'
#
# layers = []
#
# mask = cv2.imread(str(masks_files), cv2.IMREAD_UNCHANGED)
# layers.append(mask)
#
# layers = np.stack(layers)
# print(layers.shape)#(1, 321, 481, 3)
# layers = np.squeeze(layers, axis=0)
# print(layers.shape)#(321, 481, 3)