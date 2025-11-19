from pathlib import Path
import pickle
import random
import numpy as np
import json
import cv2
from copy import deepcopy
from isegm.data.base import ISDataset
from isegm.data.sample import DSample


class GrabCutDataset1(ISDataset):
    def __init__(self, dataset_path, split='train', stuff_prob=0.0,
                 allow_list_name=None, **kwargs):
        super(GrabCutDataset1, self).__init__(**kwargs)
        dataset_path = Path(dataset_path)
        self._split_path = dataset_path / split
        self.split = split
        self._images_path = self._split_path / 'images'
        self._masks_path = self._split_path / 'masks'
        self.stuff_prob = stuff_prob

        self.dataset_samples = sorted([
            (int(filename.stem), filename)
            for filename in self._masks_path.glob('*.bmp')
        ])

        if allow_list_name is not None:
            allow_list_path = self._split_path / allow_list_name
            with open(allow_list_path, 'r') as f:
                allow_images_ids = json.load(f)
            allow_images_ids = set(allow_images_ids)

            self.dataset_samples = [
                sample for sample in self.dataset_samples
                if sample[0] in allow_images_ids
            ]

    def get_sample(self, index) -> DSample:
        image_id, sample = self.dataset_samples[index]
        image_path = self._images_path / f'{image_id}.jpg'

        image = cv2.imread(str(image_path))
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)

        masks_files = self._masks_path / f'{image_id}.bmp'
        print('wwwwwwwwwwwwwwwww', masks_files)
        # print('wwww', index)
        # masks_files = [f for f in self._masks_path.iterdir() if f.suffix =='.bmp']
        # masks_files.sort(key=lambda x: int(x.stem))
        # print('wwwwwww', type(masks_files)) #('isegm_datasets/GrabCut2/train/masks/21077.bmp'),

        layers = []
        for masks_file in str(masks_files):
            layer = [cv2.imread(masks_file, cv2.IMREAD_UNCHANGED)]
            layers.append(layer)
            print('33333333', layers[2:5])

        # layers = []
        # masks_file = []
        # for masks_char in str(masks_files):
        #     mask_img = cv2.imread(masks_file, cv2.IMREAD_UNCHANGED)
        #     layers.append(mask_img)
        # layers = [cv2.imread(masks_file, cv2.IMREAD_UNCHANGED) for masks_file in masks_files]

        #
        # layers = cv2.imread(str(masks_files), cv2.IMREAD_UNCHANGED)
        # nn = []
        # nn.append(layers)
        # print(nn)
        # layers = np.stack(nn)
        #layers = np.squeeze(layers, axis=0)
        print(layers.shape)




        instances_info = deepcopy(sample['hierarchy'])
        for inst_id, inst_info in list(instances_info.items()):
            if inst_info is None:
                inst_info = {'children': [], 'parent': None, 'node_level': 0}
                instances_info[inst_id] = inst_info,


        if self.stuff_prob > 0 and random.random() < self.stuff_prob:
            num_masks = layers.shape[2]
            for inst_id in range(sample['num_instance_masks'], num_masks):
                instances_info[inst_id] = {
                    'mapping': inst_id,
                    'parent': None,
                    'children': []
                }
        else:
            for inst_id in range(sample['num_instance_masks'], layers.shape[2]):
                mask_id = inst_id
                layers[:, :, inst_id][layers[:, :, inst_id] == mask_id] = 0

        return DSample(image, layers, objects=instances_info)


