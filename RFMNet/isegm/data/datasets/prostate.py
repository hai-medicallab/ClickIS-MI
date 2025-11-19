from pathlib import Path
import random

import cv2
import numpy as np
from matplotlib.pyplot import imshow

from isegm.data.base import ISDataset
from isegm.data.sample import DSample


class prostateDataset(ISDataset):
    def __init__(self, dataset_path, split='val',
                 # def __init__(self, dataset_path, split='train',
                 images_dir_name='images', masks_dir_name='masks',
                 **kwargs):
        super(prostateDataset, self).__init__(**kwargs)

        self.dataset_path = Path(dataset_path)
        self.split = split
        self._images_path = self.dataset_path / split / images_dir_name
        self._insts_path = self.dataset_path / split / masks_dir_name
        # self.dataset_samples = sorted([
        #     (int(filename.stem), filename)
        #     for filename in self._insts_path.glob('*.bmp')#(388034, PosixPath
        #     ('isegm_datasets/GrabCut2/train/masks/388034.bmp'))
        # ])
        self.dataset_samples = [x.name for x in sorted(self._images_path.glob('*.*'))]  # 388026.jpg
        self._masks_paths = {x.stem: x for x in self._insts_path.glob('*.*')}

    def get_sample(self, index) -> DSample:
        image_name = self.dataset_samples[index]
        image_path = self._images_path / image_name  # isegm_datasets/GrabCut2/train/images/388032.jpg

        mask_path = self._masks_paths[image_name.split('.')[0]]  # isegm_datasets/GrabCut2/train/masks/388032.bmp
        # print('2222', image_path)
        # print('333332', mask_path)

        image = cv2.imread(str(image_path))
        # cv2.imshow("image", image)
        # cv2.waitKey(0)
        # cv2.destroyAllWindows()
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        # print('2223332', image.shape)
        # instances_mask = cv2.imread(str(mask_path))[:, :, 0].astype(np.int32)
        # #原来的读取rgb有可能有问题，因为我们的数据集是灰度格式的。

        # instances_mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)
        # instances_mask = cv2.cvtColor(instances_mask, cv2.COLOR_GRAY2BGR)
        # instances_mask = instances_mask[:, :, 0].astype(np.int32)
        instances_mask = cv2.imread(str(mask_path))[:, :, 0].astype(np.int32)
        # print('33333', instances_mask.shape)

        instances_mask[instances_mask <= 128] = 0
        instances_mask[instances_mask > 128] = 1

        aa = DSample(image, instances_mask, objects_ids=[1], ignore_ids=[-1], sample_id=index)
        # print('aaaaa', aa)
        return aa
