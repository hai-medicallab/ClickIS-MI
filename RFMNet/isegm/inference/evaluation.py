import os
from time import time

import numpy as np
import torch
from IPython import get_ipython

from isegm.inference import utils
from isegm.inference.clicker import Clicker

try:
    get_ipython()
    from tqdm import tqdm_notebook as tqdm
except NameError:
    from tqdm import tqdm


def evaluate_dataset(dataset, predictor, **kwargs):
    all_ious = []

    start_time = time()
    # print('77', dataset)

    for index in tqdm(range(len(dataset)), leave=False):
        # print('555', index)
        sample = dataset.get_sample(index)
        # print('555', sample.image.shape)

        for object_id in sample.objects_ids:
            # print('7777777777777', sample.gt_mask(object_id))
            # print('777777777777777', sample.gt_mask(object_id).shape)
            _, sample_ious, _ = evaluate_sample(sample.image, sample.gt_mask(object_id), predictor,
                                                sample_id=index, **kwargs)

            all_ious.append(sample_ious)
    end_time = time()
    elapsed_time = end_time - start_time
    # print(all_ious)
    # 保存all_ious到当前文件夹下
    # filename = 'all_ious.txt'
    # file_path = os.path.join(os.getcwd(), filename)
    # with open(file_path, 'a') as f:
    #     f.write(str(all_ious) + '\n')
    return all_ious, elapsed_time


def evaluate_sample(image, gt_mask, predictor, max_iou_thr,
                    pred_thr=0.49, min_clicks=1, max_clicks=20,
                    sample_id=None, callback=None):

    clicker = Clicker(gt_mask=gt_mask)
    pred_mask = np.zeros_like(gt_mask)
    ious_list = []
    with torch.no_grad():
        predictor.set_input_image(image)

        for click_indx in range(max_clicks):
            clicker.make_next_click(pred_mask)
            # print('7777777777777', clicker)
            # print('777777777777777', clicker.size)
            pred_probs = predictor.get_prediction(clicker)
            pred_mask = pred_probs > pred_thr
            # print('111', pred_probs.shape, pred_mask.shape)

            iou = utils.get_iou(pred_mask, gt_mask)
            ious_list.append(iou)


            if iou >= max_iou_thr and click_indx + 1 >= min_clicks:
                if callback is not None:
                    callback(image, gt_mask, pred_probs, iou,
                            sample_id, click_indx, clicker.clicks_list, True,
                            predictor.zoom_in)
                break

            if callback is not None:
                callback(image, gt_mask, pred_probs, iou,
                         sample_id, click_indx,
                         clicker.clicks_list, False,
                         predictor.zoom_in)

        return clicker.clicks_list, np.array(ious_list, dtype=np.float32), pred_probs
