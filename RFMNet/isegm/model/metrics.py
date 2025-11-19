import torch
import numpy as np
from scipy.spatial import distance
from  medpy import metric
from isegm.utils import misc


class TrainMetric(object):
    def __init__(self, pred_outputs, gt_outputs):
        self.pred_outputs = pred_outputs
        self.gt_outputs = gt_outputs

    def update(self, *args, **kwargs):
        raise NotImplementedError

    def get_epoch_value(self):
        raise NotImplementedError

    def reset_epoch_stats(self):
        raise NotImplementedError

    def log_states(self, sw, tag_prefix, global_step):
        pass

    @property
    def name(self):
        return type(self).__name__



class AdaptiveIoU(TrainMetric):
    def __init__(self, init_thresh=0.4, thresh_step=0.025, thresh_beta=0.99, iou_beta=0.9,
                 ignore_label=-1, from_logits=True,
                 pred_output='instances', gt_output='instances'):
        super().__init__(pred_outputs=(pred_output,), gt_outputs=(gt_output,))
        self._ignore_label = ignore_label
        self._from_logits = from_logits
        self._iou_thresh = init_thresh
        self._thresh_step = thresh_step
        self._thresh_beta = thresh_beta
        self._iou_beta = iou_beta
        self._ema_iou = 0.0
        self._epoch_iou_sum = 0.0
        self._epoch_batch_count = 0




    def update(self, pred, gt):
        gt_mask = gt > 0.5
        if self._from_logits:
            pred = torch.sigmoid(pred)

        gt_mask_area = torch.sum(gt_mask, dim=(1, 2)).detach().cpu().numpy()
        if np.all(gt_mask_area == 0):
            return

        ignore_mask = gt == self._ignore_label
        max_iou = _compute_iou(pred > self._iou_thresh, gt_mask, ignore_mask).mean()
        best_thresh = self._iou_thresh
        for t in [best_thresh - self._thresh_step, best_thresh + self._thresh_step]:
            temp_iou = _compute_iou(pred > t, gt_mask, ignore_mask).mean()
            if temp_iou > max_iou:
                max_iou = temp_iou
                best_thresh = t

        self._iou_thresh = self._thresh_beta * self._iou_thresh + (1 - self._thresh_beta) * best_thresh
        self._ema_iou = self._iou_beta * self._ema_iou + (1 - self._iou_beta) * max_iou
        self._epoch_iou_sum += max_iou
        self._epoch_batch_count += 1

    def get_epoch_value(self):
        if self._epoch_batch_count > 0:
            return self._epoch_iou_sum / self._epoch_batch_count
        else:
            return 0.0

    def reset_epoch_stats(self):
        self._epoch_iou_sum = 0.0
        self._epoch_batch_count = 0

    def log_states(self, sw, tag_prefix, global_step):
        sw.add_scalar(tag=tag_prefix + '_ema_iou', value=self._ema_iou, global_step=global_step)
        sw.add_scalar(tag=tag_prefix + '_iou_thresh', value=self._iou_thresh, global_step=global_step)


    @property
    def iou_thresh(self):
        return self._iou_thresh


# pixel_acc_list = []
# hausdorff_dist_list = []
# assd_dist_list = []
# count = 0
#
# def save_file(average_assd_dist, average_hausdorff_dist, average_pixel_acc):
#     with open("results.txt", "a") as file:
#         file.write("PA: " + str(average_pixel_acc) + "\n")
#         file.write("HD: " + str(average_hausdorff_dist) + "\n")
#         file.write("ASSD: " + str(average_assd_dist) + "\n")
#         file.write("\n")
def _compute_iou(pred_mask, gt_mask, ignore_mask=None, keep_ignore=False):
    global count
    if ignore_mask is not None:
        pred_mask = torch.where(ignore_mask, torch.zeros_like(pred_mask), pred_mask)

    reduction_dims = misc.get_dims_with_exclusion(gt_mask.dim(), 0)
    union = torch.mean((pred_mask | gt_mask).float(), dim=reduction_dims).detach().cpu().numpy()
    intersection = torch.mean((pred_mask & gt_mask).float(), dim=reduction_dims).detach().cpu().numpy()
    nonzero = union > 0

    iou = intersection[nonzero] / union[nonzero]
    # # Calculate pixel accuracy
    # pred_output = pred_mask > 0.5
    # gt_output = gt_mask > 0.5
    # if torch.all(~pred_output) or torch.all(~gt_output):
    #     pixel_acc = 0
    #     hd = 0
    #     assd = 0
    # else:
    #     pixel_acc = torch.sum(pred_output == gt_output).item() / torch.numel(pred_output)

    #     pred_output_coords = pred_output.cpu().numpy().astype(bool)
    #     gt_output_coords = gt_output.cpu().numpy().astype(bool)
    #     # print(pred_output_coords)
    #     # print(gt_output_coords)
    #
    #     assd = metric.binary.assd(pred_output_coords, gt_output_coords)
    #     hd = assd * 3.5449
    # # 保存 pixel_acc 和 hausdorff_dist 的值到列表中
    # pixel_acc_list.append(pixel_acc)
    # hausdorff_dist_list.append(hd)
    # assd_dist_list.append(assd)
    #
    # count += 1
    #
    # if count % 1000 == 0:
    # # if count % 1 == 0:
    # # 计算所有 pixel_acc 和 hausdorff_dist 的平均值
    #     average_pixel_acc = np.mean(pixel_acc_list)
    #     average_hausdorff_dist = np.mean(hausdorff_dist_list)
    #     average_assd_dist = np.mean(assd_dist_list)
    #     print("PA:", average_pixel_acc)
    #     print("HD:", average_hausdorff_dist)
    #     print("ASSD:", average_assd_dist)
    #     save_file(average_assd_dist, average_hausdorff_dist, average_pixel_acc)
    if not keep_ignore:
        return iou
    else:
        result = np.full_like(intersection, -1)
        result[nonzero] = iou
    return iou

