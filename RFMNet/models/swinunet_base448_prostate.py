from isegm.utils.exp_imports.default import *
import random
from isegm.model.modeling.transformer_helper.cross_entropy_loss import CrossEntropyLoss
from isegm.data.datasets.prostate import prostateDataset
MODEL_NAME = 'swinunet_plainvit_base448'

def main(cfg):

    model, model_cfg = init_model(cfg)
    train(model, cfg, model_cfg)


def init_model(cfg):
    model_cfg = edict()
    model_cfg.crop_size = (448, 448)
    model_cfg.num_max_points = 24

    backbone_params = dict(
        # img_size=448,
        # patch_size=(16, 16),
        # in_chans=3,
        # embed_dim=768,
        # depth=8,  # 12
        # num_heads=4,  # 12
        # mlp_ratio=4,
        # qkv_bias=True,
    )
    # head_params = dict(
    #     # in_channels=[128, 256, 512, 1024],
        # in_channels=[96, 192, 348, 768],
        # in_index=[0, 1, 2, 3],
        # dropout_ratio=0.1,
        # num_classes=2,
    #     # loss_decode=CrossEntropyLoss(),
    #     # align_corners=False,
    #     # upsample=cfg.upsample,
    #     # channels={'x1': 192, 'x2': 96, 'x4': 48}[cfg.upsample],
    #     in_select_index=[0, 1, 2, 3],
    #     in_channels=[96, 192, 348, 768],
    #     out_channels=256,
    #     dropout_ratio=0.1,
    #     num_classes=1,
    #     interpolate_mode='bilinear',
    #     align_corners=True
    # )



    model = SwinformerModel(
        use_disks=True,
        norm_radius=5,
        with_prev_mask=True,
        use_leaky_relu=True,
        use_rgb_conv=True,
        backbone_params=backbone_params,
        # head_params=head_params,
        # random_split=cfg.random_split,
    )

    model.to(cfg.device)

    return model, model_cfg


def train(model, cfg, model_cfg):
    cfg.batch_size = 32 if cfg.batch_size < 1 else cfg.batch_size
    cfg.epochs = 40 if cfg.epochs < 1 else cfg.epochs
    cfg.val_batch_size = cfg.batch_size
    # crop_size = model_cfg.crop_size

    loss_cfg = edict()
    loss_cfg.instance_loss = NormalizedFocalLossSigmoid(alpha=0.5, gamma=2)
    loss_cfg.instance_loss_weight = 1.0

    # train_augmentator = Compose([
    #     UniformRandomResize(scale_range=(0.75, 1.40)),
    #     HorizontalFlip(),
    #     PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0),
    #     RandomCrop(*crop_size),
    #     RandomBrightnessContrast(brightness_limit=(-0.25, 0.25), contrast_limit=(-0.15, 0.4), p=0.75),
    #     RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=0.75)
    # ], p=1.0)
    #
    # val_augmentator = Compose([
    #     PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0),
    #     RandomCrop(*crop_size)
    # ], p=1.0)

    # train_augmentator = Compose([
    #     #UniformRandomResize(scale_range=(0.75, 1.40)),
    #     HorizontalFlip(),
    #     #PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0),
    #     #RandomCrop(*crop_size),
    #     RandomBrightnessContrast(brightness_limit=(-0.25, 0.25), contrast_limit=(-0.15, 0.4), p=0.75),
    #     #RGBShift(r_shift_limit=10, g_shift_limit=10, b_shift_limit=10, p=0.75)
    # ], p=1.0)
    #
    # # val_augmentator = Compose([
    # #     PadIfNeeded(min_height=crop_size[0], min_width=crop_size[1], border_mode=0),
    # #     RandomCrop(*crop_size)
    # # ], p=1.0)

    points_sampler = MultiPointSampler(model_cfg.num_max_points, prob_gamma=0.80,
                                       merge_objects_prob=0.15,
                                       max_num_merged_objects=2)


    trainset = prostateDataset(

        cfg.PROSTATE_PATH,
        split='train',
        # augmentator=train_augmentator,
        min_object_area=100,  # 1000
        # keep_background_prob=0.05,
        keep_background_prob=0.0,
        points_sampler=points_sampler,
        # epoch_len=30000,
        epoch_len=400,  # 3064
        # stuff_prob=0.30,
        copy_paste_prob=0.0,
        image_mix_prob=0.0  # 图像混合的概率
    )


    valset = prostateDataset(

        cfg.PROSTATE_PATH,
        split='val',
        # augmentator=val_augmentator,
        min_object_area=100,
        points_sampler=points_sampler,
        # epoch_len=2000
        epoch_len=23
    )

    optimizer_params = {
        'lr': 5e-5, 'betas': (0.9, 0.999), 'eps': 1e-8,
    }

    lr_scheduler = partial(torch.optim.lr_scheduler.MultiStepLR,
                           milestones=[25, 400], gamma=0.1)
    trainer = ISTrainer(model, cfg, model_cfg, loss_cfg,
                        trainset, valset,
                        optimizer='adam',
                        optimizer_params=optimizer_params,
                        layerwise_decay=cfg.layerwise_decay,
                        lr_scheduler=lr_scheduler,
                        checkpoint_interval=[(0, 1), (50, 1)],
                        # image_dump_interval=30000,
                        image_dump_interval=115,
                        metrics=[AdaptiveIoU()],
                        max_interactive_points=model_cfg.num_max_points,
                        max_num_next_clicks=4)
    trainer.run(num_epochs=cfg.epochs if not cfg.debug else 1, validation=False)
