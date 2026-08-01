_base_ = './rtmdet-r-l-3x.py'

custom_imports = dict(
    imports=['mmrotate.hooks'],
    allow_failed_imports=False
)

import os
_checkpoint_path = '/path/to/your/checkpoint.pth'
if os.path.exists(_checkpoint_path):
    checkpoint = _checkpoint_path
else:
    checkpoint = 'https://download.openmmlab.com/mmdetection/v3.0/rtmdet/cspnext_rsb_pretrain/cspnext-tiny_imagenet_600e.pth'  # noqa

model = dict(
    backbone=dict(
        type='mmdet.CSPNeXt2',
        CSPBlock_kernel_size=5,
        deepen_factor=0.167,
        widen_factor=0.375,
        out_indices=(1, 2, 3, 4),
        init_cfg=dict(
            type='Pretrained',
            prefix='backbone.',
            checkpoint=checkpoint
        )
    ),

    neck=dict(
        type='mmdet.CSPNeXtEPPAFPN',
        CSPBlock_kernel_size=5,
        in_channels=[48, 96, 192, 384],
        out_channels=96,
        num_csp_blocks=1
    ),

    bbox_head=dict(
        type='RotatedRTMDetTIDSepBNHead',
        num_classes=10,  # VisDrone has 10 classes
        in_channels=96,
        feat_channels=96,
        exp_on_reg=False,
        share_conv=True,
        use_ts_reg=True,
    ),

    train_cfg=dict(
        assigner=dict(
            type='mmdet.DynamicSoftLabelAssigner2',
            iou_calculator=dict(type='RBboxProbIoU2D'),
            use_iou_cut=True,
            iou_cut_threshold=0.075
        ),
    ),
)

# ------------------------------------------------------------------------------------
work_dir = './work_dirs/rtmdet-r2/visdrone/tiny-3x/test_150epoch'

gpu_num = 1
batch_size = 10

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook', 
        interval=1,  
        save_best='dota/mAP',  
        rule='greater',  
        max_keep_ckpts=3,  
        by_epoch=True,
        save_last=False  
    )
)

custom_hooks = [
    dict(
        type='ModelInfoHook',
        interval=10,  
        mode='train',  
        shape=(1024, 1024)
    )
]

# ------------------------------------------------------------------------------------
train_dataloader = dict(batch_size=batch_size, num_workers=batch_size)
val_dataloader = dict(batch_size=1, num_workers=1)

max_epochs = 150
base_lr = 0.004 / 16

base_lr = (float(batch_size * gpu_num)/8.0) * base_lr

interval = 10

train_cfg = dict(
    type='EpochBasedTrainLoop',
    max_epochs=max_epochs,
    val_interval=interval
)

param_scheduler = [
    dict(
        type='LinearLR',
        start_factor=1.0e-5,
        by_epoch=False,
        begin=0,
        end=1000),
    dict(
        type='CosineAnnealingLR',
        eta_min=base_lr * 0.05,
        begin=max_epochs // 2,
        end=max_epochs,
        T_max=max_epochs // 2,
        by_epoch=True,
        convert_to_iter_based=True),
]

optim_wrapper = dict(
    optimizer=dict(
        type='AdamW', 
        lr=base_lr, 
        weight_decay=0.05*2.325
    )
)

test_dataloader = dict(
    batch_size=1,
    num_workers=1,
    persistent_workers=True,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type='VisDroneDataset',
        data_root='/path/to/your/dataset/',
        ann_file='annotations/test/',
        data_prefix=dict(img_path='images/test/'),
        img_shape=(1024, 1024),
        filter_ignored=True,
        filter_score_zero=True,
        test_mode=True,
        pipeline=[
            dict(type='mmdet.LoadImageFromFile', file_client_args=dict(backend='disk')),
            dict(type='mmdet.Resize', scale=(1024, 1024), keep_ratio=True),
            dict(type='mmdet.LoadAnnotations', with_bbox=True, box_type='qbox'),
            dict(type='ConvertBoxType', box_type_mapping=dict(gt_bboxes='rbox')),
            dict(type='mmdet.Pad', size=(1024, 1024), pad_val=dict(img=(114, 114, 114))),
            dict(type='mmdet.PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
        ]
    )
)
test_evaluator = dict(type='DOTAMetric', metric='mAP', format_only=False)

