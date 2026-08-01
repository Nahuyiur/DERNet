# Copyright (c) OpenMMLab. All rights reserved.
from .dior import DIORDataset  # noqa: F401, F403
from .dota import DOTAv2Dataset  # noqa: F401, F403
from .dota import DOTADataset, DOTAv15Dataset
from .dotav1 import DOTAv1Dataset  # noqa: F401, F403
from .hrsc import HRSCDataset  # noqa: F401, F403
from .tinyperson import TinyPersonDataset  # noqa: F401, F403
from .transforms import *  # noqa: F401, F403
from .uavdt import UAVDTDataset  # noqa: F401, F403
from .visdrone import VisDroneDataset  # noqa: F401, F403

__all__ = [
    'DOTADataset', 'DOTAv15Dataset', 'DOTAv2Dataset', 'DOTAv1Dataset',
    'HRSCDataset', 'DIORDataset', 'VisDroneDataset', 'TinyPersonDataset',
    'UAVDTDataset'
]
