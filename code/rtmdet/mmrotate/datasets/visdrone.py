# Copyright (c) OpenMMLab. All rights reserved.
import glob
import os.path as osp
from typing import List, Tuple

from mmengine.dataset import BaseDataset

from mmrotate.registry import DATASETS


@DATASETS.register_module()
class VisDroneDataset(BaseDataset):
    """VisDrone2019 dataset for detection.

    Note: ``ann_file`` in VisDroneDataset is different from the BaseDataset.
    In BaseDataset, it is the path of an annotation file. In VisDroneDataset,
    it is the path of a folder containing TXT files.

    VisDrone annotation format (per line):
    <bbox_left>,<bbox_top>,<bbox_width>,<bbox_height>,<score>,<object_category>,<truncation>,<occlusion>

    We convert horizontal boxes to rotated boxes (8 points) for rotation detection.

    Args:
        img_shape (tuple[int]): The shape of images. Defaults to (1024, 1024).
        filter_ignored (bool): Whether to filter ignored regions (category 0) and 
            others (category 11). Defaults to True.
        filter_score_zero (bool): Whether to filter boxes with score <= 0. 
            Defaults to True.
    """

    METAINFO = {
        'classes':
        ('ignored-regions', 'pedestrian', 'people', 'bicycle', 'car', 'van',
         'truck', 'tricycle', 'awning-tricycle', 'bus', 'motor', 'others'),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(0, 0, 0), (165, 42, 42), (189, 183, 107), (0, 255, 0),
                   (255, 0, 0), (138, 43, 226), (255, 128, 0), (255, 0, 255),
                   (0, 255, 255), (255, 193, 193), (0, 51, 153), (255, 250, 205)]
    }

    def __init__(self,
                 img_shape: Tuple[int, int] = (1024, 1024),
                 filter_ignored: bool = True,
                 filter_score_zero: bool = True,
                 **kwargs) -> None:
        self.img_shape = img_shape
        self.filter_ignored = filter_ignored
        self.filter_score_zero = filter_score_zero
        super().__init__(**kwargs)
        # Update _metainfo classes based on filter_ignored
        # Note: BaseDataset copies METAINFO to _metainfo in __init__, so we need to update _metainfo
        if self.filter_ignored:
            # Only use categories 1-10 (pedestrian to motor)
            self._metainfo['classes'] = self.METAINFO['classes'][1:11]
        # else: use all 12 classes (already in _metainfo)

    def _hbox_to_rbox_8points(self, x: float, y: float, w: float, h: float) -> List[float]:
        """Convert horizontal box (x, y, w, h) to rotated box with 8 points.
        
        Args:
            x: left coordinate
            y: top coordinate
            w: width
            h: height
            
        Returns:
            List[float]: 8 points [x1, y1, x2, y2, x3, y3, x4, y4]
        """
        x1, y1 = x, y
        x2, y2 = x + w, y
        x3, y3 = x + w, y + h
        x4, y4 = x, y + h
        return [x1, y1, x2, y2, x3, y3, x4, y4]

    def load_data_list(self) -> List[dict]:
        """Load annotations from annotation files.
        
        Returns:
            List[dict]: A list of annotation.
        """
        # VisDrone uses categories 1-10 (excluding 0 and 11)
        # Map to 0-9 for model training
        if self.filter_ignored:
            # Only use categories 1-10, map to 0-9
            cls_map = {i: i - 1 for i in range(1, 11)}
            valid_classes = set(range(1, 11))
        else:
            # Use all categories 0-11, map to 0-11
            cls_map = {i: i for i in range(12)}
            valid_classes = set(range(12))
        
        data_list = []
        if self.ann_file == '':
            # If no annotation file specified, create empty annotations
            img_files = glob.glob(
                osp.join(self.data_prefix['img_path'], '*.jpg'))
            for img_path in img_files:
                data_info = {}
                data_info['img_path'] = img_path
                img_name = osp.split(img_path)[1]
                data_info['file_name'] = img_name
                img_id = osp.splitext(img_name)[0]
                data_info['img_id'] = img_id
                data_info['height'] = self.img_shape[0]
                data_info['width'] = self.img_shape[1]

                instance = dict(bbox=[], bbox_label=[], ignore_flag=0)
                data_info['instances'] = [instance]
                data_list.append(data_info)

            return data_list
        else:
            # Load from annotation directory
            txt_files = glob.glob(osp.join(self.ann_file, '*.txt'))
            if len(txt_files) == 0:
                raise ValueError('There is no txt file in '
                                 f'{self.ann_file}')
            
            for txt_file in txt_files:
                data_info = {}
                img_id = osp.splitext(osp.split(txt_file)[1])[0]
                data_info['img_id'] = img_id
                img_name = img_id + '.jpg'
                data_info['file_name'] = img_name
                data_info['img_path'] = osp.join(self.data_prefix['img_path'],
                                                 img_name)
                
                # Try to get image size, use default if failed
                try:
                    from PIL import Image
                    with Image.open(data_info['img_path']) as img:
                        img_width, img_height = img.size
                except Exception:
                    img_width, img_height = self.img_shape[1], self.img_shape[0]
                
                data_info['height'] = img_height
                data_info['width'] = img_width

                instances = []
                with open(txt_file, 'r') as f:
                    for line in f:
                        line = line.strip()
                        if not line:
                            continue
                        
                        parts = line.split(',')
                        if len(parts) < 6:
                            continue
                        
                        try:
                            x = float(parts[0])
                            y = float(parts[1])
                            w = float(parts[2])
                            h = float(parts[3])
                            score = float(parts[4])
                            category = int(float(parts[5]))
                        except (ValueError, IndexError):
                            continue
                        
                        # Filter by score
                        if self.filter_score_zero and score <= 0:
                            continue
                        
                        # Filter by category
                        if category not in valid_classes:
                            continue
                        
                        # Clamp coordinates to image boundaries
                        x = max(0, min(x, img_width - 1))
                        y = max(0, min(y, img_height - 1))
                        w = max(1, min(w, img_width - x))
                        h = max(1, min(h, img_height - y))
                        
                        # Skip too small boxes
                        if w < 2 or h < 2:
                            continue
                        
                        # Convert horizontal box to rotated box (8 points)
                        bbox_8points = self._hbox_to_rbox_8points(x, y, w, h)
                        
                        instance = {}
                        instance['bbox'] = bbox_8points
                        instance['bbox_label'] = cls_map[category]
                        instance['ignore_flag'] = 0
                        instances.append(instance)
                
                data_info['instances'] = instances
                data_list.append(data_info)

            return data_list

    def filter_data(self) -> List[dict]:
        """Filter annotations according to filter_cfg.

        Returns:
            List[dict]: Filtered results.
        """
        if self.test_mode:
            return self.data_list

        filter_empty_gt = self.filter_cfg.get('filter_empty_gt', False) \
            if self.filter_cfg is not None else False

        valid_data_infos = []
        for i, data_info in enumerate(self.data_list):
            if filter_empty_gt and len(data_info['instances']) == 0:
                continue
            valid_data_infos.append(data_info)

        return valid_data_infos

    def get_cat_ids(self, idx: int) -> List[int]:
        """Get VisDrone category ids by index.

        Args:
            idx (int): Index of data.
        Returns:
            List[int]: All categories in the image of specified index.
        """

        instances = self.get_data_info(idx)['instances']
        return [instance['bbox_label'] for instance in instances]

