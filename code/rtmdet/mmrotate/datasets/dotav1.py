# Copyright (c) OpenMMLab. All rights reserved.
import glob
import os.path as osp
from typing import List, Tuple

from mmengine.dataset import BaseDataset

from mmrotate.registry import DATASETS


@DATASETS.register_module()
class DOTAv1Dataset(BaseDataset):
    """DOTA v1.0 dataset for detection with YOLO rotated box format.

    Note: ``ann_file`` in DOTAv1Dataset is different from the BaseDataset.
    In BaseDataset, it is the path of an annotation file. In DOTAv1Dataset,
    it is the path of a folder containing TXT files.

    DOTA v1.0 annotation format (YOLO rotated box format, per line):
    <class_id> <x1> <y1> <x2> <y2> <x3> <y3> <x4> <y4>
    All values are normalized (0-1), where (x1, y1), (x2, y2), (x3, y3), (x4, y4)
    are the four vertices of the rotated bounding box.

    Args:
        img_shape (tuple[int]): The shape of images. Defaults to (1024, 1024).
    """

    METAINFO = {
        'classes': (
            'plane', 'ship', 'storage-tank', 'baseball-diamond', 'tennis-court',
            'basketball-court', 'ground-track-field', 'harbor', 'bridge',
            'large-vehicle', 'small-vehicle', 'helicopter', 'roundabout',
            'soccer-ball-field', 'swimming-pool'
        ),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [
            (165, 42, 42), (189, 183, 107), (0, 255, 0), (255, 0, 0),
            (138, 43, 226), (255, 128, 0), (255, 0, 255), (0, 255, 255),
            (255, 193, 193), (0, 51, 153), (255, 250, 205), (0, 139, 139),
            (255, 255, 0), (147, 116, 116), (0, 0, 255)
        ]
    }

    def __init__(self,
                 img_shape: Tuple[int, int] = (1024, 1024),
                 **kwargs) -> None:
        self.img_shape = img_shape
        super().__init__(**kwargs)

    def load_data_list(self) -> List[dict]:
        """Load annotations from annotation files.
        
        Returns:
            List[dict]: A list of annotation.
        """
        data_list = []
        if self.ann_file == '':
            # If no annotation file specified, create empty annotations
            img_files = glob.glob(
                osp.join(self.data_prefix['img_path'], '*.jpg'))
            img_files.extend(glob.glob(
                osp.join(self.data_prefix['img_path'], '*.png')))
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
                
                # Try to find corresponding image file
                img_name = None
                for ext in ['.jpg', '.png', '.JPG', '.PNG']:
                    potential_img = osp.join(self.data_prefix['img_path'], img_id + ext)
                    if osp.exists(potential_img):
                        img_name = img_id + ext
                        break
                
                if img_name is None:
                    continue
                
                data_info['file_name'] = img_name
                data_info['img_path'] = osp.join(self.data_prefix['img_path'], img_name)
                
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
                        
                        parts = line.split()
                        if len(parts) < 9:  # class_id + 8 coordinates
                            continue
                        
                        try:
                            class_id = int(float(parts[0]))
                            # Read 8 normalized coordinates
                            x1 = float(parts[1])
                            y1 = float(parts[2])
                            x2 = float(parts[3])
                            y2 = float(parts[4])
                            x3 = float(parts[5])
                            y3 = float(parts[6])
                            x4 = float(parts[7])
                            y4 = float(parts[8])
                        except (ValueError, IndexError):
                            continue
                        
                        # Validate normalized values
                        coords = [x1, y1, x2, y2, x3, y3, x4, y4]
                        if not all(0 <= coord <= 1 for coord in coords):
                            continue
                        
                        # Convert normalized coordinates to pixel coordinates
                        bbox_8points = [
                            x1 * img_width, y1 * img_height,
                            x2 * img_width, y2 * img_height,
                            x3 * img_width, y3 * img_height,
                            x4 * img_width, y4 * img_height
                        ]
                        
                        # Clamp coordinates to image boundaries
                        for i in range(0, 8, 2):
                            bbox_8points[i] = max(0, min(bbox_8points[i], img_width - 1))
                            bbox_8points[i + 1] = max(0, min(bbox_8points[i + 1], img_height - 1))
                        
                        # Calculate bounding box size for filtering small boxes
                        x_coords = [bbox_8points[i] for i in range(0, 8, 2)]
                        y_coords = [bbox_8points[i + 1] for i in range(0, 8, 2)]
                        w = max(x_coords) - min(x_coords)
                        h = max(y_coords) - min(y_coords)
                        
                        # Skip too small boxes
                        if w < 2 or h < 2:
                            continue
                        
                        # Validate class_id (DOTA has 15 classes: 0-14)
                        if class_id < 0 or class_id >= len(self.METAINFO['classes']):
                            continue
                        
                        instance = {}
                        instance['bbox'] = bbox_8points
                        instance['bbox_label'] = class_id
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
        """Get DOTA v1.0 category ids by index.

        Args:
            idx (int): Index of data.
        Returns:
            List[int]: All categories in the image of specified index.
        """

        instances = self.get_data_info(idx)['instances']
        return [instance['bbox_label'] for instance in instances]

