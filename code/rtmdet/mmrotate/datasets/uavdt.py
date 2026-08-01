# Copyright (c) OpenMMLab. All rights reserved.
import glob
import os.path as osp
from typing import List, Tuple

from mmengine.dataset import BaseDataset

from mmrotate.registry import DATASETS


@DATASETS.register_module()
class UAVDTDataset(BaseDataset):
    """UAVDT dataset for detection.

    Note: ``ann_file`` in UAVDTDataset is different from the BaseDataset.
    In BaseDataset, it is the path of an annotation file. In UAVDTDataset,
    it is the path of a folder containing TXT files.

    UAVDT annotation format (YOLO format, per line):
    <class_id> <x_center> <y_center> <width> <height>
    All values are normalized (0-1).

    We convert horizontal boxes to rotated boxes (8 points) for rotation detection.

    Args:
        img_shape (tuple[int]): The shape of images. Defaults to (1024, 1024).
    """

    METAINFO = {
        'classes': ('Car', 'Truck', 'Bus'),
        # palette is a list of color tuples, which is used for visualization.
        'palette': [(255, 0, 0), (0, 255, 0), (0, 0, 255)]
    }

    def __init__(self,
                 img_shape: Tuple[int, int] = (1024, 1024),
                 **kwargs) -> None:
        self.img_shape = img_shape
        super().__init__(**kwargs)

    def _yolo_to_hbox(self, x_center: float, y_center: float, 
                      width: float, height: float,
                      img_width: int, img_height: int) -> Tuple[float, float, float, float]:
        """Convert YOLO format (normalized center, width, height) to horizontal box (x, y, w, h).
        
        Args:
            x_center: normalized x center (0-1)
            y_center: normalized y center (0-1)
            width: normalized width (0-1)
            height: normalized height (0-1)
            img_width: image width in pixels
            img_height: image height in pixels
            
        Returns:
            Tuple[float, float, float, float]: (x, y, w, h) in pixel coordinates
        """
        x_center_px = x_center * img_width
        y_center_px = y_center * img_height
        w_px = width * img_width
        h_px = height * img_height
        
        x = x_center_px - w_px / 2.0
        y = y_center_px - h_px / 2.0
        
        return (x, y, w_px, h_px)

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
                    # Try to match without the .rf.* suffix
                    img_id_base = img_id.split('.rf.')[0] if '.rf.' in img_id else img_id
                    for ext in ['.jpg', '.png', '.JPG', '.PNG']:
                        potential_img = osp.join(self.data_prefix['img_path'], img_id_base + ext)
                        if osp.exists(potential_img):
                            img_name = osp.split(potential_img)[1]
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
                        if len(parts) < 5:
                            continue
                        
                        try:
                            class_id = int(float(parts[0]))
                            x_center = float(parts[1])
                            y_center = float(parts[2])
                            width = float(parts[3])
                            height = float(parts[4])
                        except (ValueError, IndexError):
                            continue
                        
                        # Validate normalized values
                        if not (0 <= x_center <= 1 and 0 <= y_center <= 1 and 
                                0 <= width <= 1 and 0 <= height <= 1):
                            continue
                        
                        # Convert YOLO format to pixel coordinates
                        x, y, w, h = self._yolo_to_hbox(
                            x_center, y_center, width, height, img_width, img_height)
                        
                        # Clamp coordinates to image boundaries
                        x = max(0, min(x, img_width - 1))
                        y = max(0, min(y, img_height - 1))
                        w = max(1, min(w, img_width - x))
                        h = max(1, min(h, img_height - y))
                        
                        # Skip too small boxes
                        if w < 2 or h < 2:
                            continue
                        
                        # Validate class_id (UAVDT has 3 classes: 0, 1, 2)
                        if class_id < 0 or class_id >= len(self.METAINFO['classes']):
                            continue
                        
                        # Convert horizontal box to rotated box (8 points)
                        bbox_8points = self._hbox_to_rbox_8points(x, y, w, h)
                        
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
        """Get UAVDT category ids by index.

        Args:
            idx (int): Index of data.
        Returns:
            List[int]: All categories in the image of specified index.
        """

        instances = self.get_data_info(idx)['instances']
        return [instance['bbox_label'] for instance in instances]
