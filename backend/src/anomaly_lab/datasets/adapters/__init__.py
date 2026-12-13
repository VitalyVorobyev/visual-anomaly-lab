"""Import adapters.

Importing this package registers every adapter that ships with the application, so
`get_adapter` and `registered_adapters` see them all.
"""

from anomaly_lab.datasets.adapters import channel_folders as channel_folders
from anomaly_lab.datasets.adapters import coco as coco
from anomaly_lab.datasets.adapters import csv_table as csv_table
from anomaly_lab.datasets.adapters import folder_classes as folder_classes
from anomaly_lab.datasets.adapters import vg_scenes as vg_scenes
from anomaly_lab.datasets.adapters import yolo as yolo

__all__ = [
    "channel_folders",
    "coco",
    "csv_table",
    "folder_classes",
    "vg_scenes",
    "yolo",
]
