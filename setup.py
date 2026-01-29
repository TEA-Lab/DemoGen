import os
import glob
from setuptools import setup, find_packages

SRC_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "demo-generation"))

setup(
    name='demo_generation',
    package_dir={'': SRC_ROOT},
    packages=find_packages(SRC_ROOT),
    py_modules=[
        'demogen',
        'demogen_core',
        'demogen_bimanual',
        'demogen_disturbance',
        'demogen_obstacle',
        'demogen_ori',
        'mask_util',
    ],
    include_package_data=True,
    data_files=[
        ('config', glob.glob(os.path.join(SRC_ROOT, 'config', '*.yaml'))),
    ],
)
