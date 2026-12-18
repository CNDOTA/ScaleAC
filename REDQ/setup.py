from os.path import join, dirname, realpath
from setuptools import find_packages, setup
import sys

assert sys.version_info.major == 3 and sys.version_info.minor >= 6, \
    "Require Python 3.6 or greater."

setup(
    name='redq',
    packages=find_packages(),
    version='0.0.1',
    install_requires=[
        'numpy',
        'joblib',
        'gymnasium[mujoco]>=1.0,<2',
        'shimmy>=2.0',
        'torch>=2.0'
    ],
    description="REDQ algorithm PyTorch implementation",
    author="Xinyue Chen, Che Wang, Zijian Zhou, Keith Ross",
)
