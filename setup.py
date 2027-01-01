#!/usr/bin/env python
# -*- encoding: utf-8 -*-
"""
@File    :   setup.py.py    
@Contact :   https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution/issues
@License :   (C)Copyright 2020-2100

@Modify Time      @Author    @Version    @Desciption
------------      -------    --------    -----------
9/6/21 5:16 PM   Haohe Liu      1.0         None
"""


import io
import os

from setuptools import find_packages, setup

NAME = "kagayoi-audiosr"
DESCRIPTION = "Versatile audio super-resolution for speech, music, and sound."
URL = "https://github.com/1llum1n4t1s/KG.versatile_audio_super_resolution"
EMAIL = ""
AUTHOR = "Haohe Liu"
MAINTAINER = "Kagayoi"
MAINTAINER_EMAIL = "contact@kagayoi.com"
REQUIRES_PYTHON = ">=3.14,<3.15"
VERSION = "1.0.6"

REQUIRED = [
    "torch>=2.12",
    "torchaudio>=2.11",
    "torchvision>=0.27",
    "tqdm>=4.70.1",
    "gradio>=6.34.0,<7",
    "pyyaml>=6.0.3",
    "einops>=0.8.2",
    "chardet>=7.7.0",
    "numpy>=2.5.4,<2.6",
    "soundfile>=0.14",
    "librosa>=1,<2",
    "scipy>=1.18.1,<2",
    "pandas>=3.1.0,<4",
    "unidecode>=1.4",
    "phonemizer>=3.4",
    "torchlibrosa>=0.1",
    "transformers>=5.22.1,<6",
    "huggingface-hub>=2.4.0,<3",
    "Pillow>=13,<14",
    "requests>=2.34.2,<3",
    "scikit-learn>=1.9.1,<2",
    "progressbar2>=4.6,<5",
    "ftfy>=6.3.1,<7",
    "timm>=1.0.30,<2",
    "matplotlib>=3.11.2,<4",
    "pyloudnorm>=0.2,<1",
    "safetensors>=0.8,<1",
]

EXTRAS = {
    "test": ["pytest>=9.2.0,<10"],
}


here = os.path.abspath(os.path.dirname(__file__))

try:
    with io.open(os.path.join(here, "README.md"), encoding="utf-8") as f:
        long_description = "\n" + f.read()
except FileNotFoundError:
    long_description = DESCRIPTION

setup(
    name=NAME,
    version=VERSION,
    description=DESCRIPTION,
    long_description=long_description,
    long_description_content_type="text/markdown",
    author=AUTHOR,
    author_email=EMAIL,
    maintainer=MAINTAINER,
    maintainer_email=MAINTAINER_EMAIL,
    python_requires=REQUIRES_PYTHON,
    url=URL,
    project_urls={
        "Changelog": f"{URL}/blob/main/CHANGELOG.md",
        "Issues": f"{URL}/issues",
        "Source": URL,
    },
    install_requires=REQUIRED,
    extras_require=EXTRAS,
    packages=find_packages(),
    include_package_data=True,
    package_data={"audiosr": ["weights/*.pt"]},
    license="MIT",
    classifiers=[
        "Programming Language :: Python",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.14",
        "Programming Language :: Python :: Implementation :: CPython",
    ],
    entry_points={
        "console_scripts": ["audiosr=audiosr.__main__:main"],
    },
)
