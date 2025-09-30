# DINOReg: Strong Point Cloud Registration with Vision Foundation Model

Code implementation of the paper:

DINOReg: Strong Point Cloud Registration with Vision Foundation Model \[[Arxiv](https://arxiv.org/abs/2509.24370)\]

## Installation

Please use the following command for installation.

```bash
conda create -n dinoreg python==3.12.11
conda activate dinoreg

pip install -r requirements.txt
pip install -e .
```

Code has been tested with Ubuntu 22.04, Python 3.12.11, PyTorch 2.7.1 and CUDA 12.6

## Pre-trained Weights

We provide pre-trained weights in the [Google Drive](https://drive.google.com/drive/folders/1iqsBfoQAQnO0CnpgzrYqDolFPGTqQoEt?usp=sharing). Please download the weights and put them in `weights` directory.

## RGBD-3DMatch

### Data preparation

The RGBD-3DMatch & RGBD-3DLoMatch datasets can be downloaded from [Google Drive](https://drive.google.com/drive/folders/1YkZbRShvk2E2hveAh0T14OK9zARWQMVs?usp=sharing). The data should be organized as follows:

```text
--RGBD_3DMatch--metadata
             |--data--train--7-scenes-chess--cloud_bin_0.png
                   |      |               |--cloud_bin_0.pth
                   |      |--...          |--...
                   |--test--7-scenes-redkitchen--cloud_bin_0.png
                         |                    |--cloud_bin_0.pth
                         |--...               |--...
```

After that, you need to change the 'data.dataset_root' in 'config.py' to the actual path of the dataset.

We provide data that are alreadly preprocced from the original 3DMatch scanning data. If you are interested in the preprocessing of the data, please refer to 'datasets/prepare_rgbd_3dmatch.py'.

### Training

The code for RGBD-3DMatch is in `experiments/DINOReg`. Besides, the code of the super version of DINOReg is in `experiments/DINOReg_Super`, which uses DINOv2-base as the visual backbone. Use the following command for training.

```bash
CUDA_VISIBLE_DEVICES=0 python trainval.py
```

The pretrained model of DINOv2 will be automatically downloaded from huggingface.

### Testing

Use the following commands for testing.

```bash
# RGBD-3DMatch
CUDA_VISIBLE_DEVICES=0 ./eval.sh EPOCH RGBD_3DMatch
# RGBD-3DLoMatch
CUDA_VISIBLE_DEVICES=0 ./eval.sh EPOCH RGBD_3DLoMatch
```

`EPOCH` is the epoch id.

We also provide pretrained weights in `weights`, use the following commands to test the pretrained weights.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --snapshot=../../weights/dinoreg.pth.tar --benchmark=RGBD_3DMatch
CUDA_VISIBLE_DEVICES=0 python eval.py --benchmark=RGBD_3DMatch --method=lgr
```

Replace `RGBD_3DMatch` with `RGBD_3DLoMatch` to evaluate on RGBD_3DLoMatch.

## KITTI

### Data preparation

We provide data that are alreadly preprocced from the original KITTI dataset. Download the data from the [Google Drive](https://drive.google.com/drive/folders/1YkZbRShvk2E2hveAh0T14OK9zARWQMVs?usp=sharing), the data should be organized as follows:

```text
--Image_KITTI--metadata
            |--data--00--image_2--000000.png
                  |   |        |--...
                  |   |--velodyne--000000.bin
                  |             |--...
                  |--01--image_2--000000.png
                  |   |        |--...
                  |   |--velodyne--000000.bin
                  |             |--...
                  |--...
```

After that, you need to change the 'data.dataset_root' in 'config.py' to the actual path of the dataset.

If you are interested in the preprocessing of the data, please refer to 'datasets/prepare_kitti.py'.

### Training

The code for KITTI is in `experiments/DINOReg_KITTI`. Use the following command for training.

```bash
CUDA_VISIBLE_DEVICES=0 python trainval.py
```

### Testing

Use the following command for testing.

```bash
CUDA_VISIBLE_DEVICES=0 ./eval.sh EPOCH
```

`EPOCH` is the epoch id.

We also provide pretrained weights in `weights`, use the following commands to test the pretrained weights.

```bash
CUDA_VISIBLE_DEVICES=0 python test.py --snapshot=../../weights/dinoreg_kitti.pth.tar
CUDA_VISIBLE_DEVICES=0 python eval.py --method=lgr
```

## Results

### RGBD-3DMatch & RGBD-3DLoMatch

|     Model     |    Benchmark   |  PIR  |  IR   |  FMR  |  RR   |
| :------------ | :------------- | :---: | :---: | :---: | :---: |
| DINOReg       | RGBD-3DMatch   | 74.6  | 54.9  | 99.6  | 96.2  |
| DINOReg       | RGBD-3DLoMatch | 43.8  | 30.6  | 90.4  | 72.9  |
| DINOReg-Super | RGBD-3DMatch   | 74.6  | 55.2  | 99.9  | 96.0  |
| DINOReg-Super | RGBD-3DLoMatch | 44.7  | 31.4  | 90.7  | 74.9  |

### KITTI

|    Benchmark    |  PIR  |  IR   |  RRE  |  RTE  |  RR   |
| :-------------- | :---: | :---: | :---: | :---: | :---: |
| KITTI (cropped) | 78.4  | 60.2  | 0.37  |  9.8  | 99.3  |

## Citation

```bibtex
@misc{chen2025dinoregstrongpointcloud,
      title={DINOReg: Strong Point Cloud Registration with Vision Foundation Model}, 
      author={Congjia Chen and Yufu Qu},
      year={2025},
      eprint={2509.24370},
      archivePrefix={arXiv},
      primaryClass={cs.CV},
      url={https://arxiv.org/abs/2509.24370}, 
}
```

## Acknowledgements

- [GeoTransformer](https://github.com/qinzheng93/GeoTransformer)
- [DINOv2](https://github.com/facebookresearch/dinov2)
- [transformers](https://github.com/huggingface/transformers)
- [PREDATOR](https://github.com/prs-eth/OverlapPredator)
- [3DMatch](https://3dmatch.cs.princeton.edu/)
- [KITTI](https://www.cvlibs.net/datasets/kitti/)