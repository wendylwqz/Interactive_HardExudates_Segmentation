# Interactive HardExudates Segmentation

**Fundus Review** is a native MacBook app for interactive hard-exudate annotation. Import a retinal image, run whole-frame VGG U-Net, refine with RITM, and save the approved mask at the original dimensions. The app manages inference and the image library on the same Mac. [Open the macOS project](macos/FundusReview.xcodeproj) · [Setup and use](docs/MAC_APP.md) · [Architecture](docs/ARCHITECTURE.md) · [Progress](docs/PROGRESS.md)

This repository includes the necessary code and configuration files to replicate our work on HardExudates segmentation.
![Figure](1-s2.0-S095741742303244X-gr11_lrg.jpg)
## System requirements
The original Tk demo targeted a Linux workstation with a GPU. The headless server has a separate macOS environment in [requirements-mac.txt](requirements-mac.txt).

## Acknowledgements
This repository utilizes code from [RITM](https://github.com/SamsungLabs/ritm_interactive_segmentation)

## Setting up an environment
This framework is built using Python 3.6 and relies on the PyTorch 1.4.0+. The following command installs all necessary packages:
```.bash
pip3 install -r requirements.txt
```
## Segmentation Demo
We will provide instructions for performing interactive HardExudates segmentation using the combined automatic segmentation and RITM.

You can watch a demo video by following this [link](https://drive.google.com/file/d/1mmMp44DxQ-tn-zi3Hl5j83r64w5Zkxjz/view?usp=drive_link).

To run the interactive HardExudates segmentation demo, do the following steps:

### Step 1: Download weights 
You can download the automatic and interactive segmentation checkpoints for HardEXudates in this [link](https://drive.google.com/drive/folders/1PsjquPLz_dwBmv3_t8WyloqoofesLtb7?usp=drive_link).

Push the automatic segmentation checkpoint into [automatic_weights](automatic_weights) and the interactive segmentation checkpoint into [weights](weights)

### Step2: Run Inference
Execute the following command:
```.bash
python demo.py --checkpoint=RITM_EX.pth --automatic_weight=automatic_weights/VGGUnet_EX.tar --gpu=0
```
## Citation
```
Quang Van Do, Ha Thu Hoang, Nga Van Vu, Danilo Andrade De Jesus, Luisa Sanchez Brea, Hiep Xuan Nguyen, Anh Thi Lan Nguyen, Thanh Ngoc Le, Dung Thi My Dinh, Minh Thi Binh Nguyen, Huu Cong Nguyen, Anh Thi Van Bui, Ha Vu Le, Kelly Gillen, Thom Thi Vu, Ha Manh Luu,
Segmentation of hard exudate lesions in color fundus image using two-stage CNN-based methods,
Expert Systems with Applications,
Volume 241,
2024,
122742,
ISSN 0957-4174,
https://doi.org/10.1016/j.eswa.2023.122742.
```
