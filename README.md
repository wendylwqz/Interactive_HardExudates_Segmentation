# Fundus Review for macOS

A native SwiftUI and AppKit annotation tool for retinal hard exudates. Import a local photo, generate an initial VGG U-Net mask, refine it with positive and negative RITM clicks, then export the approved mask at the original dimensions. PyTorch runs on the Mac CPU. SQLite keeps images, prediction history and approved masks on the same Mac.

## Run locally

Use an Apple silicon Mac with macOS 14 or later, a compatible full Xcode installation and Python 3.10. Unpack the source into a permanent folder and open Terminal there.

```sh
python3.10 -m venv .venv-mac
.venv-mac/bin/python -m pip install -r requirements-mac.txt
.venv-mac/bin/python -m unittest -v server.test_api
```

These API tests use generated images and a test model. To use real inference, supply compatible **VGGUNet_EX.tar** and **RITM_EX.pth** checkpoints obtained with permission. Select their paths in **Engine setup** or place them in `~/Library/Application Support/HardExudates/Models/`. The source distribution does not include the trained weights. [Build and annotation guide](docs/MAC_APP.md)

Open `macos/FundusReview.xcodeproj` in Xcode, select **FundusReview → My Mac** and press **⌘R**. Keep the source folder and its Python environment after building. Each user starts with their own local library.

## Try it without retinal data

Generate a geometric test image with the project's existing fixture generator:

```sh
.venv-mac/bin/python -c 'from pathlib import Path; from server.client import image_bytes; Path("/tmp/fundus-demo.png").write_bytes(image_bytes(None)[0])'
```

Import `/tmp/fundus-demo.png` into the app to exercise the workflow with the trained checkpoints. The generated shapes test software behavior. Segmentation accuracy requires a separate labeled evaluation. For portfolio screenshots, use a fresh macOS user account and the generated image so the sidebar also contains only demo records.

## Credit

The Mac application integrates the two-stage method of Do et al. and builds on RITM. [Hard-exudate segmentation paper](https://doi.org/10.1016/j.eswa.2023.122742) · [RITM project](https://github.com/SamsungLabs/ritm_interactive_segmentation)
