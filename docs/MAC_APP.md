# Fundus Review for Mac

Open **Fundus Review** in your home Applications folder. The first window loads the two models and opens your existing image library. All image processing and storage take place on the MacBook. The app starts and stops its own Python worker.

## Annotate

1. Click **Import image…** or press **⌘O** to import an upright JPEG or PNG. Existing drafts and completed images appear in the sidebar.
2. Select an image and click **Run automatic segmentation**. Choose **Mask** to inspect the thresholded result or **Probability** to inspect the soft prediction.
3. Select **Add** or **Remove** and click a lesion or false positive. Pinch or use the zoom buttons for a closer view. Drag to pan. **Fit** returns to the whole image.
4. **Undo** restores the previous correction. **Reset…** reruns the automatic prediction after confirmation. The threshold and opacity sliders control the overlay.
5. **Complete annotation… → Save ground truth** freezes the mask at the selected threshold and stores it at the original image dimensions. **Export mask…** writes a PNG. Draft exports use the 1024 × 1024 working grid.
6. The trash button or a library row’s context menu opens a deletion prompt. **Delete permanently** removes the selected original, predictions and approved mask from the library.

## Local files

| Item | Location |
|---|---|
| Image library, drafts and approved labels | `~/Library/Application Support/HardExudates/annotations.sqlite3` |
| External model files | `~/Library/Application Support/HardExudates/Models/VGGUNet_EX.tar` and `RITM_EX.pth` in the same directory |
| Python runtime and inference code | The project’s `.venv-mac/bin/python`, `server/`, `inference/` and research modules |

The app bundle uses the repository path recorded at build time. Keep the repository and its Python environment on the Mac. If the project or checkpoints move, use the gear button **Engine setup** to select their new locations. The checkpoint lookup also supports the original files in Downloads. Model weights and image data stay outside the app bundle.

## Build on this Mac

The tested setup uses Apple silicon, Xcode, Python 3.10 and the original checkpoints. The app deployment target is macOS 14. From the repository root, set up the environment once if needed.

```sh
python3.10 -m venv .venv-mac
.venv-mac/bin/python -m pip install -r requirements-mac.txt
```

Build and open the app, or open [the Mac project](../macos/FundusReview.xcodeproj) in Xcode and run **FundusReview** on **My Mac**.

```sh
xcodebuild -project macos/FundusReview.xcodeproj -scheme FundusReview \
  -configuration Release -destination 'platform=macOS' -derivedDataPath macos/build build
open "macos/build/Build/Products/Release/Fundus Review.app"
```

The resulting locally signed app can be copied into `~/Applications`. Opening it starts a CPU inference worker on a private loopback port with a fresh token. The worker exits when its parent app closes. No server address or token setup is needed.

## Verify

```sh
xcodebuild -project macos/FundusReview.xcodeproj -scheme FundusReview \
  -destination 'platform=macOS' -parallel-testing-enabled NO -derivedDataPath macos/build test
.venv-mac/bin/python -m unittest -v server.test_api
```

The native tests use a generated nonsquare image, the trained checkpoints and a temporary SQLite library. They exercise local startup, signed clicks, mouse coordinates, undo, restart, completion, export and deletion. The separate Python tests cover the underlying API and archive. [Native tests](../macos/Tests/MacReviewTests.swift) · [Engine measurements](MAC_SERVER.md)
