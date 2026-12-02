# Architecture

Fundus Review runs entirely on one MacBook. A native SwiftUI window and AppKit canvas share the Mac with both trained PyTorch models and the existing SQLite library. The app launches its own inference process.

| Step | What runs on the Mac |
|---|---|
| Import | Store the uploaded upright JPEG or PNG byte-for-byte under a durable image ID. It appears in the library as `unprocessed`. Record its native width and height. |
| Automatic | Pillow resizes the entire field of view to 1024 × 1024 RGB. VGG16-BN U-Net consumes one `[1,3,1024,1024]` tensor scaled to [0,1]. Softmax of the two logits gives the EX plane at channel 1. Store it in FP32 and mark the image `in_progress`. |
| Review | A client lists the library and fetches the original and the latest probability map. A prediction version can also retrieve an earlier map. The wire format is 16-bit grayscale PNG. |
| Refine | The client sends two PNGs marking new positive and negative click centers. The Mac accumulates the centers, uses RITM’s radius-5 encoding, and passes the current saved FP32 plane as the prior. OpenCV supplies the full 1024² RGB image. HRNet-W18 runs once on a batch containing the whole image and its horizontal flip. The predictor averages aligned logits and applies sigmoid. A map-feedback edit saves the full result. |
| Undo or reset | Undo moves the active prediction to its saved parent. Running automatic starts a new branch. Each edit advances the public revision. Stale edits return HTTP 409. |
| Complete | An explicit approval thresholds the active FP32 plane with `p > threshold`. The Mac resizes that binary mask to the original dimensions with nearest-neighbor sampling and stores a grayscale 0/255 PNG alongside the original. The completed annotation is read-only. |
| Delete | A confirmed delete supplies the selected revision. SQLite removes that image and all prediction branches together, then the server evicts its cached predictor. This also works for completed annotations. |

## Components

- The native Mac window owns import, annotation, threshold and opacity controls, export and confirmed deletion. The AppKit canvas uses one top-left image rectangle for drawing, zoom, pan, markers and click mapping. [Window](../macos/App/FundusReviewApp.swift) · [Canvas](../macos/App/ReviewCanvas.swift)
- The desktop launcher starts the project's Python environment with the original checkpoints. The worker binds a system-assigned port on 127.0.0.1, requires a fresh app-generated token and watches for the parent to exit. The review model and client use the existing FastAPI contract. [Launcher](../macos/App/DesktopEngine.swift) · [Worker](../server/desktop.py) · [Shared review model](../shared/FundusReview/ReviewModel.swift) · [Provider](../shared/FundusReview/InferenceProvider.swift)
- The engine loads both checkpoints once. Cached image sessions hold the decoded inputs and RITM predictor. A cache miss only requires decoding the original and reading the saved probabilities and clicks. [Model engine](../inference/session.py) · [VGG forward](../automatic_module/predict.py)
- One FastAPI worker serializes model access. SQLite stores originals, full-precision prediction snapshots, click history, revision pointers, the acceptance threshold and final labels. State changes and artifacts commit together. Cache eviction, closing an image and process restart preserve the library. [HTTP routes](../server/app.py) · [Archive](../server/archive.py) · [Feedback decoding](../server/feedback.py)
- The test client exercises both signs, undo, resume and completion. The benchmark compares the service to direct CPU forwards with independent preparation of both model inputs. [Client](../server/client.py) · [Benchmark](../benchmarks/mac_inference.py)

The historical Tk research demo shares the whole-image VGG forward. Its interactive controller still uses the legacy zoom crop, fixed seed and localized composition. Its 2026-11-26 results describe the earlier workflow. [Desktop assessment](ipad-port-assessment.md) · [Current setup and measurements](MAC_SERVER.md)
