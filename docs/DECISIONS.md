# Decisions

| Decision | Reason and trade-off |
|---|---|
| Run the entire annotation application on the MacBook. | The owner retired the iPad target on Dec 2. A native Mac window starts a local Python worker. Reusing the tested model code and SQLite schema preserves drafts and approved labels across the switch. |
| Run whole frames at the established 1024² working resolution. | Every pixel can see context across the old tile boundaries. RITM sees the full field of view, including on its first correction. The original-checkpoint flip ensemble is retained. Whole-frame predictions require a new accuracy assessment. |
| Feed the last saved FP32 prediction back into RITM. | Review and correction now operate on the same revision. Every map submission produces one whole-frame prediction. Sending sparse center maps lets the Mac use the checkpoint’s disk encoder consistently across clients. The older coordinate route retains its optional edit radius. |
| Use SQLite and retain each prediction, including superseded branches. | A stable ID links the original, intermediate results and approved ground truth. Undo and restart use saved values without rerunning a model. Each FP32 snapshot costs about 4 MiB plus the original, metadata and final PNG. |
| Require explicit completion and save native-size binary labels. | A rough prediction can stay in progress indefinitely. Thresholding before nearest-neighbor resize preserves label values and the displayed working-mask decisions. Native-size export retains the spatial detail available on the 1024² grid. |
| Default to CPU for reference agreement. Keep MPS selectable. | On the M4 Pro, warm MPS calls are faster. Repeated RITM updates exceeded the declared probability tolerance on three of 14 images. The CPU and MPS reports use the same click sequence and weights. |
| Keep one worker with revision checks. | A stale or concurrent client cannot overwrite an accepted edit. One worker bounds model memory and serializes inference. Additional concurrent reviewers may experience queue delay. |
| Use SwiftUI and AppKit on macOS. | A mouse click submits feedback and a drag pans. Zoom and inverse click mapping use the same rectangle. The prior iPad implementation remains historical. |
| Keep Python and the checkpoints outside the app bundle. | A local build can reuse the existing research environment and weights. The app needs access to the repository and environment at launch. A redistributable standalone runtime would require separate packaging. |
| Add a separate permanent-deletion route with a revision check. | The existing session DELETE releases a cache entry and remains safe for older clients. The trash action confirms the image name and removes its durable data, including completed annotations. |

[Runbook and measurements](MAC_SERVER.md) · [Archived iPad plan](ipad-port-assessment.md)
