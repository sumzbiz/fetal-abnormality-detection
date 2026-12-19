# Deep Learning Based Fetal Abnormality Detection Using Ultrasound

Final-year major project (BSc Data Science and AI, Sri Krishna Arts and Science College, Coimbatore).

A doctor uploads one axial fetal brain ultrasound image. The system checks that it is a fetal brain
plane, preprocesses it, and suggests whether it looks normal or like one of 15 brain anomalies. It shows a calibrated
confidence, the top-3 classes and a Grad-CAM heatmap, and refers abnormal or uncertain scans to a
fetal medicine specialist. It also writes a PDF report and an audit-log entry.

> **Research prototype for decision support, not a diagnostic device.** The model only suggests a
> class with a confidence. A qualified specialist must interpret every scan.

**Status:** under construction. Progress, decisions and their reasons are in
[`docs/progress_log.md`](docs/progress_log.md). Setup, results, dataset attribution and
limitations will be documented here as each milestone is completed.
