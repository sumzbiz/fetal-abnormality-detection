# FetalScan Check: demo script

For the review: about six minutes. Click what is in bold; say the rest in your own words.
Numbers come from reports/test_metrics.json, selection.json, val_comparison.json, referral_threshold.json and plane_type_test.json; written by `scripts/make_demo_script.py` (model mobilenetv3_large-s2-20261220-42c27fad). A printable copy is [demo_script.pdf](demo_script.pdf).

## Before you start

- Plug in the charger and close other programs.
- Double-click **FetalScan Check** on the desktop. Wait for the green dot at the top right: “ready, on this computer”.
- Press **F11** for full screen (F11 again leaves it). Practise the steps once.

## The demo

| | Click | Say |
|---|---|---|
| 1 | The **Analyse** page (the app opens on it) | “FetalScan Check takes one axial fetal brain ultrasound image. It checks that the image is a brain plane, suggests one of 16 classes, normal or one of 15 anomalies, with a calibrated confidence, shows a heatmap of where it looked, and advises whether to refer. It runs only on this laptop: images are not sent anywhere and not stored.” |
| 2 | The second **Normal** sample (top row) | “The plane check passed, and a second model named the plane. The model suggests Normal, with the confidence in the ring, so no referral is suggested. The green tick shows that the dataset’s own label agrees.” |
| 3 | The **Arachnoid cyst** sample | “Here the top suggestion is an abnormality, so the app advises referral to a fetal medicine specialist. The rule: refer whenever the top class is not normal, or when it suggests normal with a calibrated confidence below 50%.” |
| 4 | **Compare**, then drag the **Heatmap** slider | “The heatmap, made with Grad-CAM, marks the parts of the image that drove the suggestion. On the test set, on average 93% of the heatmap fell inside the scan area. The dataset has no lesion outlines, so whether it falls on the lesion itself cannot be measured.” |
| 5 | **Steps**, then the play button | “These are the real intermediate pictures: the upload, the scan area the app found, the scan cleaned of text and calipers, the 224 × 224 picture the networks see, and the heatmap.” |
| 6 | **Show all 16** | “All 16 calibrated scores. When the top two are within 10 percentage points, the app flags a close call.” |
| 7 | **Add patient details to the report**, type TEST-1, then **Download report (PDF)** | “The report has the images, the result, the referral advice, the disclaimer and lines for the clinician’s name, signature and remarks. Patient details are printed on the report but never stored.” |
| 8 | The **Abdomen (not a brain view)** sample | “If the image is not an axial fetal brain view, the app refuses to classify it instead of guessing. On the FETAL_PLANES_DB test patients the plane check accepted 98% of brain images and rejected 99.9% of other views.” |
| 9 | **History** | “Every analysis is logged with a fingerprint of the file, not the image, the result, the model version and the clinician’s assessment.” |
| 10 | **Model performance** | “These results come from a held-out test set, evaluated once, after the model was chosen on validation data. The referral rule sent all 16 abnormal test pictures to a specialist. The exact class was right 57% of the time, and the ranges are wide because the test set is small.” |

## If they ask

**Is this a diagnosis?** No. It is a research prototype for decision support: the model suggests, the clinician decides. It has not been tested on hospital scans and is not a medical device.

**Which model did you use, and why?** MobileNetV3-Large. Six architectures were trained with three seeds each. ConvNeXt-Tiny had the highest mean validation macro-F1, but DenseNet-121, EfficientNet-B0 and MobileNetV3-Large were within one standard deviation of it, and the rule fixed in advance picks the fastest of those.

**How accurate is it?** On the held-out test set (31 distinct pictures from 15 cases), the referral rule sent all 16 abnormal pictures to a specialist and did not refer 72% of the normal ones (95% range 27% to 97%). Normal versus abnormal: sensitivity 99%, specificity 90%. The exact class out of 16 was right 57% of the time (95% range 40% to 71%); macro-F1 0.28.

**Why is the exact-class score low?** Some anomalies have only a few distinct pictures, and five of the 16 classes have no test pictures at all. That is why the main output is the referral advice, which sent all 16 abnormal test pictures to a specialist.

**Why is the confidence sometimes below 50%?** The confidences are calibrated on validation data (temperature scaling), so they are not inflated. With 16 classes, a low top score means the model is unsure between classes; the referral rule still sends any abnormal suggestion to a specialist.

**How does it name the plane?** A second MobileNetV3-Large trained on FETAL_PLANES_DB names trans-thalamic, trans-ventricular or trans-cerebellar. It was right on 83% of 1,406 test images, and weakest on trans-ventricular views (71% found).

**What data did you use?** “Fetal Brain Abnormalities Ultrasound” from Roboflow Universe (CC BY 4.0) for the 16 classes, and FETAL_PLANES_DB (Burgos-Artizzu et al., 2020, CC BY 4.0) for the plane check and plane naming. Duplicates were grouped so that no picture is in both training and test.

**What are the limitations?** The test set is small, so the ranges are wide, and five classes are untested. The dataset’s normal pictures are FETAL_PLANES_DB images while the anomalies come from another source, so the normal-versus-abnormal numbers are probably too optimistic. It has not been tried on real hospital scans, and the heatmaps could not be checked against lesion positions.

**How fast is it, and does it need the internet?** About 0.17 s per scan on the development laptop; benchmark.bat measures this laptop (the target is under 2 s). After set-up it needs no internet.

## Words to use

Say “the model suggests”, “decision support”, “research prototype” and “refer to a specialist”. Do not say “diagnosis” or “diagnoses”, and give numbers with their ranges.
