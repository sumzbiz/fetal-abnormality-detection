import { HardDrive, Lock, ShieldCheck } from "lucide-react";

import type { Health } from "../api";

const PIPELINE: { title: string; text: string; model?: boolean }[] = [
  { title: "Read the image", text: "JPEG, PNG or DICOM, checked from the file's bytes, not its name." },
  {
    title: "Clean the scan area",
    text: "Find the ultrasound sector, blank burned-in text, remove coloured calipers, crop and resize to 224 × 224.",
  },
  {
    title: "Check the plane",
    text: "A second network confirms an axial brain view; anything else is rejected, not guessed at.",
    model: true,
  },
  {
    title: "Classify",
    text: "A convolutional network scores all 16 classes: normal and 15 brain anomalies.",
    model: true,
  },
  {
    title: "Calibrate",
    text: "Temperature scaling turns scores into confidences that match how often the model is right.",
  },
  {
    title: "Explain",
    text: "A class activation heatmap shows which parts of the scan drove the suggestion.",
    model: true,
  },
  {
    title: "Decide",
    text: "Refer if the top class is abnormal, or if 'normal' comes with low confidence.",
  },
  { title: "Report", text: "A PDF for the notes, and an audit entry that keeps the file's fingerprint only." },
];

export default function AboutPage({ health }: { health: Health | null }) {
  const pipeline = health?.plane_type_version
    ? PIPELINE.map((s) =>
        s.title === "Check the plane"
          ? {
              ...s,
              text: "A second network confirms an axial brain view and rejects anything else; a third names the plane: trans-thalamic, trans-ventricular or trans-cerebellar.",
            }
          : s,
      )
    : PIPELINE;
  return (
    <div className="page">
      <div className="page-head">
        <div>
          <h1>About FetalScan Check</h1>
          <p>
            A second pair of eyes for the routine fetal brain scan. It looks at one axial ultrasound image, suggests
            whether it shows a normal brain or one of 15 anomalies, shows where it looked, and advises whether to refer
            the patient to a fetal medicine specialist.
          </p>
        </div>
      </div>

      <section className="section" style={{ marginTop: 8 }} aria-labelledby="h-pipe">
        <h2 id="h-pipe">What happens to a scan</h2>
        <p className="lede">
          To watch these steps on your own image, analyse it and press Steps above the scan.
        </p>
        <ol className="flow">
          {pipeline.map((s) => (
            <li key={s.title} className={s.model ? "model" : undefined}>
              <h3>{s.title}</h3>
              <p>{s.text}</p>
            </li>
          ))}
        </ol>
        <div className="flow-key" aria-hidden="true">
          <span>
            <i className="model" /> Neural network
          </span>
          <span>
            <i /> Image processing and rules
          </span>
        </div>
      </section>

      <section className="section" aria-labelledby="h-privacy">
        <h2 id="h-privacy">Patient data stays on this computer</h2>
        <div className="divided">
          <div>
            <Lock size={22} color="var(--gel)" aria-hidden="true" />
            <div>
              <h3>No internet needed</h3>
              <p>The app runs on this computer at 127.0.0.1 only. It makes no outside calls and sends no usage data.</p>
            </div>
          </div>
          <div>
            <HardDrive size={22} color="var(--gel)" aria-hidden="true" />
            <div>
              <h3>Images are not kept</h3>
              <p>
                {health?.store_uploads
                  ? "Saving uploads is switched on in the settings, so images are kept in the userdata folder."
                  : "Uploaded images are held in memory for the report and forgotten when the app stops."}
              </p>
            </div>
          </div>
          <div>
            <ShieldCheck size={22} color="var(--gel)" aria-hidden="true" />
            <div>
              <h3>An audit trail without images</h3>
              <p>
                Each analysis is logged with the file's SHA-256 fingerprint, the suggestion, the model version and the
                clinician's assessment.
              </p>
            </div>
          </div>
        </div>
      </section>

      {health?.classes && (
        <section className="section" aria-labelledby="h-classes">
          <h2 id="h-classes">The 16 classes</h2>
          <p className="lede">The model chooses one of these for every accepted scan.</p>
          <ul
            style={{
              listStyle: "none",
              padding: 0,
              margin: "14px 0 0",
              display: "grid",
              gridTemplateColumns: "repeat(4, minmax(0, 1fr))",
              gap: "8px 18px",
            }}
          >
            {health.classes.map((c, i) => (
              <li key={c.folder} style={{ display: "flex", gap: 8, alignItems: "baseline" }}>
                <span className="num muted small" style={{ width: 18 }}>
                  {i + 1}
                </span>
                <span style={{ fontWeight: i === 0 ? 620 : 400 }}>{c.display_name}</span>
              </li>
            ))}
          </ul>
        </section>
      )}

      <section className="section" aria-labelledby="h-data">
        <h2 id="h-data">Data and licences</h2>
        <div className="prose">
          <p className="licence">
            <strong>Fetal Brain Abnormalities Ultrasound</strong>, Roboflow Universe (workspace hritwik-trivedi-gkgrv),{" "}
            <a href="https://universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound" target="_blank" rel="noreferrer">
              universe.roboflow.com/hritwik-trivedi-gkgrv/fetal-brain-abnormalities-ultrasound
            </a>
            , licensed under{" "}
            <a href="https://creativecommons.org/licenses/by/4.0/" target="_blank" rel="noreferrer">
              CC BY 4.0
            </a>
            . Used to train and test the 16-class model.
          </p>
          <p className="licence">
            <strong>FETAL_PLANES_DB: Common maternal-fetal ultrasound images</strong>, Burgos-Artizzu et al., Scientific
            Reports 10, 10200 (2020), Zenodo doi:10.5281/zenodo.3904280, licensed under CC BY 4.0. Used to train and test
            the brain-plane check{health?.plane_type_version ? " and the plane-type model" : ""}.
          </p>
          <p>
            Images were not changed beyond the preprocessing described above. Both licences require this attribution.
          </p>
        </div>
      </section>

      <section className="section" aria-labelledby="h-project">
        <h2 id="h-project">The project</h2>
        <div className="prose">
          <p>
            <strong>Deep Learning Based Fetal Abnormality Detection Using Ultrasound.</strong> Major project by Preethi D
            (24BDS042, III DS-A), Department of Computer Technology and Data Science, Sri Krishna Arts and Science
            College, Coimbatore.
          </p>
          <p>
            Built with PyTorch and timm for training, ONNX Runtime for running the model on an ordinary CPU, OpenCV and
            pydicom for images, FastAPI, SQLite and ReportLab for the service, and React for this interface.
          </p>
          {health?.model_version && (
            <p className="small num">
              Classifier {health.model_version}. Plane check {health.plane_check_version}.
              {health.plane_type_version ? ` Plane type ${health.plane_type_version}.` : ""} App {health.app_version}.
            </p>
          )}
        </div>
      </section>
    </div>
  );
}
