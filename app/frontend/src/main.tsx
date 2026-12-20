import "@fontsource-variable/instrument-sans/wdth.css";
import "./styles.css";

import { StrictMode } from "react";
import { createRoot } from "react-dom/client";

import App from "./App";

// Apply the saved theme before the first render, so the page does not flash light first.
let savedTheme: string | null = null;
try {
  savedTheme = localStorage.getItem("fsc-theme");
} catch {
  /* storage unavailable */
}
document.documentElement.dataset.theme = savedTheme === "dark" ? "dark" : "light";

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <App />
  </StrictMode>,
);
