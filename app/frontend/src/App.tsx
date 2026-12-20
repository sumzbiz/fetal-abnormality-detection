import { Activity, BookOpen, History, Moon, ScanLine, Sun, WifiOff } from "lucide-react";
import { useCallback, useEffect, useState, type MouseEvent } from "react";

import { api, type Health } from "./api";
import { Logo } from "./components/Logo";
import { ToastProvider } from "./components/Toast";
import AboutPage from "./pages/AboutPage";
import AnalysePage from "./pages/AnalysePage";
import HistoryPage from "./pages/HistoryPage";
import ModelPage from "./pages/ModelPage";
import { useRoute, type Route } from "./router";

const NAV: { to: Route; label: string; icon: typeof ScanLine }[] = [
  { to: "/", label: "Analyse", icon: ScanLine },
  { to: "/history", label: "History", icon: History },
  { to: "/model", label: "Model performance", icon: Activity },
  { to: "/about", label: "About", icon: BookOpen },
];

export default function App() {
  const [route, navigate] = useRoute();
  const [health, setHealth] = useState<Health | null>(null);
  const [offline, setOffline] = useState(false);
  const [theme, setTheme] = useState<"light" | "dark">(() =>
    document.documentElement.dataset.theme === "dark" ? "dark" : "light",
  );

  useEffect(() => {
    document.documentElement.dataset.theme = theme;
    try {
      localStorage.setItem("fsc-theme", theme);
    } catch {
      /* storage unavailable: the choice lasts until the page is closed */
    }
  }, [theme]);

  const check = useCallback(async () => {
    try {
      setHealth(await api.health());
      setOffline(false);
    } catch {
      setOffline(true);
    }
  }, []);

  useEffect(() => {
    check();
    const id = window.setInterval(check, 15000);
    window.addEventListener("focus", check);
    return () => {
      window.clearInterval(id);
      window.removeEventListener("focus", check);
    };
  }, [check]);

  const link = (to: Route) => (e: MouseEvent) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    navigate(to);
  };

  const ready = health?.status === "ok" && !offline;
  return (
    <ToastProvider>
      <div className="app">
        <header className="topbar">
          <a href="/" className="brand" onClick={link("/")}>
            <Logo />
            <span className="brand-name">FetalScan Check</span>
            <span className="brand-tag">Research prototype</span>
          </a>
          <nav className="nav" aria-label="Main">
            {NAV.map(({ to, label, icon: Icon }) => (
              <a
                key={to}
                href={to}
                onClick={link(to)}
                aria-current={route === to ? "page" : undefined}
                aria-label={label}
                title={label}
              >
                <Icon size={16} aria-hidden="true" />
                <span className="nav-label">{label}</span>
              </a>
            ))}
          </nav>
          <div className="status" title={health?.model_version ?? ""}>
            <span className={`status-dot ${offline ? "off" : ready ? "" : "wait"}`} aria-hidden="true" />
            <span className="status-text">
              {offline
                ? "Server not running"
                : ready
                  ? `${health?.arch_display_name} ready, on this computer`
                  : health?.status === "models_missing"
                    ? "Model files missing"
                    : "Connecting"}
            </span>
          </div>
          <button
            className="theme-toggle"
            onClick={() => setTheme(theme === "dark" ? "light" : "dark")}
            aria-label={theme === "dark" ? "Switch to the light theme" : "Switch to the dark reading-room theme"}
            title={theme === "dark" ? "Light theme" : "Dark reading-room theme"}
          >
            {theme === "dark" ? <Sun size={16} aria-hidden="true" /> : <Moon size={16} aria-hidden="true" />}
          </button>
        </header>
        {offline && (
          <div className="offline-banner" role="alert">
            <WifiOff size={17} aria-hidden="true" />
            The FetalScan Check server is not running. Start it with start.bat; this page reconnects by
            itself.
          </div>
        )}
        <main>
          {route === "/" && <AnalysePage health={health} />}
          {route === "/history" && <HistoryPage onAnalyse={() => navigate("/")} />}
          {route === "/model" && <ModelPage />}
          {route === "/about" && <AboutPage health={health} />}
        </main>
        <footer className="footer">
          <span>Research prototype for decision support. Not a diagnostic device: the model suggests, the clinician decides.</span>
          <span>
            Runs only on this computer.{" "}
            {health?.store_uploads ? "Uploaded images are saved (setting on)." : "Uploaded images are not stored."}
          </span>
        </footer>
      </div>
    </ToastProvider>
  );
}
