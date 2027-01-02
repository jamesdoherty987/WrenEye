import { StrictMode } from "react";
import { createRoot } from "react-dom/client";
import App from "./App";
import { ToastProvider } from "./lib/toast";
import "./index.css";

// Choices saved in this browser under the app's old name
for (const name of ["setup_done", "last_place", "hide_drawing", "drawn_as"]) {
  const old = localStorage.getItem(`wreneye_${name}`);
  if (old === null) continue;
  if (localStorage.getItem(`scorejury_${name}`) === null) localStorage.setItem(`scorejury_${name}`, old);
  localStorage.removeItem(`wreneye_${name}`);
}

createRoot(document.getElementById("root")!).render(
  <StrictMode>
    <ToastProvider>
      <App />
    </ToastProvider>
  </StrictMode>,
);
