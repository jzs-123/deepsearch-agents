import { MotionConfig } from "motion/react";
import React from "react";
import ReactDOM from "react-dom/client";
import { Toaster } from "sonner";
import App from "./App";
import { AuthGate } from "./components/AuthGate";
import { TooltipProvider } from "./components/ui/tooltip";
import "./index.css";

ReactDOM.createRoot(document.getElementById("root")!).render(
  <React.StrictMode>
    <MotionConfig reducedMotion="user">
      <TooltipProvider>
        <AuthGate>
          <App />
        </AuthGate>
        <Toaster
          position="top-center"
          toastOptions={{
            className: "border border-border bg-surface-elevated text-foreground shadow-lg text-sm"
          }}
        />
      </TooltipProvider>
    </MotionConfig>
  </React.StrictMode>
);
