"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useSyncExternalStore,
  type ReactNode,
} from "react";
import type { ThemePreference } from "@/lib/types";

const STORAGE_KEY = "sutra-theme";
const THEME_EVENT = "sutra-theme-change";

interface ThemeContextValue {
  theme: ThemePreference;
  resolvedTheme: "dark" | "light";
  setTheme: (next: ThemePreference) => void;
  syncFromProfile: (pref: ThemePreference | null | undefined) => void;
}

const ThemeContext = createContext<ThemeContextValue | null>(null);

function readStoredTheme(): ThemePreference {
  if (typeof window === "undefined") return "dark";
  try {
    const val = window.localStorage.getItem(STORAGE_KEY);
    if (val === "dark" || val === "light" || val === "system") {
      return val;
    }
  } catch {
    // Ignore storage read errors
  }
  return "dark";
}

function subscribeTheme(callback: () => void): () => void {
  if (typeof window === "undefined") return () => {};
  const onStorage = (e: StorageEvent) => {
    if (e.key === STORAGE_KEY) callback();
  };
  window.addEventListener("storage", onStorage);
  window.addEventListener(THEME_EVENT, callback);
  return () => {
    window.removeEventListener("storage", onStorage);
    window.removeEventListener(THEME_EVENT, callback);
  };
}

function subscribeSystemLight(callback: () => void): () => void {
  if (typeof window === "undefined" || !window.matchMedia) return () => {};
  const mql = window.matchMedia("(prefers-color-scheme: light)");
  mql.addEventListener("change", callback);
  return () => mql.removeEventListener("change", callback);
}

function getSystemLightSnapshot(): boolean {
  if (typeof window === "undefined" || !window.matchMedia) return false;
  return window.matchMedia("(prefers-color-scheme: light)").matches;
}

function applyHtmlTheme(resolved: "dark" | "light") {
  if (typeof document === "undefined") return;
  const root = document.documentElement;
  if (resolved === "light") {
    root.classList.remove("dark");
    root.classList.add("light");
  } else {
    root.classList.remove("light");
    root.classList.add("dark");
  }
}

export function ThemeProvider({ children }: { children: ReactNode }) {
  const theme = useSyncExternalStore<ThemePreference>(
    subscribeTheme,
    readStoredTheme,
    () => "dark",
  );

  const systemIsLight = useSyncExternalStore<boolean>(
    subscribeSystemLight,
    getSystemLightSnapshot,
    () => false,
  );

  const resolvedTheme: "dark" | "light" =
    theme === "system" ? (systemIsLight ? "light" : "dark") : theme;

  useEffect(() => {
    applyHtmlTheme(resolvedTheme);
  }, [resolvedTheme]);

  const setTheme = useCallback((next: ThemePreference) => {
    try {
      window.localStorage.setItem(STORAGE_KEY, next);
      window.dispatchEvent(new Event(THEME_EVENT));
    } catch {
      // Ignore storage write errors
    }
    const nextResolved =
      next === "system" ? (getSystemLightSnapshot() ? "light" : "dark") : next;
    applyHtmlTheme(nextResolved);
  }, []);

  const syncFromProfile = useCallback((pref: ThemePreference | null | undefined) => {
    if (!pref || (pref !== "dark" && pref !== "light" && pref !== "system")) return;
    try {
      const existing = window.localStorage.getItem(STORAGE_KEY);
      if (existing === "dark" || existing === "light" || existing === "system") {
        return;
      }
      window.localStorage.setItem(STORAGE_KEY, pref);
      window.dispatchEvent(new Event(THEME_EVENT));
    } catch {
      // Ignore storage write errors
    }
  }, []);

  return (
    <ThemeContext.Provider value={{ theme, resolvedTheme, setTheme, syncFromProfile }}>
      {children}
    </ThemeContext.Provider>
  );
}

export function useTheme(): ThemeContextValue {
  const ctx = useContext(ThemeContext);
  if (!ctx) {
    throw new Error("useTheme must be used inside ThemeProvider");
  }
  return ctx;
}
