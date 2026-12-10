"use client";

import {
  createContext,
  useCallback,
  useContext,
  useEffect,
  useState,
  type ReactNode,
} from "react";
import { useTheme } from "@/components/ThemeProvider";
import type { DashboardUsageResponse, Profile } from "@/lib/types";

interface DashboardContextValue {
  profile: Profile;
  updateProfileLocal: (patch: Partial<Profile>) => void;
  sutraPublicUrl: string;
  usageData: DashboardUsageResponse | null;
  usageLoading: boolean;
  usageError: string | null;
  refreshUsage: () => Promise<void>;
}

const DashboardContext = createContext<DashboardContextValue | null>(null);

export function DashboardProvider({
  profile: initialProfile,
  sutraPublicUrl,
  children,
}: {
  profile: Profile;
  sutraPublicUrl: string;
  children: ReactNode;
}) {
  const { syncFromProfile } = useTheme();
  const [profile, setProfile] = useState<Profile>(initialProfile);
  const [usageData, setUsageData] = useState<DashboardUsageResponse | null>(null);
  const [usageLoading, setUsageLoading] = useState<boolean>(true);
  const [usageError, setUsageError] = useState<string | null>(null);

  useEffect(() => {
    syncFromProfile(initialProfile.theme_preference);
  }, [initialProfile.theme_preference, syncFromProfile]);

  const updateProfileLocal = useCallback((patch: Partial<Profile>) => {
    setProfile((prev) => ({ ...prev, ...patch }));
  }, []);

  const loadUsage = useCallback(async () => {
    const res = await fetch("/api/usage", {
      method: "GET",
      cache: "no-store",
    });
    const json = (await res.json()) as DashboardUsageResponse & { error?: string };
    if (!res.ok) {
      throw new Error(json.error || `Failed to load usage (HTTP ${res.status})`);
    }
    return json;
  }, []);

  const refreshUsage = useCallback(async () => {
    setUsageLoading(true);
    setUsageError(null);
    try {
      const json = await loadUsage();
      setUsageData(json);
    } catch (err) {
      setUsageError(
        err instanceof Error ? err.message : "Failed to load tenant usage metrics.",
      );
    } finally {
      setUsageLoading(false);
    }
  }, [loadUsage]);

  useEffect(() => {
    let active = true;
    loadUsage()
      .then((json) => {
        if (!active) return;
        setUsageData(json);
        setUsageError(null);
      })
      .catch((err: unknown) => {
        if (!active) return;
        setUsageError(
          err instanceof Error ? err.message : "Failed to load tenant usage metrics.",
        );
      })
      .finally(() => {
        if (active) setUsageLoading(false);
      });
    return () => {
      active = false;
    };
  }, [loadUsage]);

  return (
    <DashboardContext.Provider
      value={{
        profile,
        updateProfileLocal,
        sutraPublicUrl,
        usageData,
        usageLoading,
        usageError,
        refreshUsage,
      }}
    >
      {children}
    </DashboardContext.Provider>
  );
}

export function useDashboard(): DashboardContextValue {
  const ctx = useContext(DashboardContext);
  if (!ctx) {
    throw new Error("useDashboard must be used within DashboardProvider");
  }
  return ctx;
}
