"use client";

import React, { useEffect, useRef, useState } from "react";
import {
  BarChart3,
  ChevronDown,
  Cpu,
  Film,
  Radar,
  RefreshCw,
  ShieldAlert,
} from "lucide-react";
import ADASLiveCockpit from "@/components/ADASLiveCockpit";
import LivePredictor, { type HealthResponse } from "@/components/LivePredictor";
import BenchmarkDashboard from "@/components/BenchmarkDashboard";

type ActiveView = "live" | "batch" | "benchmarks";

const DEFAULT_API = process.env.NEXT_PUBLIC_API_URL || "http://127.0.0.1:8000";

export default function HomePage() {
  const [view, setView] = useState<ActiveView>("live");
  const [apiUrl, setApiUrl] = useState<string>(DEFAULT_API);
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [checking, setChecking] = useState<boolean>(false);
  const [serverOpen, setServerOpen] = useState<boolean>(false);
  const popoverRef = useRef<HTMLDivElement | null>(null);

  const checkBackend = async (urlToCheck: string, silent = false) => {
    if (!silent) setChecking(true);
    try {
      const res = await fetch(`${urlToCheck.replace(/\/$/, "")}/api/health`, {
        signal: AbortSignal.timeout(3000),
      });
      if (!res.ok) throw new Error(`HTTP ${res.status}`);
      const data: HealthResponse = await res.json();
      setHealth(data);
    } catch {
      setHealth(null);
    } finally {
      if (!silent) setChecking(false);
    }
  };

  useEffect(() => {
    const paramApi = new URLSearchParams(window.location.search).get("api")?.trim();
    const initial = paramApi && /^https?:\/\//i.test(paramApi) ? paramApi : DEFAULT_API;
    setApiUrl(initial);
    checkBackend(initial);
  }, []);

  // Auto-reconnect every 2.5s while backend is still booting (stops once connected)
  useEffect(() => {
    if (health) return;
    const id = window.setInterval(() => {
      checkBackend(apiUrl, true);
    }, 2500);
    return () => window.clearInterval(id);
  }, [health, apiUrl]);

  useEffect(() => {
    if (!serverOpen) return;
    const onDown = (e: MouseEvent) => {
      if (popoverRef.current && !popoverRef.current.contains(e.target as Node)) {
        setServerOpen(false);
      }
    };
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setServerOpen(false);
    };
    document.addEventListener("mousedown", onDown);
    document.addEventListener("keydown", onKey);
    return () => {
      document.removeEventListener("mousedown", onDown);
      document.removeEventListener("keydown", onKey);
    };
  }, [serverOpen]);

  const gpuShort = health?.gpu_name
    ? health.gpu_name.replace(/^NVIDIA\s+GeForce\s+/i, "")
    : health
    ? health.device.toUpperCase()
    : "Chưa kết nối GPU";

  return (
    <div className="min-h-dvh flex flex-col overflow-x-clip">
      {/* Single Unified Command Header */}
      <header className="sticky top-0 z-30 border-b border-slate-800/80 bg-[#050811]/90 backdrop-blur-md">
        <div className="mx-auto flex max-w-[1480px] flex-wrap items-center justify-between gap-2.5 px-3 py-2.5 sm:px-6">
          {/* Brand */}
          <div className="flex min-w-0 items-center gap-2.5">
            <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-400 to-blue-600 text-slate-950 shadow-md shadow-cyan-500/20">
              <ShieldAlert className="h-5 w-5" aria-hidden="true" />
            </div>
            <div className="min-w-0 leading-tight">
              <div className="flex items-center gap-2">
                <h1 className="truncate text-sm font-bold tracking-tight text-slate-50 sm:text-base">
                  CV-31 ADAS
                </h1>
                <span className="hidden sm:inline-block rounded-md border border-cyan-500/30 bg-cyan-500/10 px-1.5 py-0.5 font-mono text-[10px] font-semibold uppercase tracking-wider text-cyan-300">
                  Anticipation
                </span>
              </div>
              <p className="hidden sm:block text-[11px] text-slate-400">
                Dự báo sớm nguy cơ tai nạn giao thông
              </p>
            </div>
          </div>

          {/* Primary 3-Mode Segmented Navigation */}
          <nav
            aria-label="Chế độ hệ thống"
            className="order-3 grid w-full grid-cols-3 gap-1 rounded-xl border border-slate-800/90 bg-surface-card p-1 sm:order-2 sm:flex sm:w-auto"
          >
            {[
              { id: "live" as const, label: "ADAS Trực tiếp", shortLabel: "ADAS Live", icon: Radar },
              { id: "batch" as const, label: "Phân tích Sâu", shortLabel: "Phân tích", icon: Film },
              { id: "benchmarks" as const, label: "Kết quả Nghiên cứu", shortLabel: "Nghiên cứu", icon: BarChart3 },
            ].map(({ id, label, shortLabel, icon: Icon }) => {
              const active = view === id;
              return (
                <button
                  key={id}
                  type="button"
                  onClick={() => setView(id)}
                  aria-current={active ? "page" : undefined}
                  className={`flex items-center justify-center gap-1.5 rounded-lg px-2 py-2 text-[11px] font-semibold transition-colors cursor-pointer sm:px-3.5 sm:text-xs ${
                    active
                      ? "bg-cyan-400 text-slate-950 shadow-sm"
                      : "text-slate-300 hover:bg-slate-800/70 hover:text-white"
                  }`}
                >
                  <Icon className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span className="sm:hidden truncate">{shortLabel}</span>
                  <span className="hidden sm:inline whitespace-nowrap">{label}</span>
                </button>
              );
            })}
          </nav>

          {/* Compact Engine Status Pill + Progressive-Disclosure Popover */}
          <div ref={popoverRef} className="relative order-2 shrink-0 sm:order-3">
            <button
              type="button"
              onClick={() => setServerOpen((o) => !o)}
              aria-expanded={serverOpen}
              aria-label="Cấu hình kết nối máy chủ GPU"
              className="inline-flex h-9 items-center gap-1.5 rounded-xl border border-slate-800 bg-surface-card px-2.5 text-xs font-medium text-slate-200 hover:border-slate-700 hover:bg-slate-800/70 transition-colors cursor-pointer sm:gap-2 sm:px-3"
            >
              <span
                className={`h-2 w-2 shrink-0 rounded-full ${
                  health ? "bg-emerald-400" : "bg-amber-400"
                }`}
                aria-hidden="true"
              />
              <Cpu className="h-3.5 w-3.5 text-slate-400 hidden sm:block" aria-hidden="true" />
              <span className="font-mono text-[11px] max-w-[96px] sm:max-w-[140px] truncate">{gpuShort}</span>
              <ChevronDown
                className={`h-3.5 w-3.5 text-slate-400 transition-transform duration-150 ${
                  serverOpen ? "rotate-180" : ""
                }`}
                aria-hidden="true"
              />
            </button>

            {serverOpen && (
              <div className="absolute right-0 mt-2 w-80 rounded-2xl border border-slate-700/80 bg-[#0d1426] p-4 shadow-2xl shadow-black/60 z-40 space-y-3">
                <div className="flex items-center justify-between">
                  <span className="text-xs font-semibold text-slate-100">
                    Máy chủ xử lý GPU (FastAPI)
                  </span>
                  <span
                    className={`rounded-full px-2 py-0.5 text-[10px] font-bold ${
                      health
                        ? "bg-emerald-500/15 text-emerald-300 border border-emerald-500/30"
                        : "bg-amber-500/15 text-amber-300 border border-amber-500/30"
                    }`}
                  >
                    {health ? "Sẵn sàng" : "Ngoại tuyến"}
                  </span>
                </div>

                <div className="space-y-1.5">
                  <label htmlFor="api-endpoint" className="block text-[11px] text-slate-400">
                    Địa chỉ API (Local hoặc Cloudflare Tunnel)
                  </label>
                  <input
                    id="api-endpoint"
                    type="url"
                    value={apiUrl}
                    onChange={(e) => setApiUrl(e.target.value)}
                    placeholder="http://127.0.0.1:8000"
                    className="w-full rounded-lg border border-slate-700 bg-slate-950 px-3 py-2 font-mono text-xs text-slate-100 placeholder:text-slate-600 focus:border-cyan-400 focus:outline-none"
                  />
                </div>

                <button
                  type="button"
                  onClick={() => checkBackend(apiUrl)}
                  disabled={checking}
                  className="flex w-full items-center justify-center gap-2 rounded-lg bg-cyan-400 px-3 py-2 text-xs font-bold text-slate-950 hover:bg-cyan-300 disabled:opacity-50 transition-colors cursor-pointer"
                >
                  <RefreshCw className={`h-3.5 w-3.5 ${checking ? "animate-spin" : ""}`} aria-hidden="true" />
                  {checking ? "Đang kiểm tra..." : "Kết nối lại"}
                </button>

                {!health && (
                  <p className="text-[11px] leading-relaxed text-slate-400">
                    Mở <code className="font-mono text-slate-300">cv31.bat</code> trên máy có GPU để phân tích video mới. Tab{" "}
                    <button
                      type="button"
                      onClick={() => {
                        setView("benchmarks");
                        setServerOpen(false);
                      }}
                      className="font-semibold text-cyan-400 hover:underline cursor-pointer"
                    >
                      Kết quả Nghiên cứu
                    </button>{" "}
                    luôn xem được không cần GPU.
                  </p>
                )}
              </div>
            )}
          </div>
        </div>
      </header>

      {/* Main Content Workspace */}
      <main className="mx-auto w-full max-w-[1480px] flex-1 px-4 py-4 sm:px-6">
        {view === "live" && (
          <ADASLiveCockpit apiUrl={apiUrl} backendConnected={Boolean(health)} />
        )}
        {view === "batch" && (
          <LivePredictor apiUrl={apiUrl} health={health} />
        )}
        {view === "benchmarks" && <BenchmarkDashboard />}
      </main>

      <footer className="mt-auto border-t border-slate-800/60 py-3.5 px-4 text-center text-[11px] text-slate-500">
        CV-31 · Trần Đình Khiêm &amp; Đinh Quang Huy · Khoa CNTT, Trường Đại học Đại Nam · Nguyên mẫu nghiên cứu học thuật
      </footer>
    </div>
  );
}
