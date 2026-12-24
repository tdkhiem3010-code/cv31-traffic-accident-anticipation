"use client";

import React, { useState } from "react";
import { Activity, BarChart3, ShieldAlert } from "lucide-react";
import LivePredictor from "@/components/LivePredictor";
import BenchmarkDashboard from "@/components/BenchmarkDashboard";

export default function HomePage() {
  const [activeTab, setActiveTab] = useState<"predict" | "benchmarks">("predict");

  return (
    <main className="mx-auto max-w-[1440px] px-4 py-4 sm:px-6">
      {/* Compact Header */}
      <header className="mb-4 flex flex-col gap-3 border-b border-slate-800/80 pb-3.5 md:flex-row md:items-center md:justify-between">
        <div className="flex items-center gap-3">
          <div className="flex h-9 w-9 shrink-0 items-center justify-center rounded-xl bg-gradient-to-br from-cyan-500 to-blue-600 text-slate-950 shadow-lg shadow-cyan-500/20">
            <ShieldAlert className="h-5 w-5" />
          </div>
          <div>
            <div className="flex flex-wrap items-center gap-2">
              <span className="rounded bg-cyan-500/15 px-1.5 py-0.5 font-mono text-[11px] font-bold text-cyan-300 border border-cyan-500/30">
                CV-31
              </span>
              <h1 className="text-base font-bold tracking-tight text-slate-50 sm:text-lg">
                Dự báo sớm nguy cơ tai nạn giao thông từ camera hành trình
              </h1>
            </div>
            <p className="text-[11px] text-slate-400">
              Vision-based Traffic Accident Anticipation · Nexar (CVPRW 2025) · Nhóm 4 — Trần Đình Khiêm &amp; Đinh Quang Huy
            </p>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav className="flex rounded-xl border border-slate-800 bg-slate-900/90 p-1">
          <button
            onClick={() => setActiveTab("predict")}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "predict"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <Activity className="h-4 w-4" />
            Dự đoán Video
          </button>
          <button
            onClick={() => setActiveTab("benchmarks")}
            className={`inline-flex items-center gap-2 rounded-lg px-3.5 py-2 text-xs font-semibold transition ${
              activeTab === "benchmarks"
                ? "bg-cyan-500 text-slate-950 shadow"
                : "text-slate-300 hover:text-white"
            }`}
          >
            <BarChart3 className="h-4 w-4" />
            Thực nghiệm RQ1 &amp; RQ2
          </button>
        </nav>
      </header>

      {activeTab === "predict" ? <LivePredictor /> : <BenchmarkDashboard />}

      <footer className="mt-10 border-t border-slate-800/70 pt-4 text-center text-[11px] text-slate-500">
        Nguyên mẫu nghiên cứu học thuật môn Thị giác máy tính (CV-31). Không thay thế hệ thống an toàn ADAS thương mại.
      </footer>
    </main>
  );
}
