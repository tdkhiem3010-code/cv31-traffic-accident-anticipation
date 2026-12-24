import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "CV-31 | Dự báo sớm nguy cơ tai nạn giao thông từ camera hành trình",
  description:
    "Hệ thống dự báo sớm nguy cơ va chạm giao thông (Vision-based Traffic Accident Anticipation) trên tập Nexar Dashcam — Nhóm 4.",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="vi" className="dark">
      <body className="min-h-screen antialiased selection:bg-cyan-500/30 selection:text-cyan-100">
        {children}
      </body>
    </html>
  );
}
