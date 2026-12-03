import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "MedCore General Hospital — RAG Policy Knowledge Assistant",
  description:
    "Domain-specific Retrieval-Augmented Generation (RAG) assistant with Hybrid RRF search, traceable chunk citations, abstention, and backend RBAC.",
};

export default function RootLayout({
  children,
}: {
  children: React.ReactNode;
}) {
  return (
    <html lang="en">
      <body className="antialiased min-h-screen">{children}</body>
    </html>
  );
}
