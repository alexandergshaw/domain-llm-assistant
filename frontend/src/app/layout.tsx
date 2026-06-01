import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "domain-llm-assistant",
  description: "Local chat UI for your domain language model",
};

export default function RootLayout({
  children,
}: Readonly<{
  children: React.ReactNode;
}>) {
  return (
    <html lang="en" className="h-full">
      <body className="h-full antialiased">{children}</body>
    </html>
  );
}
