import type { Metadata } from "next";
import { Inter, JetBrains_Mono } from "next/font/google";
import { ThemeProvider } from "@/components/ThemeProvider";
import { ToastProvider } from "@/components/ToastProvider";
import "./globals.css";

const inter = Inter({
  variable: "--font-inter",
  subsets: ["latin"],
  display: "swap",
});

const jetbrainsMono = JetBrains_Mono({
  variable: "--font-jetbrains-mono",
  subsets: ["latin"],
  display: "swap",
});

export const metadata: Metadata = {
  metadataBase: new URL("https://sutradb-cloud.vercel.app"),
  title: {
    default: "SutraDB Cloud — Memory Infrastructure for AI Applications",
    template: "%s · SutraDB Cloud",
  },
  description:
    "Hybrid vector and BM25 retrieval, time-aware ranking, and durable agent memory—0.197 ms 1%-filtered and 0.372 ms 5%-filtered on 50K × 768d, local or managed cloud.",
  openGraph: {
    title: "SutraDB Cloud — Memory Infrastructure for AI Applications",
    description:
      "Provision an isolated namespace in seconds. Sub-millisecond filtered hybrid search backed by Rust SIMD, TTL/superseding, and Cloudflare R2 durability.",
    siteName: "SutraDB Cloud",
    type: "website",
  },
  twitter: {
    card: "summary_large_image",
    title: "SutraDB Cloud — Memory Infrastructure for AI Applications",
    description:
      "0.372 ms 5%-filtered hybrid retrieval, 100% Hybrid Hit@1, Time-Decay RRF, and Cloudflare R2 durability.",
  },
};

const THEME_INIT_SCRIPT = `(function(){try{var t=localStorage.getItem('sutra-theme')||'dark';var r=t==='system'?(window.matchMedia&&window.matchMedia('(prefers-color-scheme: light)').matches?'light':'dark'):t;var h=document.documentElement;if(r==='light'){h.classList.remove('dark');h.classList.add('light');}else{h.classList.remove('light');h.classList.add('dark');}}catch(e){}})();`;

export default function RootLayout({ children }: LayoutProps<"/">) {
  return (
    <html
      lang="en"
      suppressHydrationWarning
      className={`${inter.variable} ${jetbrainsMono.variable} dark h-full antialiased`}
    >
      <head>
        <script dangerouslySetInnerHTML={{ __html: THEME_INIT_SCRIPT }} />
      </head>
      <body className="min-h-full bg-[var(--canvas)] text-[var(--text)] font-sans flex flex-col selection:bg-[var(--brand)]/25 selection:text-[var(--text)]">
        <ThemeProvider>
          <ToastProvider>{children}</ToastProvider>
        </ThemeProvider>
      </body>
    </html>
  );
}
