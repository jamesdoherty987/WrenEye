import { Nav } from "./components/Nav";
import { Hero } from "./components/Hero";
import { Ticker } from "./components/Ticker";
import { Calls } from "./components/Calls";
import { Statement } from "./components/Statement";
import { Features } from "./components/Features";
import { Faq } from "./components/Faq";
import { Cta } from "./components/Cta";
import { Footer } from "./components/Footer";

export function App() {
  return (
    <>
      <Nav />
      <main>
        <Hero />
        <Ticker />
        <Calls />
        <Statement />
        <Features />
        <Faq />
        <Cta />
      </main>
      <Footer />
    </>
  );
}
