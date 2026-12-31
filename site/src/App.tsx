import { Nav } from "./components/Nav";
import { Hero } from "./components/Hero";
import { HowItWorks } from "./components/HowItWorks";
import { TryIt } from "./components/TryIt";
import { TestShots } from "./components/TestShots";
import { Compare } from "./components/Compare";
import { Faq } from "./components/Faq";
import { Cta } from "./components/Cta";
import { Footer } from "./components/Footer";

export function App() {
  return (
    <>
      <Nav />
      <main>
        <Hero />
        <HowItWorks />
        <TryIt />
        <TestShots />
        <Compare />
        <Faq />
        <Cta />
      </main>
      <Footer />
    </>
  );
}
