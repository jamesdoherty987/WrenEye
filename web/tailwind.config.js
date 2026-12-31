/** @type {import('tailwindcss').Config} */
export default {
  content: ["./index.html", "./src/**/*.{js,ts,jsx,tsx}"],
  theme: {
    extend: {
      // Same palette as the website (site/src/index.css)
      colors: {
        ink: {
          950: "#050605",
          900: "#0a0b0a",
          850: "#101210",
          800: "#161916",
          700: "#1f231f",
          600: "#2c312c",
          500: "#434a43",
        },
        paper: "#edf0ea",
        pitch: { DEFAULT: "#5fd68a", deep: "#2a9a55" },
        wide: "#e8a645",
        post: "#7eb6d4",
        bad: "#f0736a",
      },
      fontFamily: {
        sans: ['"Archivo Variable"', "ui-sans-serif", "system-ui", "sans-serif"],
      },
    },
  },
  plugins: [],
};
