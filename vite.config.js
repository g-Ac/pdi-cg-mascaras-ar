import { defineConfig } from 'vite'

// base: './' faz os assets serem referenciados por caminho relativo, o que
// permite publicar em GitHub Pages (/<repo>/), Vercel ou Netlify sem alterar
// a configuracao. Ver "Dicas tecnicas" do enunciado.
export default defineConfig({
  base: './',
  server: {
    host: true, // permite testar de outro dispositivo da rede (npm run dev -- --host)
  },
  build: {
    target: 'esnext',
    // OpenCV.js e TensorFlow.js geram bundles grandes; o aviso padrao (500 kB)
    // so polui o log da build.
    chunkSizeWarningLimit: 8000,
  },
})
