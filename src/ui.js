/**
 * ui.js — painel de controle (lil-gui) e medidor de desempenho (stats.js).
 *
 * O enunciado exige que os parametros das operacoes de PDI sejam ajustaveis
 * pela interface e que o FPS apareca na tela. Os dois requisitos vivem aqui.
 */

import GUI from 'lil-gui'
import Stats from 'stats.js'

const statusEl = document.getElementById('status-text')
const statusBar = document.getElementById('status-bar')
const metricsEl = document.getElementById('status-metrics')

export function setStatus(text, isError = false) {
  statusEl.textContent = text
  statusBar.classList.toggle('error', isError)
}

export function setMetrics(text) {
  metricsEl.textContent = text
}

/** Medidor de FPS no canto inferior direito. */
export function createStats() {
  const stats = new Stats()
  stats.showPanel(0) // 0 = FPS
  const dom = stats.dom
  dom.style.position = 'fixed'
  dom.style.left = 'auto'
  dom.style.top = 'auto'
  dom.style.right = '12px'
  dom.style.bottom = '12px'
  dom.style.zIndex = '10'
  document.body.appendChild(dom)
  return stats
}

/**
 * Monta o painel de parametros.
 *
 * @param {object} params objeto mutavel lido pelo loop a cada frame
 * @param {object} handlers callbacks para acoes que precisam de efeito imediato
 */
export function createGUI(params, handlers = {}) {
  const gui = new GUI({ title: 'Pipeline PDI → IA → CG' })

  const pdi = gui.addFolder('Processamento de imagens (OpenCV.js)')
  pdi
    .add(params, 'maskErode', 0, 12, 1)
    .name('Erosão da máscara (px)')
    .onChange(() => handlers.onMaskChange?.())
  pdi
    .add(params, 'maskFeather', 0, 41, 2)
    .name('Suavização da borda')
    .onChange(() => handlers.onMaskChange?.())
  pdi.add(params, 'jawFeather', 0, 100, 1).name('Suavização do maxilar (%)')
  pdi.add(params, 'preserveExpressions').name('Preservar olhos e lábios')
  pdi.add(params, 'colorStrength', 0, 1, 0.01).name('Transferência de cor (Lab)')
  pdi.add(params, 'bilateral', 0, 15, 1).name('Filtro bilateral (d)')
  pdi.add(params, 'claheEnabled').name('CLAHE (equalização)')
  pdi.add(params, 'claheClip', 0.5, 8, 0.1).name('CLAHE — clip limit')
  pdi.add(params, 'skinSegmentation').name('Segmentação de pele (YCrCb)')
  pdi.add(params, 'skinTolerance', -20, 40, 1).name('Pele — tolerância')

  const cg = gui.addFolder('Computação gráfica (Three.js)')
  cg.add(params, 'identityMorph', 0, 1, 0.01).name('Assumir o rosto do alvo')
  cg.add(params, 'depthScale', 0, 3, 0.05).name('Escala de profundidade')
  cg.add(params, 'smoothing', 0, 0.95, 0.01).name('Suavização da profundidade')
  cg.add(params, 'inspect3D').name('Vista 3D (orbitar)').onChange((v) => handlers.onInspect3D?.(v))
  cg.add(params, 'attenuateOnTurn').name('Atenuar troca em perfil')
  cg.add(params, 'wireframe').name('Mostrar malha').onChange((v) => handlers.onWireframe?.(v))
  cg.add(params, 'showBackdrop').name('Fundo com webcam').onChange((v) => handlers.onBackdrop?.(v))
  cg.add(params, 'lightingFromImage').name('Luz estimada da imagem')
  cg.add(params, 'lightBoost', 0, 6, 0.1).name('Ganho da luz')

  const perf = gui.addFolder('Desempenho')
  perf.add(params, 'inferEvery', 1, 6, 1).name('Inferência a cada N frames')
  perf.add(params, 'textureEvery', 1, 20, 1).name('Textura a cada N frames')
  perf.add(params, 'showDebug').name('Painéis de inspeção').onChange((v) => handlers.onDebug?.(v))
  perf.close()

  return gui
}

/** Copia um canvas para um canvas menor do painel de inspecao. */
export function drawToDebug(source, destCanvas) {
  const ctx = destCanvas.getContext('2d')
  ctx.clearRect(0, 0, destCanvas.width, destCanvas.height)
  ctx.drawImage(source, 0, 0, destCanvas.width, destCanvas.height)
}
