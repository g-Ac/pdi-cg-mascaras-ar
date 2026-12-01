/**
 * main.js — inicializacao e laco principal.
 *
 * Pipeline, uma volta completa:
 *
 *   webcam ──> canvas 320x240 ──> TensorFlow.js (FaceMesh)
 *                   │                     │
 *                   │                     └─> 468 pontos 3D
 *                   │                             │
 *                   │                             ├─> vertices da malha (Three.js)
 *                   │                             └─> contorno facial
 *                   │                                     │
 *                   └─────> OpenCV.js <───────────────────┘
 *                               │
 *                               ├─> máscara (convexHull + morfologia + blur)
 *                               ├─> textura corrigida (Lab + CLAHE + bilateral)
 *                               └─> iluminação estimada
 *                                       │
 *                                       └─> luz direcional da cena 3D
 *
 * Nenhuma etapa e decorativa: sem o OpenCV a malha nao tem textura nem luz;
 * sem o TensorFlow.js ela nao tem geometria.
 */

import './style.css'

import { Capture, imageFileToCanvas, WORK_WIDTH, WORK_HEIGHT } from './capture.js'
import { FaceModel, getFaceOvalIndices, NUM_LANDMARKS } from './vision/model.js'
import {
  loadOpenCV,
  pdiDefaults,
  buildFaceMask,
  transferColor,
  estimateLighting,
  showMask,
  applyMaskToAlpha,
} from './vision/opencv.js'
import { delaunay, orientTriangles, degenerateFraction } from './vision/delaunay.js'
import { Stage } from './scene/scene.js'
import { FaceSwapMesh } from './scene/faceMesh.js'
import { createGUI, createStats, setStatus, setMetrics, drawToDebug } from './ui.js'

/* ------------------------------------------------------------------ *
 *  Estado e parametros                                                 *
 * ------------------------------------------------------------------ */

const params = {
  ...pdiDefaults,
  depthScale: 1.0,
  smoothing: 0.55,
  wireframe: false,
  showBackdrop: true,
  lightingFromImage: true,
  lightBoost: 2.5,
  inferEvery: 2,
  textureEvery: 6,
  showDebug: true,
}

const state = {
  frame: 0,
  inferring: false,
  hasTopology: false,
  /** @type {number[]} topologia atual, guardada para auditar as UVs */
  topology: [],
  triangles: 0,
  /** @type {{canvas:HTMLCanvasElement, imageData:ImageData, points:any[]}|null} */
  target: null,
  lastFaceSeen: 0,
}

/* ------------------------------------------------------------------ *
 *  Elementos e canvases de trabalho                                    *
 * ------------------------------------------------------------------ */

const videoEl = document.getElementById('webcam')
const appEl = document.getElementById('app')
const debugPanel = document.getElementById('debug-panel')
const dbgTarget = document.getElementById('dbg-target')
const dbgTexture = document.getElementById('dbg-texture')
const dbgMask = document.getElementById('dbg-mask')
const dbgLandmarks = document.getElementById('dbg-landmarks')
const btnCapture = document.getElementById('btn-capture')
const btnClear = document.getElementById('btn-clear')
const inputFile = document.getElementById('input-file')

/** Canvas onde o OpenCV escreve a textura final aplicada na malha. */
const texCanvas = document.createElement('canvas')
texCanvas.width = WORK_WIDTH
texCanvas.height = WORK_HEIGHT
const texCtx = texCanvas.getContext('2d', { willReadFrequently: true })

/**
 * Quadro congelado: a copia sobre a qual a inferencia e o PDI trabalham, e
 * que o plano de fundo exibe.
 *
 * Existe para manter malha e video no MESMO instante. O laco de renderizacao
 * roda a 60 FPS enquanto a inferencia e assincrona e leva dezenas de
 * milissegundos; se o fundo mostrasse o quadro ao vivo, ele estaria varios
 * frames a frente dos landmarks e a malha apareceria deslocada, justamente na
 * direcao em que a cabeca esta se movendo.
 */
const frameCanvas = document.createElement('canvas')
frameCanvas.width = WORK_WIDTH
frameCanvas.height = WORK_HEIGHT
const frameCtx = frameCanvas.getContext('2d', { willReadFrequently: true })

const capture = new Capture(videoEl)
const model = new FaceModel()

/** @type {Stage} */
let stage
/** @type {FaceSwapMesh} */
let faceMesh
/** @type {number[]} */
let ovalIndices = []
let stats

/* ------------------------------------------------------------------ *
 *  Inicializacao                                                       *
 * ------------------------------------------------------------------ */

async function init() {
  try {
    setStatus('Carregando OpenCV.js e TensorFlow.js…')
    await Promise.all([loadOpenCV(), model.load()])
    ovalIndices = getFaceOvalIndices()

    // A cena e montada ANTES de pedir a camera. Se a permissao for negada ou
    // o computador nao tiver webcam, a aplicacao continua de pe e pode ser
    // usada com fotos carregadas de arquivo — em vez de ficar numa tela vazia.
    setStatus('Montando a cena 3D…')
    stage = new Stage(appEl, frameCanvas)
    faceMesh = new FaceSwapMesh(WORK_WIDTH, WORK_HEIGHT, NUM_LANDMARKS)
    // Registro da malha sobre o rosto filmado. Sem isto ela sai com metade do
    // tamanho do fundo e aparecem dois rostos na tela.
    faceMesh.worldScale = stage.worldScaleForOverlay(WORK_WIDTH)
    faceMesh.setTexture(texCanvas)
    faceMesh.addTo(stage.scene)

    stats = createStats()
    createGUI(params, {
      onWireframe: (v) => faceMesh.setWireframeVisible(v),
      onBackdrop: (v) => {
        stage.backdrop.visible = v
      },
      onDebug: (v) => debugPanel.classList.toggle('hidden', !v),
    })

    btnCapture.addEventListener('click', onCaptureTarget)
    btnClear.addEventListener('click', clearTarget)
    inputFile.addEventListener('change', onFileSelected)

    stage.renderer.setAnimationLoop(tick)

    // Webcam por ultimo, e sem derrubar o resto se falhar.
    setStatus('Pedindo acesso à webcam…')
    try {
      await capture.start()
      state.hasCamera = true
      btnCapture.disabled = false
      setStatus('Pronto — espelho 3D ativo. Capture um rosto-alvo para trocar.')
    } catch (camErr) {
      console.warn('[webcam]', camErr)
      state.hasCamera = false
      setStatus(`${describeError(camErr)} Você ainda pode usar "Carregar foto".`, true)
    }
  } catch (err) {
    console.error(err)
    setStatus(describeError(err), true)
  }
}

function describeError(err) {
  const name = err?.name ?? ''
  if (name === 'NotAllowedError') {
    return 'Acesso à webcam negado. Libere a câmera nas permissões do navegador e recarregue.'
  }
  if (name === 'NotFoundError') {
    return 'Nenhuma webcam encontrada neste computador.'
  }
  return `Falha ao inicializar: ${err?.message ?? err}`
}

/* ------------------------------------------------------------------ *
 *  Laco principal                                                      *
 * ------------------------------------------------------------------ */

function tick() {
  stats.begin()
  state.frame++

  const live = capture.grabFrame()
  if (live) {
    // O fundo nao e publicado aqui: ele so passa a exibir o quadro quando os
    // landmarks tirados dele ficam prontos, em processFrame().

    // A inferencia e assincrona e mais lenta que a renderizacao. Disparamos
    // sem await e deixamos a cena continuar a 60 FPS; a malha e atualizada
    // quando o resultado chega.
    if (!state.inferring && state.frame % params.inferEvery === 0) {
      state.inferring = true
      processFrame()
        .catch((err) => console.error('[pipeline]', err))
        .finally(() => {
          state.inferring = false
        })
    }
  }

  stage.render()
  stats.end()

  if (state.frame % 30 === 0) updateMetrics()
}

async function processFrame() {
  // Congela o quadro: inferencia, PDI e fundo precisam ver exatamente os
  // mesmos pixels.
  frameCtx.drawImage(capture.canvas, 0, 0)
  const imageData = frameCtx.getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)

  const points = await model.estimate(frameCanvas)

  // So agora o fundo passa a exibir este quadro — junto com os landmarks que
  // sairam dele.
  stage.markBackgroundDirty()

  if (params.showDebug) drawLandmarks(points)

  if (!points) {
    // Tolera perdas curtas de deteccao antes de esconder a malha.
    if (state.frame - state.lastFaceSeen > 30) faceMesh.onFaceLost()
    return
  }
  state.lastFaceSeen = state.frame

  // No espelho, UV e geometria sao a MESMA nuvem de pontos, entao qualquer
  // triangulacao valida serve e basta calcula-la na primeira deteccao.
  if (!state.hasTopology) rebuildTopology(points)

  faceMesh.depthScale = params.depthScale
  faceMesh.smoothing = params.smoothing
  faceMesh.updateGeometry(points)
  faceMesh.setVisible(true)

  const sourceMask = buildFaceMask(points, ovalIndices, WORK_WIDTH, WORK_HEIGHT, params)
  try {
    if (state.target) {
      updateSwapTexture(imageData, sourceMask)
    } else {
      updateMirrorTexture(imageData, sourceMask, points)
    }
  } finally {
    // Sem este delete o heap do WebAssembly cresce ate travar o navegador.
    sourceMask.delete()
  }
}

/**
 * Modo espelho (sem alvo): a malha mostra o proprio rosto do usuario.
 * Barato — nao envolve conversao de espaco de cor.
 */
function updateMirrorTexture(imageData, sourceMask, points) {
  texCtx.putImageData(imageData, 0, 0)
  applyMaskToAlpha(texCanvas, sourceMask)
  faceMesh.setUV(points)
  faceMesh.markTextureDirty()

  if (params.showDebug) {
    showMask(sourceMask, dbgMask)
    drawToDebug(texCanvas, dbgTexture)
  }
  applyLighting(imageData, sourceMask)
}

/**
 * Modo troca: a textura vem do rosto-alvo, corrigida para a iluminacao atual
 * do usuario. E a operacao cara do pipeline, entao roda a cada N frames.
 */
function updateSwapTexture(imageData, sourceMask) {
  if (state.frame % params.textureEvery !== 0) return

  const target = state.target
  // A mascara do alvo e reconstruida aqui para refletir, sem atraso, qualquer
  // mudanca nos parametros de morfologia feita pela UI.
  const targetMask = buildFaceMask(
    target.points,
    ovalIndices,
    WORK_WIDTH,
    WORK_HEIGHT,
    params
  )
  try {
    transferColor(target.imageData, imageData, targetMask, sourceMask, texCanvas, params)
    applyMaskToAlpha(texCanvas, targetMask)
    faceMesh.markTextureDirty()

    if (params.showDebug) {
      showMask(targetMask, dbgMask)
      drawToDebug(texCanvas, dbgTexture)
    }
  } finally {
    targetMask.delete()
  }

  applyLighting(imageData, sourceMask)
}

/**
 * Desenha os landmarks sobre o quadro que os gerou.
 *
 * E a checagem direta de "a IA esta vendo o rosto no lugar certo?". Se os
 * pontos caem sobre o rosto aqui, qualquer desalinhamento na cena 3D vem da
 * transformacao para o espaco de mundo, nao da deteccao — o que separa os
 * dois suspeitos sem precisar adivinhar.
 */
function drawLandmarks(points) {
  const ctx = dbgLandmarks.getContext('2d')
  const w = dbgLandmarks.width
  const h = dbgLandmarks.height
  ctx.clearRect(0, 0, w, h)
  ctx.drawImage(frameCanvas, 0, 0, w, h)
  if (!points) return

  const sx = w / WORK_WIDTH
  const sy = h / WORK_HEIGHT

  ctx.fillStyle = '#3ddc97'
  for (const p of points) ctx.fillRect(p.x * sx - 1, p.y * sy - 1, 2, 2)

  // Contorno usado pela mascara, em destaque.
  if (ovalIndices.length > 0) {
    ctx.strokeStyle = '#ff6b6b'
    ctx.lineWidth = 1.5
    ctx.beginPath()
    ovalIndices.forEach((idx, k) => {
      const p = points[idx]
      if (k === 0) ctx.moveTo(p.x * sx, p.y * sy)
      else ctx.lineTo(p.x * sx, p.y * sy)
    })
    ctx.closePath()
    ctx.stroke()
  }
}

/**
 * Recalcula a topologia da malha sobre uma nuvem de pontos.
 *
 * Tem de ser a nuvem que define as COORDENADAS DE TEXTURA. Uma triangulacao
 * de Delaunay so e garantidamente valida no conjunto em que foi calculada;
 * aplicada a um rosto em outra pose, parte dos triangulos se inverte. Quando
 * esses mesmos pontos sao as UVs, o mapeamento do triangulo invertido dobra
 * sobre si mesmo e a textura aparece esticada em faixas.
 *
 * Medido com landmarks em contornos duplos (labios, palpebras), como os do
 * FaceMesh: 2,2% de triangulos invertidos com a cabeca virada 10 graus e
 * 8,2% com 30 graus — dezenas rasgando ao mesmo tempo.
 */
function rebuildTopology(points) {
  const indices = orientTriangles(delaunay(points), points)
  faceMesh.setIndices(indices)
  state.topology = indices
  state.hasTopology = true
  state.triangles = indices.length / 3
}

function applyLighting(imageData, sourceMask) {
  const light = estimateLighting(imageData, sourceMask)
  stage.applyEstimatedLighting(light, {
    enabled: params.lightingFromImage,
    boost: params.lightBoost,
  })
  state.light = light
}

function updateMetrics() {
  const mem = model.memory()
  const mode = state.target ? 'troca' : 'espelho'
  const lit = state.light ? ` · luz ${(state.light.intensity * 100).toFixed(0)}%` : ''
  // So faz sentido no modo troca: e la que as UVs vem de uma nuvem de pontos
  // diferente da geometria e um triangulo invertido rasga a textura.
  const uv = state.target
    ? ` · ${(degenerateFraction(state.topology, state.target.points) * 100).toFixed(1)}% UV inválida`
    : ''
  setMetrics(
    `${mode} · ${state.triangles} triângulos · ${mem.numTensors} tensores · ` +
      `${model.backend} · modelo ${model.modelSource}${lit}${uv}`
  )
}

/* ------------------------------------------------------------------ *
 *  Rosto-alvo                                                          *
 * ------------------------------------------------------------------ */

async function onCaptureTarget() {
  const snap = capture.snapshot()
  await setTarget(snap, 'webcam')
}

async function onFileSelected(event) {
  const file = event.target.files?.[0]
  if (!file) return
  try {
    const canvas = await imageFileToCanvas(file)
    if (state.hasCamera) {
      await setTarget(canvas, 'arquivo')
    } else {
      // Sem webcam a foto assume o papel da camera: vira a imagem de entrada
      // do pipeline. Capturar o alvo e carregar outra foto produz a troca.
      capture.useStillImage(canvas)
      btnCapture.disabled = false
      setStatus(
        'Foto carregada como entrada. Use "Capturar rosto-alvo" e carregue outra foto para trocar.'
      )
    }
  } catch (err) {
    console.error(err)
    setStatus('Não consegui ler essa imagem.', true)
  } finally {
    event.target.value = ''
  }
}

async function setTarget(canvas, origin) {
  setStatus('Detectando rosto na imagem-alvo…')
  const points = await model.estimate(canvas)

  if (!points) {
    setStatus(
      'Nenhum rosto encontrado nessa imagem. Tente com o rosto mais centralizado e bem iluminado.',
      true
    )
    return
  }

  const imageData = canvas.getContext('2d', { willReadFrequently: true })
    .getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)

  state.target = { canvas, imageData, points }

  // A topologia passa a ser calculada sobre o rosto-ALVO, porque sao os
  // pontos dele que viram as coordenadas de textura. Mantendo a triangulacao
  // do primeiro frame do usuario, os triangulos que mudaram de orientacao
  // entre as duas poses rasgam a imagem em faixas.
  rebuildTopology(points)

  // A partir daqui cada vertice da malha do usuario busca sua cor no ponto
  // correspondente do rosto-alvo. E a troca propriamente dita.
  faceMesh.setUV(points)

  drawToDebug(canvas, dbgTarget)
  btnClear.disabled = false
  setStatus(`Rosto-alvo definido (${origin}). Mexa a cabeça — a malha é sua, a cara é dele.`)
}

function clearTarget() {
  state.target = null
  // Volta a triangular sobre o proprio usuario no proximo frame detectado.
  state.hasTopology = false
  btnClear.disabled = true
  const ctx = dbgTarget.getContext('2d')
  ctx.clearRect(0, 0, dbgTarget.width, dbgTarget.height)
  setStatus('Alvo removido — de volta ao espelho 3D.')
}

/* ------------------------------------------------------------------ *
 *  Limpeza                                                             *
 * ------------------------------------------------------------------ */

window.addEventListener('beforeunload', () => {
  capture.stop()
  model.dispose()
  faceMesh?.dispose()
  stage?.dispose()
})

/* ------------------------------------------------------------------ *
 *  Autoteste (?selftest)                                               *
 * ------------------------------------------------------------------ */

/**
 * Executa o pipeline com landmarks sinteticos e uma textura de orientacao,
 * sem depender de webcam. Serve para validar geometria, PDI e mapeamento de
 * textura — e para conferir que nada regrediu antes da apresentacao.
 */
async function initSelfTest() {
  try {
    setStatus('Executando autoteste…')
    const mod = await import('./selftest.js')
    const { results, points, indices } = await mod.runSelfTest()

    const texCanvas = mod.orientationTexture()
    stage = new Stage(appEl, texCanvas)
    stage.backdrop.visible = false

    faceMesh = new FaceSwapMesh(WORK_WIDTH, WORK_HEIGHT, NUM_LANDMARKS)
    faceMesh.worldScale = stage.worldScaleForOverlay(WORK_WIDTH)
    faceMesh.setIndices(indices)
    faceMesh.setUV(points)
    faceMesh.setTexture(texCanvas)
    faceMesh.addTo(stage.scene)
    faceMesh.smoothing = 0
    faceMesh.updateGeometry(points)
    faceMesh.setVisible(true)
    faceMesh.markTextureDirty()

    // Esta verificacao precisa da cena montada: a malha tem de cair
    // exatamente sobre o rosto do plano de fundo.
    mod.checkOverlayRegistration(stage, faceMesh)

    // Afasta a camera para caber a malha de teste. Os landmarks sinteticos
    // cobrem quase todo o quadro — um rosto real ocupa bem menos — e na
    // escala de registro isso nao caberia na tela. Feito DEPOIS da
    // verificacao acima, que mede o registro na pose inicial da camera.
    stage.camera.position.z = 7
    stage.controls.update()

    stats = createStats()
    stage.renderer.setAnimationLoop(() => {
      stats.begin()
      stage.render()
      stats.end()
    })

    const failed = mod.renderReport(results)
    setMetrics(`${indices.length / 3} triângulos sintéticos`)
    setStatus(
      failed > 0
        ? `Autoteste: ${failed} verificação(ões) falharam`
        : 'Autoteste: todas as verificações passaram',
      failed > 0
    )
  } catch (err) {
    console.error(err)
    setStatus(`Autoteste falhou: ${err?.message ?? err}`, true)
  }
}

if (new URLSearchParams(location.search).has('selftest')) {
  initSelfTest()
} else {
  init()
}
