/**
 * main.js — inicializacao e laco principal.
 *
 * Pipeline, uma volta completa:
 *
 *   webcam ──> canvas 640x480 ──> TensorFlow.js (FaceMesh)
 *                   │                     │
 *                   │                     └─> 468 pontos 3D
 *                   │                             │
 *                   │                             ├─> vertices da malha (Three.js)
 *                   │                             └─> contorno facial
 *                   │                                     │
 *                   └─ 320x240 ──> OpenCV.js <───────────┘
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

import { FACES, CANONICAL } from 'face-mesh-face-geometry/geometry'

import { Capture, imageFileToCanvas, WORK_WIDTH, WORK_HEIGHT } from './capture.js'
import {
  FaceModel,
  getFaceOvalIndices,
  getFaceRegions,
  faceYaw,
  swapOpacityForPose,
  EXPRESSION_CONTOURS,
  NUM_LANDMARKS,
} from './vision/model.js'
import {
  loadOpenCV,
  pdiDefaults,
  buildFaceMask,
  buildSwapBlendMask,
  transferColor,
  estimateLighting,
  showMask,
  applyMaskToAlpha,
} from './vision/opencv.js'
import {
  faceFrame,
  toCanonical,
  fromCanonical,
  morphIdentity,
  visibleTriangles,
} from './vision/faceFrame.js'
import { Stage } from './scene/scene.js'
import { FaceSwapMesh } from './scene/faceMesh.js'
import { createGUI, createStats, setStatus, setMetrics, drawToDebug } from './ui.js'

/* ------------------------------------------------------------------ *
 *  Estado e parametros                                                 *
 * ------------------------------------------------------------------ */

const TRACKING_GRACE_MS = 120

const params = {
  ...pdiDefaults,
  /** 0 = o proprio rosto; 1 = as proporcoes do alvo com a sua expressao. */
  identityMorph: 1.0,
  depthScale: 1.0,
  smoothing: 0.55,
  wireframe: false,
  inspect3D: false,
  // Ligada por padrao: alem de ~30 graus de diferenca para a foto do alvo,
  // um terco da malha fica sem textura utilizavel. Desvanecer e muito melhor
  // do que mostrar o rosto esburacado.
  attenuateOnTurn: true,
  showBackdrop: true,
  lightingFromImage: true,
  lightBoost: 2.5,
  inferEvery: 1,
  textureEvery: 6,
  showDebug: true,
}

const state = {
  frame: 0,
  inferring: false,
  lastInferenceFrame: 0,
  lastTrackedAt: null,
  tracking: 'aguardando vídeo',
  /** @type {{imageData:ImageData, points:any[], yaw:number, lastTextureFrame:number|null, canonShape:Float32Array, canonNeutral:Float32Array|null}|null} */
  target: null,
  /** Ultimos landmarks do usuario: viram o "neutro" ao capturar um alvo. */
  lastPoints: null,
  /** Triangulos deixados de fora por nao aparecerem na foto do alvo. */
  hiddenTriangles: 0,
  /** Triangulos escondidos neste quadro por esticarem a textura. */
  culled: 0,
  targetRequest: 0,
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

const blendCanvas = document.createElement('canvas')
blendCanvas.width = WORK_WIDTH
blendCanvas.height = WORK_HEIGHT

/** Quadro congelado usado pela inferência e pelo PDI. */
const frameCanvas = document.createElement('canvas')
frameCanvas.width = WORK_WIDTH
frameCanvas.height = WORK_HEIGHT
const frameCtx = frameCanvas.getContext('2d', { willReadFrequently: true })

// O upload da textura acontece ao renderizar. O próximo quadro de inferência
// não pode sobrescrever o que já foi publicado com a malha anterior.
const backdropCanvas = document.createElement('canvas')
backdropCanvas.width = WORK_WIDTH
backdropCanvas.height = WORK_HEIGHT
const backdropCtx = backdropCanvas.getContext('2d')

const capture = new Capture(videoEl)
const model = new FaceModel()

/** @type {Stage} */
let stage
/** @type {FaceSwapMesh} */
let faceMesh
/** @type {number[]} */
let ovalIndices = []
/** @type {{leftEye:number[], rightEye:number[], lips:number[]}} */
let faceRegions = { leftEye: [], rightEye: [], lips: [] }

// Buffers reaproveitados a cada quadro: 468 pontos reconstruidos por frame
// alocariam muito lixo a 60 FPS.
let canonLive = null
let canonShape = null
let posedPoints = null
let stats

/* ------------------------------------------------------------------ *
 *  Inicializacao                                                       *
 * ------------------------------------------------------------------ */

async function init() {
  try {
    setStatus('Carregando OpenCV.js e TensorFlow.js…')
    await Promise.all([loadOpenCV(), model.load()])
    ovalIndices = getFaceOvalIndices()
    faceRegions = getFaceRegions()

    // A cena e montada ANTES de pedir a camera. Se a permissao for negada ou
    // o computador nao tiver webcam, a aplicacao continua de pe e pode ser
    // usada com fotos carregadas de arquivo — em vez de ficar numa tela vazia.
    setStatus('Montando a cena 3D…')
    stage = new Stage(appEl, backdropCanvas)
    faceMesh = new FaceSwapMesh(WORK_WIDTH, WORK_HEIGHT, NUM_LANDMARKS)
    faceMesh.worldScale = stage.unitsPerPixel
    faceMesh.setIndices(FACES)
    faceMesh.setTexture(texCanvas)
    faceMesh.addTo(stage.scene)

    stats = createStats()
    createGUI(params, {
      onWireframe: (v) => faceMesh.setWireframeVisible(v),
      onInspect3D: (v) => {
        stage.setInspectionMode(v)
        faceMesh.setInspectionMode(v)
      },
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

  // Só amostra o vídeo quando houver capacidade para analisar o quadro.
  if (!state.inferring && state.frame - state.lastInferenceFrame >= params.inferEvery && capture.grabFrame()) {
    state.inferring = true
    state.lastInferenceFrame = state.frame
    processFrame()
      .catch((err) => console.error('[pipeline]', err))
      .finally(() => {
        state.inferring = false
      })
  }

  stage.render()
  stats.end()

  if (state.frame % 30 === 0) updateMetrics()
}

async function processFrame() {
  frameCtx.drawImage(capture.canvas, 0, 0)
  const trackingFrame = capture.isStill ? frameCanvas : capture.trackingCanvas
  let points = await model.estimate(trackingFrame)

  if (!points && state.tracking === 'rastreando') {
    // O FaceMesh limpa a região anterior ao perder o rosto. A nova tentativa
    // faz uma busca completa e analisa o mesmo quadro congelado.
    points = await model.estimate(trackingFrame)
  }

  if (!points && state.lastTrackedAt !== null && performance.now() - state.lastTrackedAt < TRACKING_GRACE_MS) {
    // Mantém juntos a imagem e a malha do último quadro alinhado.
    state.tracking = 'recuperando rosto'
    return
  }

  if (points && trackingFrame !== frameCanvas) {
    const scale = WORK_WIDTH / trackingFrame.width
    points = points.map(({ x, y, z = 0 }) => ({ x: x * scale, y: y * scale, z: z * scale }))
  }

  if (params.showDebug) drawLandmarks(dbgLandmarks, frameCanvas, points)

  if (points) {
    const imageData = frameCtx.getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)
    const sourceMask = buildFaceMask(
      points,
      ovalIndices,
      WORK_WIDTH,
      WORK_HEIGHT,
      params,
      imageData
    )
    try {
      if (state.target) {
        updateSwapTexture(imageData, sourceMask)
        updateSwapBlend(points)
        const opacity = params.attenuateOnTurn ? swapOpacityForPose(points, state.target.yaw) : 1
        faceMesh.setWebcamOpacity(opacity)
      } else {
        updateMirrorTexture(imageData, sourceMask, points)
        faceMesh.setBlendMask(null)
        faceMesh.setWebcamOpacity(1)
      }

      faceMesh.depthScale = params.depthScale
      faceMesh.smoothing = params.smoothing
      // A malha recebe a forma do alvo; a mascara de mistura continua no
      // espaco da webcam, por isso os dois conjuntos de pontos.
      const geom = geometryPoints(points)
      state.culled = faceMesh.cullStretchedTriangles(
        geom,
        state.target ? state.target.points : points
      )
      faceMesh.updateGeometry(geom, points)
      faceMesh.setVisible(true)
      // Guardado para virar o "neutro" do usuario na proxima captura de alvo.
      state.lastPoints = points
      state.lastTrackedAt = performance.now()
      state.tracking = 'rastreando'
    } finally {
      sourceMask.delete()
    }
  } else {
    faceMesh.onFaceLost()
    state.lastTrackedAt = null
    state.tracking = 'sem rosto'
  }

  backdropCtx.drawImage(frameCanvas, 0, 0)
  stage.markBackgroundDirty()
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
  const target = state.target
  const firstTexture = target.lastTextureFrame === null
  // A inferencia pode sempre terminar entre os multiplos de textureEvery.
  if (!firstTexture && state.frame - target.lastTextureFrame < params.textureEvery) return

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
    if (firstTexture) faceMesh.setUV(target.points)
    faceMesh.markTextureDirty()
    target.lastTextureFrame = state.frame

    if (params.showDebug) drawToDebug(texCanvas, dbgTexture)
  } finally {
    targetMask.delete()
  }

  applyLighting(imageData, sourceMask)
}

// A borda acompanha cada detecção, mesmo quando a textura corrigida é reutilizada.
function updateSwapBlend(points) {
  const expressions = params.preserveExpressions ? EXPRESSION_CONTOURS : []
  const mask = buildSwapBlendMask(points, ovalIndices, WORK_WIDTH, WORK_HEIGHT, params.jawFeather, expressions)
  try {
    showMask(mask, blendCanvas)
  } finally {
    mask.delete()
  }

  faceMesh.setBlendMask(blendCanvas)
  if (params.showDebug) drawToDebug(blendCanvas, dbgMask)
}

/** Exibe os pontos na mesma imagem usada na detecção. */
function drawLandmarks(canvas, source, points) {
  const ctx = canvas.getContext('2d')
  const w = canvas.width
  const h = canvas.height
  ctx.clearRect(0, 0, w, h)
  ctx.drawImage(source, 0, 0, w, h)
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
 * Pontos que definem a GEOMETRIA da malha neste quadro.
 *
 * Sem alvo, ou com o controle em zero, e o proprio rosto do usuario. Com um
 * alvo, e a forma DELE na pose atual do usuario — que e o que faz a troca
 * parecer a outra pessoa, e nao o usuario de mascara.
 */
function geometryPoints(points) {
  const target = state.target
  if (!target || params.identityMorph <= 0) return points

  const frame = faceFrame(points, faceRegions)
  canonLive = toCanonical(points, frame, canonLive)
  canonShape = morphIdentity(
    canonLive,
    target.canonShape,
    target.canonNeutral,
    params.identityMorph,
    canonShape
  )
  posedPoints = fromCanonical(canonShape, frame, posedPoints)
  return posedPoints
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
  // Contagem real da malha, nao o total fixo da tabela: o que importa e
  // quantos triangulos estao sendo DESENHADOS depois dos descartes.
  const total = FACES.length / 3
  const drawn = total - state.hiddenTriangles - state.culled
  const mesh = state.target
    ? ` · ${drawn}/${total} triângulos (${state.hiddenTriangles} sem textura, ${state.culled} esticados)`
    : ` · ${total} triângulos`
  setMetrics(
    `${mode} · ${state.tracking}${mesh} · ${mem.numTensors} tensores · ` +
      `${model.backend} · modelo ${model.modelSource}${lit}`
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
  const request = ++state.targetRequest
  setStatus('Detectando rosto na imagem-alvo…')
  let points
  try {
    points = await model.estimate(canvas, { staticImageMode: true })
  } catch (err) {
    console.error('[alvo]', err)
    if (request === state.targetRequest) setStatus('Falha ao analisar o rosto-alvo.', true)
    return
  }
  if (request !== state.targetRequest) return

  if (!points) {
    setStatus(
      'Nenhum rosto encontrado nessa imagem. Tente com o rosto mais centralizado e bem iluminado.',
      true
    )
    return
  }

  const imageData = canvas.getContext('2d', { willReadFrequently: true })
    .getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)

  // A forma do alvo e o neutro do usuario sao medidos uma vez, aqui. O que o
  // usuario estiver fazendo agora vira a referencia de "sem expressao".
  const canonTargetShape = toCanonical(points, faceFrame(points, faceRegions))
  const canonNeutral = state.lastPoints
    ? toCanonical(state.lastPoints, faceFrame(state.lastPoints, faceRegions))
    : null

  // A foto so mostra um lado do rosto. Os triangulos ocultos nela ficam de
  // fora da malha: desenhados, receberiam a textura espelhada do lado
  // visivel — e e isso que aparece como faixas rasgadas.
  const visible = visibleTriangles(FACES, points)
  faceMesh.setIndices(visible)
  state.hiddenTriangles = (FACES.length - visible.length) / 3

  state.target = {
    imageData,
    points,
    yaw: faceYaw(points),
    lastTextureFrame: null,
    canonShape: canonTargetShape,
    canonNeutral,
  }

  drawLandmarks(dbgTarget, canvas, points)
  btnClear.disabled = false
  setStatus(`Rosto-alvo definido (${origin}). Mexa a cabeça — a malha é sua, a cara é dele.`)
}

function clearTarget() {
  // De volta a topologia completa: no espelho todo triangulo tem textura.
  faceMesh.setIndices(FACES)
  state.hiddenTriangles = 0
  state.targetRequest++
  state.target = null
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
    faceMesh.worldScale = stage.unitsPerPixel
    faceMesh.setIndices(indices)
    faceMesh.setUV(points)
    faceMesh.setTexture(texCanvas)
    faceMesh.addTo(stage.scene)
    faceMesh.smoothing = 0
    faceMesh.updateGeometry(points)
    faceMesh.setVisible(true)
    faceMesh.markTextureDirty()

    mod.checkOverlayRegistration(stage, faceMesh, points)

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

/* ------------------------------------------------------------------ *
 *  Demonstracao da troca (?demo)                                       *
 * ------------------------------------------------------------------ */

/**
 * Roda o caminho completo da troca de rostos SEM webcam, usando o modelo
 * canonico de rosto que acompanha a tabela de topologia.
 *
 * Existe porque o unico jeito de validar a troca era pedir a alguem que
 * ficasse na frente da camera e mandasse um print. Aqui o "alvo" e o rosto
 * canonico de frente e o "usuario" e o mesmo rosto girando — passando pela
 * mesma funcao que o app usa de verdade.
 *
 * A textura e o xadrez de orientacao: se algum triangulo for desenhado com a
 * textura invertida, as letras aparecem embaralhadas ou esticadas. Rosto
 * limpo e xadrez legivel em todos os angulos significa que a troca esta
 * geometricamente correta.
 */
async function initSwapDemo() {
  try {
    setStatus('Montando a demonstração da troca…')
    const mod = await import('./selftest.js')
    const regions = getFaceRegions()

    let span = 0
    for (const [, y] of CANONICAL) span = Math.max(span, Math.abs(y))
    const unit = (WORK_HEIGHT * 0.38) / span

    /** O rosto canonico projetado como uma foto, girado e reproporcionado. */
    const shot = (degrees, wide = 1, tall = 1) => {
      const r = (degrees * Math.PI) / 180
      const cos = Math.cos(r)
      const sin = Math.sin(r)
      return CANONICAL.map(([x0, y0, z]) => {
        const x = x0 * wide
        const y = y0 * tall
        return {
          x: WORK_WIDTH / 2 + (x * cos - z * sin) * unit,
          y: WORK_HEIGHT / 2 - y * unit,
          z: (x * sin + z * cos) * unit,
        }
      })
    }

    // Alvo: rosto frontal, mais largo e mais baixo — outra pessoa.
    const target = shot(0, 1.3, 0.88)
    const texture = mod.orientationTexture()

    stage = new Stage(appEl, texture)
    stage.backdrop.visible = false
    faceMesh = new FaceSwapMesh(WORK_WIDTH, WORK_HEIGHT, NUM_LANDMARKS)
    faceMesh.worldScale = stage.unitsPerPixel
    faceMesh.setTexture(texture)
    faceMesh.setUV(target)
    faceMesh.addTo(stage.scene)
    faceMesh.setInspectionMode(true)
    faceMesh.smoothing = 0
    faceMesh.setVisible(true)
    faceMesh.markTextureDirty()

    const visible = visibleTriangles(FACES, target)
    faceMesh.setIndices(visible)
    const canonTarget = toCanonical(target, faceFrame(target, regions))

    stats = createStats()
    const started = performance.now()
    stage.renderer.setAnimationLoop(() => {
      stats.begin()
      // Varre de -35 a +35 graus, como alguem virando a cabeca.
      const turn = Math.sin((performance.now() - started) / 1400) * 35
      const live = shot(turn)
      const frame = faceFrame(live, regions)
      const canonLive = toCanonical(live, frame)
      const shape = morphIdentity(canonLive, canonTarget, canonLive, params.identityMorph)
      faceMesh.updateGeometry(fromCanonical(shape, frame), live)
      setMetrics(
        `giro ${turn.toFixed(0)}° · ${visible.length / 3}/${FACES.length / 3} triângulos · ` +
          `identidade ${params.identityMorph.toFixed(2)}`
      )
      stage.render()
      stats.end()
    })

    createGUI(params, {
      onWireframe: (v) => faceMesh.setWireframeVisible(v),
      onInspect3D: () => {},
      onBackdrop: () => {},
      onDebug: () => {},
    })

    setStatus(
      'Demonstração da troca: forma do alvo na pose do usuário. ' +
        'Xadrez legível em todos os ângulos = sem rasgo.'
    )
  } catch (err) {
    console.error(err)
    setStatus(`Demonstração falhou: ${err?.message ?? err}`, true)
  }
}

const route = new URLSearchParams(location.search)
if (route.has('selftest')) {
  initSelfTest()
} else if (route.has('demo')) {
  initSwapDemo()
} else {
  init()
}
