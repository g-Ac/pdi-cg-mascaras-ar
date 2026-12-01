/**
 * vision/opencv.js — Processamento Digital de Imagens.
 *
 * Tecnicas aplicadas, de categorias diferentes (requisito 3 do enunciado):
 *
 *   1. Conversao de espaco de cor ....... RGB -> CIE Lab (transferencia de cor)
 *   2. Contornos / envoltoria convexa ... cv.convexHull + cv.fillConvexPoly
 *   3. Morfologia ....................... cv.erode / cv.dilate na mascara
 *   4. Suavizacao ....................... cv.GaussianBlur e cv.bilateralFilter
 *   5. Equalizacao de histograma ........ CLAHE no canal de luminancia
 *
 * Todas com parametros ajustaveis pela interface (lil-gui).
 *
 * Gestao de memoria: todo cv.Mat alocado aqui e liberado com delete() no
 * bloco finally da funcao que o criou. Sem isso o heap do WebAssembly cresce
 * ate travar o navegador em poucos minutos.
 */

import cvReady from '@techstark/opencv-js'

/** @type {any} */
let cv = null

/** Carrega e inicializa o runtime WebAssembly do OpenCV. */
export async function loadOpenCV() {
  if (cv) return cv
  const mod = cvReady.default ?? cvReady
  cv = await mod
  // Em alguns builds o modulo resolve antes do runtime estar pronto.
  if (typeof cv.Mat !== 'function' && cv.onRuntimeInitialized) {
    await new Promise((resolve) => {
      cv.onRuntimeInitialized = resolve
    })
  }
  return cv
}

export function getCV() {
  return cv
}

/** Parametros default do pipeline de PDI, editados em tempo real pela UI. */
export const pdiDefaults = {
  maskErode: 3, // raio da erosao da mascara (morfologia)
  maskFeather: 9, // tamanho do kernel gaussiano da máscara de PDI (ímpar)
  jawFeather: 50, // suavização da troca no rosto da webcam, em porcentagem
  preserveExpressions: true,
  colorStrength: 0.85, // intensidade da transferencia de cor em Lab (0..1)
  claheClip: 2.0, // limite de contraste do CLAHE
  claheEnabled: false,
  bilateral: 5, // diametro do filtro bilateral (0 desliga)
  skinSegmentation: true, // recorta a mascara pelo que e pele, em YCrCb
  skinTolerance: 0, // alarga ou aperta a faixa de crominancia da pele
}

/* ------------------------------------------------------------------ *
 *  Segmentacao de pele                                                 *
 * ------------------------------------------------------------------ */

/**
 * Faixa de crominancia da pele humana em YCrCb (Chai & Ngan, 1999):
 * 133 <= Cr <= 173 e 77 <= Cb <= 127.
 *
 * Por que YCrCb e nao RGB: a luminancia (Y) fica num canal separado, entao a
 * faixa vale para pele clara e escura e aguenta mudanca de iluminacao — o que
 * em RGB exigiria uma faixa diferente para cada tom e cada luz.
 */
const SKIN_CR = [133, 173]
const SKIN_CB = [77, 127]

/**
 * Mascara dos pixels de pele.
 *
 * Converte para YCrCb e aplica limiarizacao por faixa nos dois canais de
 * crominancia; fechamento morfologico tapa os buracos dos olhos, das
 * sobrancelhas e das sombras, e abertura remove pontinhos soltos do fundo.
 *
 * @returns {any} cv.Mat CV_8UC1 — quem chama libera.
 */
export function buildSkinMask(imageData, params) {
  const src = cv.matFromImageData(imageData)
  const ycrcb = new cv.Mat()
  const mask = new cv.Mat()
  let low = null
  let high = null
  let kernel = null

  try {
    cv.cvtColor(src, ycrcb, cv.COLOR_RGBA2RGB)
    cv.cvtColor(ycrcb, ycrcb, cv.COLOR_RGB2YCrCb)

    const t = params.skinTolerance ?? 0
    const clamp = (v) => Math.min(255, Math.max(0, v))
    low = new cv.Mat(ycrcb.rows, ycrcb.cols, ycrcb.type(), [
      0,
      clamp(SKIN_CR[0] - t),
      clamp(SKIN_CB[0] - t),
      0,
    ])
    high = new cv.Mat(ycrcb.rows, ycrcb.cols, ycrcb.type(), [
      255,
      clamp(SKIN_CR[1] + t),
      clamp(SKIN_CB[1] + t),
      0,
    ])
    cv.inRange(ycrcb, low, high, mask)

    kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(7, 7))
    cv.morphologyEx(mask, mask, cv.MORPH_CLOSE, kernel)
    cv.morphologyEx(mask, mask, cv.MORPH_OPEN, kernel)

    return mask
  } finally {
    src.delete()
    ycrcb.delete()
    low?.delete()
    high?.delete()
    kernel?.delete()
  }
}

/* ------------------------------------------------------------------ *
 *  Mascara do rosto                                                    *
 * ------------------------------------------------------------------ */

/**
 * Constroi a mascara do rosto a partir dos pontos do contorno facial.
 *
 * envoltoria convexa -> poligono preenchido -> erosao -> suavizacao gaussiana
 *
 * A erosao encolhe a mascara para dentro do rosto (evita capturar fundo nas
 * bordas) e o blur cria a transicao suave que disfarca a emenda.
 *
 * @returns {any} cv.Mat CV_8UC1 — responsabilidade de quem chama liberar.
 */
export function buildFaceMask(points, ovalIndices, width, height, params, imageData = null) {
  const hull = new cv.Mat()
  const mask = cv.Mat.zeros(height, width, cv.CV_8UC1)
  let contour = null
  let kernel = null
  let skin = null

  try {
    const oval = ovalIndices.length > 0 ? ovalIndices : points.map((_, i) => i)
    const flat = contourCoordinates(points, oval)
    if (flat.length < 6) return mask

    contour = cv.matFromArray(flat.length / 2, 1, cv.CV_32SC2, flat)
    cv.convexHull(contour, hull, false, true)

    fillMask(mask, hull)

    // Segmentacao de pele: recorta da envoltoria o que nao e pele — cabelo
    // caido sobre o rosto, armacao de oculos, fundo visivel entre o contorno
    // e a pele de verdade. A envoltoria e convexa por definicao e por isso
    // sempre engloba um pouco do que nao interessa.
    if (imageData && params.skinSegmentation) {
      const hullArea = cv.countNonZero(mask)
      skin = buildSkinMask(imageData, params)
      cv.bitwise_and(mask, skin, skin)
      // Rede de seguranca: sob luz muito dura, ou com tom de pele fora da
      // faixa, a segmentacao pode zerar — e o rosto sumiria da tela. Se
      // sobrou pouco, preferimos a mascara geometrica sozinha.
      if (cv.countNonZero(skin) > hullArea * 0.25) skin.copyTo(mask)
    }

    // Morfologia: erosao com elemento eliptico.
    const r = Math.max(0, Math.round(params.maskErode))
    if (r > 0) {
      kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(r * 2 + 1, r * 2 + 1))
      cv.erode(mask, mask, kernel)
    }

    // Suavizacao da borda (feather).
    const f = Math.max(0, Math.round(params.maskFeather))
    if (f > 0) {
      const k = f % 2 === 1 ? f : f + 1
      cv.GaussianBlur(mask, mask, new cv.Size(k, k), 0)
    }

    return mask
  } finally {
    hull.delete()
    if (contour) contour.delete()
    if (kernel) kernel.delete()
    if (skin) skin.delete()
  }
}

/** Máscara de composição no espaço do rosto da webcam. */
export function buildSwapBlendMask(points, ovalIndices, width, height, feather, expressions = []) {
  const flat = contourCoordinates(points, ovalIndices)
  const mask = cv.Mat.zeros(height, width, cv.CV_8UC1)
  if (flat.length < 6) return mask

  let contour
  let kernel
  let insetMask
  try {
    contour = cv.matFromArray(flat.length / 2, 1, cv.CV_32SC2, flat)
    fillMask(mask, contour)

    // Como no MediaBox, a largura da transição acompanha o tamanho do rosto.
    const bounds = cv.boundingRect(contour)
    const faceSize = Math.min(bounds.width, bounds.height)
    const fraction = Math.min(100, Math.max(0, feather)) / 100
    const inset = faceSize * fraction * 0.14
    const radius = Math.round(inset)
    if (radius > 0) {
      insetMask = new cv.Mat()
      const size = radius * 2 + 1
      kernel = cv.getStructuringElement(cv.MORPH_ELLIPSE, new cv.Size(size, size))
      cv.erode(mask, insetMask, kernel)

      const blurSize = 2 * Math.ceil(1.5 * inset) + 1
      const sigma = inset / 2
      cv.GaussianBlur(insetMask, insetMask, new cv.Size(blurSize, blurSize), sigma, sigma, cv.BORDER_CONSTANT)
      cv.bitwise_and(mask, insetMask, mask)
    }
    if (expressions.length > 0) preserveExpressionRegions(mask, points, expressions, faceSize)
    return mask
  } catch (err) {
    mask.delete()
    throw err
  } finally {
    contour?.delete()
    kernel?.delete()
    insetMask?.delete()
  }
}

/** Preserva os traços da webcam e faz a transição na pele ao redor. */
function preserveExpressionRegions(mask, points, expressions, faceSize) {
  const excluded = cv.Mat.zeros(mask.rows, mask.cols, cv.CV_8UC1)
  const distances = new cv.Mat()
  try {
    for (const indices of expressions) {
      const flat = contourCoordinates(points, indices)
      if (flat.length < 6) continue
      const contour = cv.matFromArray(flat.length / 2, 1, cv.CV_32SC2, flat)
      try {
        fillMask(excluded, contour)
      } finally {
        contour.delete()
      }
    }

    cv.bitwise_not(excluded, excluded)
    cv.distanceTransform(excluded, distances, cv.DIST_L2, cv.DIST_MASK_5, cv.CV_32F)

    // A margem mantém a textura do alvo longe dos cantos e das pálpebras.
    const margin = Math.max(1.5, faceSize * 0.023)
    const feather = Math.max(2, faceSize * 0.035)
    const fadeEnd = margin + feather
    const alpha = mask.data
    const distance = distances.data32F
    for (let i = 0; i < alpha.length; i++) {
      if (alpha[i] === 0 || distance[i] >= fadeEnd) continue
      const t = Math.max(0, distance[i] - margin) / feather
      alpha[i] = Math.round(alpha[i] * t * t * (3 - 2 * t))
    }
  } finally {
    distances.delete()
    excluded.delete()
  }
}

function contourCoordinates(points, indices) {
  const flat = []
  for (const index of indices) {
    const p = points[index]
    if (p && Number.isFinite(p.x) && Number.isFinite(p.y)) {
      flat.push(Math.round(p.x), Math.round(p.y))
    }
  }
  return flat
}

function fillMask(mask, contour) {
  const contours = new cv.MatVector()
  try {
    contours.push_back(contour)
    cv.fillPoly(mask, contours, new cv.Scalar(255))
  } finally {
    contours.delete()
  }
}

/* ------------------------------------------------------------------ *
 *  Transferencia de cor em CIE Lab                                     *
 * ------------------------------------------------------------------ */

/**
 * Faz o rosto-alvo assumir a iluminacao e o tom de pele do rosto capturado
 * pela webcam, usando o metodo de Reinhard no espaco Lab:
 *
 *     resultado = (alvo - media_alvo) * (desvio_fonte / desvio_alvo) + media_fonte
 *
 * Lab e usado porque separa luminancia (L) de crominancia (a, b), entao a
 * correcao de brilho nao desloca a matiz da pele — o que aconteceria em RGB.
 *
 * Esta e a operacao que faz a textura ser DINAMICA: ela e recalculada conforme
 * a luz real sobre o usuario muda.
 *
 * @param {ImageData} targetImage  rosto que fornecera a aparencia (o "outro")
 * @param {ImageData} sourceImage  frame atual da webcam
 * @param {any} targetMask  cv.Mat CV_8UC1 da regiao facial no alvo
 * @param {any} sourceMask  cv.Mat CV_8UC1 da regiao facial na webcam
 * @param {HTMLCanvasElement} outCanvas  destino do resultado
 */
export function transferColor(targetImage, sourceImage, targetMask, sourceMask, outCanvas, params) {
  const tgt = cv.matFromImageData(targetImage)
  const src = cv.matFromImageData(sourceImage)
  const tgtLab = new cv.Mat()
  const srcLab = new cv.Mat()
  const tgtRGB = new cv.Mat()
  const srcRGB = new cv.Mat()
  const channels = new cv.MatVector()
  const meanT = new cv.Mat()
  const stdT = new cv.Mat()
  const meanS = new cv.Mat()
  const stdS = new cv.Mat()
  let clahe = null

  try {
    cv.cvtColor(tgt, tgtRGB, cv.COLOR_RGBA2RGB)
    cv.cvtColor(src, srcRGB, cv.COLOR_RGBA2RGB)

    // Filtro bilateral: suaviza ruido/textura da pele preservando as bordas
    // (olhos, labios). Media ou gaussiano borrariam essas estruturas.
    const d = Math.max(0, Math.round(params.bilateral))
    if (d > 0) {
      const smoothed = new cv.Mat()
      try {
        cv.bilateralFilter(tgtRGB, smoothed, d, d * 12, d * 12, cv.BORDER_DEFAULT)
        smoothed.copyTo(tgtRGB)
      } finally {
        smoothed.delete()
      }
    }

    cv.cvtColor(tgtRGB, tgtLab, cv.COLOR_RGB2Lab)
    cv.cvtColor(srcRGB, srcLab, cv.COLOR_RGB2Lab)

    // Estatisticas calculadas SO dentro da mascara: incluir o fundo
    // contaminaria a correcao.
    cv.meanStdDev(tgtLab, meanT, stdT, targetMask)
    cv.meanStdDev(srcLab, meanS, stdS, sourceMask)

    cv.split(tgtLab, channels)
    const strength = Math.min(1, Math.max(0, params.colorStrength))

    for (let c = 0; c < 3; c++) {
      const mt = meanT.doubleAt(c, 0)
      const st = stdT.doubleAt(c, 0) || 1
      const ms = meanS.doubleAt(c, 0)
      const ss = stdS.doubleAt(c, 0) || 1

      // Interpola entre "nao mexer" (alpha=1, beta=0) e a correcao completa,
      // para o parametro da UI ter efeito continuo.
      const kFull = ss / st
      const alpha = 1 + (kFull - 1) * strength
      const beta = (ms - mt * kFull) * strength

      const ch = channels.get(c)
      ch.convertTo(ch, -1, alpha, beta)
    }

    cv.merge(channels, tgtLab)

    // CLAHE no canal L: recupera contraste local perdido na transferencia.
    if (params.claheEnabled) {
      cv.split(tgtLab, channels)
      const L = channels.get(0)
      clahe = new cv.CLAHE(Math.max(0.1, params.claheClip), new cv.Size(8, 8))
      clahe.apply(L, L)
      cv.merge(channels, tgtLab)
    }

    cv.cvtColor(tgtLab, tgtRGB, cv.COLOR_Lab2RGB)
    cv.imshow(outCanvas, tgtRGB)
  } finally {
    tgt.delete()
    src.delete()
    tgtLab.delete()
    srcLab.delete()
    tgtRGB.delete()
    srcRGB.delete()
    channels.delete()
    meanT.delete()
    stdT.delete()
    meanS.delete()
    stdS.delete()
    if (clahe) clahe.delete()
  }
}

/* ------------------------------------------------------------------ *
 *  Estimativa de iluminacao                                            *
 * ------------------------------------------------------------------ */

/**
 * Estima a luz que incide sobre o usuario analisando o brilho do rosto.
 *
 * Converte para escala de cinza, mede o brilho medio dentro da mascara e
 * compara metade esquerda com metade direita. A diferenca indica de que lado
 * vem a luz — e esse valor posiciona a luz direcional da cena Three.js.
 *
 * E o segundo caminho de dados PDI -> CG: a iluminacao da cena 3D passa a
 * depender da imagem real.
 *
 * @returns {{intensity:number, dirX:number, dirY:number}} intensity em 0..1
 */
export function estimateLighting(imageData, mask) {
  const rgba = cv.matFromImageData(imageData)
  const gray = new cv.Mat()

  try {
    cv.cvtColor(rgba, gray, cv.COLOR_RGBA2GRAY)

    const w = gray.cols
    const h = gray.rows
    const half = Math.floor(w / 2)
    const halfY = Math.floor(h / 2)

    const meanIn = (x, y, cw, ch) => {
      const roiRect = new cv.Rect(x, y, cw, ch)
      const roi = gray.roi(roiRect)
      const roiMask = mask.roi(roiRect)
      try {
        const m = cv.mean(roi, roiMask)
        return m[0]
      } finally {
        roi.delete()
        roiMask.delete()
      }
    }

    const left = meanIn(0, 0, half, h)
    const right = meanIn(half, 0, w - half, h)
    const top = meanIn(0, 0, w, halfY)
    const bottom = meanIn(0, halfY, w, h - halfY)

    const overall = cv.mean(gray, mask)[0]

    return {
      intensity: Math.min(1, overall / 180),
      // Normalizado para -1..1. Positivo = luz vindo da direita / de cima.
      dirX: Math.max(-1, Math.min(1, (right - left) / 60)),
      dirY: Math.max(-1, Math.min(1, (top - bottom) / 60)),
    }
  } finally {
    rgba.delete()
    gray.delete()
  }
}

/* ------------------------------------------------------------------ *
 *  Utilitarios                                                         *
 * ------------------------------------------------------------------ */

/** Desenha um cv.Mat de mascara num canvas, para o painel de inspecao. */
export function showMask(mask, canvas) {
  const rgb = new cv.Mat()
  try {
    cv.cvtColor(mask, rgb, cv.COLOR_GRAY2RGBA)
    cv.imshow(canvas, rgb)
  } finally {
    rgb.delete()
  }
}

/**
 * Aplica a mascara ao canal alfa do canvas de textura, para que os pixels
 * fora do rosto fiquem transparentes na malha 3D.
 */
export function applyMaskToAlpha(canvas, mask) {
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  const img = ctx.getImageData(0, 0, canvas.width, canvas.height)
  const data = img.data
  const m = mask.data
  for (let i = 0, p = 3; i < m.length; i++, p += 4) {
    data[p] = m[i]
  }
  ctx.putImageData(img, 0, 0)
}
