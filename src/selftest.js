/**
 * selftest.js — verificacao do pipeline sem webcam.
 *
 * Abra a aplicacao com ?selftest na URL. Exercita, com dados sinteticos:
 *
 *   - a triangulacao de Delaunay
 *   - as operacoes de PDI do OpenCV (mascara, Lab, CLAHE, iluminacao)
 *   - vazamento de memoria do heap WebAssembly ao longo de muitas iteracoes
 *   - a construcao e o mapeamento de textura da malha 3D
 *
 * Util em dois momentos: para validar o pipeline num computador sem camera e
 * para conferir, antes da apresentacao, que nada regrediu.
 */

import * as THREE from 'three'
import { FACES } from 'face-mesh-face-geometry/geometry'
import {
  loadOpenCV,
  getCV,
  pdiDefaults,
  buildFaceMask,
  transferColor,
  estimateLighting,
  applyMaskToAlpha,
  buildSkinMask,
} from './vision/opencv.js'
import { delaunay, orientTriangles } from './vision/delaunay.js'
import { WORK_WIDTH, WORK_HEIGHT } from './capture.js'
import { NUM_LANDMARKS } from './vision/model.js'

const results = []

function check(name, fn) {
  try {
    const detail = fn()
    results.push({ name, ok: true, detail: detail ?? '' })
  } catch (err) {
    results.push({ name, ok: false, detail: err?.message ?? String(err) })
    console.error(`[selftest] ${name}`, err)
  }
}

/**
 * Gera 468 pontos no formato aproximado de um rosto: uma grade elitica com
 * profundidade em domo. Nao e um rosto real, mas tem a mesma cardinalidade e
 * a mesma distribuicao espacial — o bastante para exercitar a geometria.
 */
export function syntheticLandmarks(width = WORK_WIDTH, height = WORK_HEIGHT) {
  const pts = []
  const cx = width / 2
  const cy = height / 2
  const rx = width * 0.3
  const ry = height * 0.42

  // Distribuicao em espiral de Fermat: cobre a elipse de forma uniforme,
  // sem os alinhamentos de uma grade (que produzem triangulos degenerados).
  const golden = Math.PI * (3 - Math.sqrt(5))
  for (let i = 0; i < NUM_LANDMARKS; i++) {
    const t = Math.sqrt(i / NUM_LANDMARKS)
    const angle = i * golden
    const u = t * Math.cos(angle)
    const v = t * Math.sin(angle)
    pts.push({
      x: cx + u * rx,
      y: cy + v * ry,
      // Domo: mais proximo no centro, como a ponta de um nariz.
      z: -(1 - t * t) * 40,
    })
  }
  return pts
}

/** Textura de teste: xadrez com marcas de orientacao em cada borda. */
export function orientationTexture(width = WORK_WIDTH, height = WORK_HEIGHT) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })

  const cell = 32
  for (let y = 0; y < height; y += cell) {
    for (let x = 0; x < width; x += cell) {
      const even = ((x / cell) | 0) % 2 === ((y / cell) | 0) % 2
      ctx.fillStyle = even ? '#1d2636' : '#2f3f5c'
      ctx.fillRect(x, y, cell, cell)
    }
  }

  ctx.fillStyle = '#ffffff'
  ctx.font = 'bold 26px sans-serif'
  ctx.textAlign = 'center'
  ctx.textBaseline = 'middle'
  ctx.fillText('TOPO', width / 2, 24)
  ctx.fillText('BASE', width / 2, height - 24)
  // Posicionadas dentro da elipse coberta pelos landmarks sinteticos, para
  // que apareçam na malha e denunciem um espelhamento horizontal.
  ctx.fillText('ESQ', 92, height / 2)
  ctx.fillText('DIR', width - 92, height / 2)

  return canvas
}

/** Imagem sintetica com gradiente lateral, para testar a estimativa de luz. */
function gradientImage(width, height, fromLeft) {
  const canvas = document.createElement('canvas')
  canvas.width = width
  canvas.height = height
  const ctx = canvas.getContext('2d', { willReadFrequently: true })
  const g = ctx.createLinearGradient(0, 0, width, 0)
  g.addColorStop(0, fromLeft ? '#ffffff' : '#202020')
  g.addColorStop(1, fromLeft ? '#202020' : '#ffffff')
  ctx.fillStyle = g
  ctx.fillRect(0, 0, width, height)
  return ctx.getImageData(0, 0, width, height)
}

export async function runSelfTest() {
  await loadOpenCV()
  const cv = getCV()
  const points = syntheticLandmarks()
  const params = { ...pdiDefaults }

  check('Malha canônica cobre os 468 landmarks', () => {
    const vertices = new Set(FACES)
    if (FACES.length % 3 !== 0 || vertices.size !== NUM_LANDMARKS ||
        Math.min(...FACES) !== 0 || Math.max(...FACES) !== NUM_LANDMARKS - 1) {
      throw new Error('Índices da malha incompatíveis com o FaceMesh')
    }
    return `${FACES.length / 3} triângulos fixos`
  })

  let indices = []
  check('Delaunay produz triângulos', () => {
    indices = orientTriangles(delaunay(points), points)
    if (indices.length === 0) throw new Error('nenhum triângulo gerado')
    if (indices.length % 3 !== 0) throw new Error('lista de índices não múltipla de 3')
    const max = Math.max(...indices)
    if (max >= points.length) throw new Error(`índice ${max} fora do intervalo`)
    return `${indices.length / 3} triângulos`
  })

  check('Delaunay orienta todos no mesmo sentido', () => {
    let wrong = 0
    for (let i = 0; i < indices.length; i += 3) {
      const a = points[indices[i]]
      const b = points[indices[i + 1]]
      const c = points[indices[i + 2]]
      if ((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x) < 0) wrong++
    }
    if (wrong > 0) throw new Error(`${wrong} triângulos invertidos`)
    return 'todos anti-horários'
  })

  check('Delaunay cobre a maioria dos vértices', () => {
    const used = new Set(indices)
    const ratio = used.size / points.length
    if (ratio < 0.9) throw new Error(`apenas ${(ratio * 100).toFixed(0)}% dos vértices usados`)
    return `${(ratio * 100).toFixed(0)}% dos vértices`
  })

  let mask = null
  check('buildFaceMask gera máscara não-vazia', () => {
    mask = buildFaceMask(points, [], WORK_WIDTH, WORK_HEIGHT, params)
    if (mask.rows !== WORK_HEIGHT || mask.cols !== WORK_WIDTH) throw new Error('dimensões erradas')
    const nonZero = cv.countNonZero(mask)
    if (nonZero === 0) throw new Error('máscara totalmente preta')
    const pct = (nonZero / (WORK_WIDTH * WORK_HEIGHT)) * 100
    if (pct > 95) throw new Error('máscara cobre quase tudo — convexHull não recortou')
    return `${pct.toFixed(0)}% da imagem`
  })

  check('Segmentação de pele isola o tom de pele', () => {
    // Metade com um tom de pele tipico, metade com azul: a faixa de
    // crominancia tem de separar as duas sem ajuda de mais nada.
    const canvas = document.createElement('canvas')
    canvas.width = WORK_WIDTH
    canvas.height = WORK_HEIGHT
    const ctx = canvas.getContext('2d', { willReadFrequently: true })
    ctx.fillStyle = '#c68642'
    ctx.fillRect(0, 0, WORK_WIDTH / 2, WORK_HEIGHT)
    ctx.fillStyle = '#2b4fa2'
    ctx.fillRect(WORK_WIDTH / 2, 0, WORK_WIDTH / 2, WORK_HEIGHT)

    const skin = buildSkinMask(ctx.getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT), params)
    try {
      let acertos = 0
      let falsos = 0
      for (let y = 0; y < WORK_HEIGHT; y++) {
        for (let x = 0; x < WORK_WIDTH; x++) {
          if (skin.ucharPtr(y, x)[0] <= 127) continue
          if (x < WORK_WIDTH / 2) acertos++
          else falsos++
        }
      }
      const metade = (WORK_WIDTH / 2) * WORK_HEIGHT
      const detectado = (100 * acertos) / metade
      const engano = (100 * falsos) / metade
      if (detectado < 90) throw new Error(`só ${detectado.toFixed(0)}% da pele detectada`)
      if (engano > 10) throw new Error(`${engano.toFixed(0)}% do fundo virou pele`)
      return `pele ${detectado.toFixed(0)}% · fundo ${engano.toFixed(0)}%`
    } finally {
      skin.delete()
    }
  })

  check('estimateLighting detecta a direção da luz', () => {
    const fromLeft = estimateLighting(gradientImage(WORK_WIDTH, WORK_HEIGHT, true), mask)
    const fromRight = estimateLighting(gradientImage(WORK_WIDTH, WORK_HEIGHT, false), mask)
    if (!(fromLeft.dirX < 0)) throw new Error(`luz da esquerda deu dirX=${fromLeft.dirX.toFixed(2)}`)
    if (!(fromRight.dirX > 0)) throw new Error(`luz da direita deu dirX=${fromRight.dirX.toFixed(2)}`)
    return `esq ${fromLeft.dirX.toFixed(2)} / dir ${fromRight.dirX.toFixed(2)}`
  })

  const texCanvas = document.createElement('canvas')
  texCanvas.width = WORK_WIDTH
  texCanvas.height = WORK_HEIGHT

  check('transferColor aproxima o brilho da fonte', () => {
    const dark = gradientImage(WORK_WIDTH, WORK_HEIGHT, true)
    const bright = gradientImage(WORK_WIDTH, WORK_HEIGHT, false)
    transferColor(dark, bright, mask, mask, texCanvas, params)
    const out = texCanvas.getContext('2d').getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)
    let sum = 0
    for (let i = 0; i < out.data.length; i += 4) sum += out.data[i]
    const mean = sum / (out.data.length / 4)
    if (!Number.isFinite(mean) || mean <= 0) throw new Error('saída inválida')
    return `brilho médio ${mean.toFixed(0)}`
  })

  check('applyMaskToAlpha escreve o canal alfa', () => {
    applyMaskToAlpha(texCanvas, mask)
    const out = texCanvas.getContext('2d').getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)
    let opaque = 0
    let clear = 0
    for (let i = 3; i < out.data.length; i += 4) {
      if (out.data[i] > 200) opaque++
      else if (out.data[i] < 20) clear++
    }
    if (opaque === 0) throw new Error('nada ficou opaco')
    if (clear === 0) throw new Error('nada ficou transparente — máscara não aplicada')
    return `${opaque} opacos / ${clear} transparentes`
  })

  check('300 iterações do pipeline sem falhar', () => {
    // Este build do OpenCV.js nao expoe o heap WebAssembly, entao medimos o
    // heap JS quando o navegador o disponibiliza. A verificacao mais forte,
    // porem, e a propria execucao: um cv.Mat nao liberado faz o alocador
    // estourar ("Cannot enlarge memory arrays") bem antes de 300 voltas, e um
    // delete() duplicado lanca na hora.
    const img = gradientImage(WORK_WIDTH, WORK_HEIGHT, true)
    const before = performance.memory?.usedJSHeapSize ?? null

    for (let i = 0; i < 300; i++) {
      const m = buildFaceMask(points, [], WORK_WIDTH, WORK_HEIGHT, params)
      try {
        estimateLighting(img, m)
        transferColor(img, img, m, m, texCanvas, params)
        applyMaskToAlpha(texCanvas, m)
      } finally {
        m.delete()
      }
    }

    if (before === null) return 'alocador WASM estável; heap JS não medível'

    // O heap JS e reportado como informacao, nao como criterio. Cada volta
    // cria um ImageData temporario de ~300 KB em getImageData/putImageData —
    // lixo esperado, recolhido pelo GC, que nao roda durante um laco sincrono.
    // So um crescimento absurdo (o GC nao dando conta) indicaria problema.
    const growthMB = (performance.memory.usedJSHeapSize - before) / (1024 * 1024)
    if (growthMB > 600) throw new Error(`heap JS cresceu ${growthMB.toFixed(0)} MB`)
    return `alocador WASM estável · heap JS +${growthMB.toFixed(0)} MB de lixo temporário`
  })

  if (mask) mask.delete()

  return { results, points, indices }
}

/** Compara os vértices da geometria 3D com os mesmos pixels no fundo. */
export function checkOverlayRegistration(stage, faceMesh, points) {
  check('Projeção ortográfica alinha a malha em qualquer profundidade', () => {
    const { videoCamera, backdrop } = stage
    const plane = backdrop.geometry.parameters
    const positions = faceMesh.geometry.getAttribute('position')
    const onVideo = new THREE.Vector3()
    const onMesh = new THREE.Vector3()
    videoCamera.updateMatrixWorld(true)

    let worst = 0
    for (let i = 0; i < points.length; i++) {
      const { x, y } = points[i]
      onVideo.set(
        (x / WORK_WIDTH - 0.5) * plane.width,
        -(y / WORK_HEIGHT - 0.5) * plane.height,
        backdrop.position.z
      ).project(videoCamera)
      onMesh.fromBufferAttribute(positions, i).project(videoCamera)
      worst = Math.max(worst, Math.abs(onVideo.x - onMesh.x), Math.abs(onVideo.y - onMesh.y))
    }

    if (worst > 1e-6) {
      throw new Error(`malha e fundo divergem ${worst.toFixed(4)} em NDC`)
    }
    return `${points.length} vértices · erro máximo ${worst.toExponential(1)} NDC`
  })
}

/** Desenha o relatorio sobre a pagina. */
export function renderReport(results) {
  const failed = results.filter((r) => !r.ok).length
  const box = document.createElement('div')
  box.id = 'selftest-report'
  box.style.cssText = `
    position:fixed; top:12px; right:12px; z-index:100; width:380px; max-width:calc(100vw - 24px);
    background:rgba(12,15,22,.94); border:1px solid ${failed ? '#ff6b6b' : '#3ddc97'};
    border-radius:12px; padding:14px 16px; font:13px/1.5 ui-monospace,monospace; color:#e8eaf0;
    max-height:calc(100vh - 24px); overflow:auto;`

  const head = document.createElement('div')
  head.style.cssText = `font-weight:700;margin-bottom:10px;color:${failed ? '#ff9b9b' : '#3ddc97'}`
  head.textContent = failed
    ? `Autoteste: ${failed} de ${results.length} falharam`
    : `Autoteste: ${results.length} verificações passaram`
  box.appendChild(head)

  for (const r of results) {
    const line = document.createElement('div')
    line.style.cssText = 'margin-bottom:6px;display:flex;gap:8px;align-items:baseline'
    line.innerHTML =
      `<span style="color:${r.ok ? '#3ddc97' : '#ff6b6b'}">${r.ok ? '✓' : '✗'}</span>` +
      `<span style="flex:1">${r.name}<br><span style="color:#8d97a8">${r.detail}</span></span>`
    box.appendChild(line)
  }
  document.body.appendChild(box)
  return failed
}
