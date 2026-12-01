/**
 * vision/delaunay.js — triangulacao de Delaunay (algoritmo de Bowyer-Watson).
 *
 * Por que implementar em vez de usar uma tabela pronta:
 *
 *  - O build do OpenCV.js usado no projeto nao inclui cv.Subdiv2D (verificado:
 *    a classe nao existe no modulo), entao a triangulacao nao pode vir do OpenCV.
 *  - O pacote @tensorflow-models/face-landmarks-detection nao exporta a
 *    tabela TRIANGULATION do MediaPipe (ela so existe nos demos do repositorio).
 *
 * Calculamos a triangulacao UMA unica vez, sobre os 468 pontos do rosto-alvo.
 * Como os indices do FaceMesh sao semanticamente fixos (o ponto 1 e sempre a
 * ponta do nariz, por exemplo), a mesma lista de triangulos descreve
 * corretamente qualquer outro rosto — inclusive o do usuario, frame a frame.
 * Isso e o que torna a troca de rostos possivel: duas nuvens de pontos
 * diferentes compartilhando a mesma topologia.
 *
 * Custo: O(n^2) no pior caso. Com n = 468 roda em poucos milissegundos e
 * acontece fora do laco de renderizacao.
 */

/**
 * Teste do circumcirculo: o ponto p esta dentro do circulo que passa por a, b e c?
 *
 * Usa o determinante classico 3x3 com as coordenadas transladadas para p.
 * O sinal do determinante depende da orientacao do triangulo, entao a
 * orientacao e medida junto e usada para normalizar o resultado.
 */
function inCircumcircle(p, a, b, c) {
  const ax = a.x - p.x
  const ay = a.y - p.y
  const bx = b.x - p.x
  const by = b.y - p.y
  const cx = c.x - p.x
  const cy = c.y - p.y

  const det =
    (ax * ax + ay * ay) * (bx * cy - by * cx) -
    (bx * bx + by * by) * (ax * cy - ay * cx) +
    (cx * cx + cy * cy) * (ax * by - ay * bx)

  // Produto vetorial de (b-a) x (c-a): positivo = sentido anti-horario.
  const orientation = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)

  return orientation > 0 ? det > 0 : det < 0
}

/** Area com sinal, usada para descartar triangulos degenerados (slivers). */
function triangleArea(a, b, c) {
  return Math.abs((b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)) / 2
}

/**
 * Calcula a triangulacao de Delaunay de um conjunto de pontos 2D.
 *
 * @param {{x:number,y:number}[]} points
 * @param {{minArea?:number}} options  minArea descarta triangulos finissimos
 *        que aparecem na borda da envoltoria convexa e sujariam a malha.
 * @returns {number[]} indices achatados [i0,i1,i2, i0,i1,i2, ...] prontos para
 *          alimentar o setIndex de uma BufferGeometry do Three.js.
 */
export function delaunay(points, { minArea = 0.5 } = {}) {
  const n = points.length
  if (n < 3) return []

  // --- 1. Super-triangulo que contem todos os pontos --------------------
  let minX = Infinity
  let minY = Infinity
  let maxX = -Infinity
  let maxY = -Infinity
  for (const p of points) {
    if (p.x < minX) minX = p.x
    if (p.y < minY) minY = p.y
    if (p.x > maxX) maxX = p.x
    if (p.y > maxY) maxY = p.y
  }
  const dmax = Math.max(maxX - minX, maxY - minY) || 1
  const midX = (minX + maxX) / 2
  const midY = (minY + maxY) / 2

  // Os tres vertices extras ficam nas posicoes n, n+1 e n+2.
  const pts = points.concat([
    { x: midX - 20 * dmax, y: midY - dmax },
    { x: midX, y: midY + 20 * dmax },
    { x: midX + 20 * dmax, y: midY - dmax },
  ])

  let triangles = [[n, n + 1, n + 2]]

  // --- 2. Insercao incremental dos pontos -------------------------------
  for (let i = 0; i < n; i++) {
    const p = pts[i]
    const bad = []
    const keep = []

    for (const t of triangles) {
      if (inCircumcircle(p, pts[t[0]], pts[t[1]], pts[t[2]])) bad.push(t)
      else keep.push(t)
    }

    // A fronteira do buraco sao as arestas que aparecem uma unica vez
    // entre os triangulos removidos.
    const edgeCount = new Map()
    for (const t of bad) {
      const edges = [
        [t[0], t[1]],
        [t[1], t[2]],
        [t[2], t[0]],
      ]
      for (const [u, v] of edges) {
        const key = u < v ? `${u}_${v}` : `${v}_${u}`
        edgeCount.set(key, (edgeCount.get(key) ?? 0) + 1)
      }
    }

    triangles = keep
    for (const [key, count] of edgeCount) {
      if (count !== 1) continue
      const [u, v] = key.split('_').map(Number)
      triangles.push([u, v, i])
    }
  }

  // --- 3. Limpeza -------------------------------------------------------
  const out = []
  for (const t of triangles) {
    // Descarta tudo que ainda toca o super-triangulo.
    if (t[0] >= n || t[1] >= n || t[2] >= n) continue
    if (triangleArea(pts[t[0]], pts[t[1]], pts[t[2]]) < minArea) continue
    out.push(t[0], t[1], t[2])
  }
  return out
}

/**
 * Fracao de triangulos que ficam invertidos ou finissimos quando a topologia
 * e aplicada a OUTRA nuvem de pontos.
 *
 * Serve para vigiar a condicao exata do rasgo de textura: se os pontos que
 * recebem a topologia sao tambem os que definem as coordenadas UV, um
 * triangulo invertido dobra o mapeamento sobre si mesmo e a imagem aparece
 * esticada em faixas naquele pedaco da malha.
 *
 * @param {number[]} indices    topologia ja orientada por orientTriangles
 * @param {{x:number,y:number}[]} points  nuvem onde a topologia sera aplicada
 * @returns {number} 0 = topologia perfeitamente valida para esses pontos
 */
export function degenerateFraction(indices, points, minArea = 0.5) {
  if (indices.length === 0) return 0
  let bad = 0
  for (let i = 0; i < indices.length; i += 3) {
    const a = points[indices[i]]
    const b = points[indices[i + 1]]
    const c = points[indices[i + 2]]
    const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    if (cross <= 0 || Math.abs(cross) / 2 < minArea) bad++
  }
  return bad / (indices.length / 3)
}

/**
 * Garante que todos os triangulos tenham a mesma orientacao (anti-horaria no
 * espaco da imagem). Sem isso, metade das faces da malha ficaria virada para
 * tras e sumiria sob FrontSide culling no Three.js.
 */
export function orientTriangles(indices, points) {
  const out = indices.slice()
  for (let i = 0; i < out.length; i += 3) {
    const a = points[out[i]]
    const b = points[out[i + 1]]
    const c = points[out[i + 2]]
    const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
    if (cross < 0) {
      const tmp = out[i + 1]
      out[i + 1] = out[i + 2]
      out[i + 2] = tmp
    }
  }
  return out
}
