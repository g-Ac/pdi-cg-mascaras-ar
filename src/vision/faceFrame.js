/**
 * vision/faceFrame.js — referencial 3D do rosto e troca de identidade.
 *
 * Resolve a limitacao central da versao anterior da troca de rostos: a
 * geometria da malha era a do USUARIO e so a textura vinha do alvo. O
 * resultado era o usuario vestindo uma mascara com a pele do alvo — porque o
 * que torna um rosto reconhecivel e a PROPORCAO (largura do maxilar,
 * distancia entre os olhos, altura da testa), nao a pele.
 *
 * Aqui a geometria passa a ser a do alvo, movida pela cabeca do usuario:
 *
 *   1. monta-se um referencial ortonormal do rosto (olhos e boca);
 *   2. as duas nuvens de pontos sao levadas a um espaco canonico, onde ficam
 *      centradas, alinhadas e com a mesma escala — a pose some e sobra a
 *      forma pura;
 *   3. a forma do alvo e combinada com a expressao do usuario;
 *   4. o resultado volta para a pose atual do usuario.
 *
 * Efeito colateral valioso: geometria e coordenadas de textura passam a vir
 * da MESMA nuvem de pontos, a menos de uma transformacao rigida. Como
 * rotacao, translacao e escala uniforme preservam a orientacao dos
 * triangulos, nenhum triangulo pode ficar invertido entre os dois espacos —
 * e era exatamente essa divergencia que rasgava a textura em faixas.
 */

const sub = (a, b) => ({ x: a.x - b.x, y: a.y - b.y, z: a.z - b.z })

const cross = (a, b) => ({
  x: a.y * b.z - a.z * b.y,
  y: a.z * b.x - a.x * b.z,
  z: a.x * b.y - a.y * b.x,
})

const length = (v) => Math.hypot(v.x, v.y, v.z)

function unit(v) {
  const n = length(v) || 1
  return { x: v.x / n, y: v.y / n, z: v.z / n }
}

function centroid(points, indices) {
  let x = 0
  let y = 0
  let z = 0
  for (const i of indices) {
    const p = points[i]
    x += p.x
    y += p.y
    z += p.z ?? 0
  }
  const n = indices.length || 1
  return { x: x / n, y: y / n, z: z / n }
}

/**
 * Referencial ortonormal do rosto.
 *
 * Montado a partir de tres regioes que o proprio pacote delimita — os dois
 * olhos e a boca — em vez de indices soltos de landmark. Centroides de
 * contorno sao estaveis: a media dilui o ruido de cada ponto e nao depende de
 * nenhum indice em particular estar certo.
 *
 * A escala e a distancia interocular, e nao o tamanho da boca ou do contorno,
 * porque ela praticamente nao muda com a expressao.
 *
 * @param {{x:number,y:number,z?:number}[]} points  468 landmarks
 * @param {{leftEye:number[], rightEye:number[], lips:number[]}} regions
 */
export function faceFrame(points, regions) {
  const eyeL = centroid(points, regions.leftEye)
  const eyeR = centroid(points, regions.rightEye)
  const mouth = centroid(points, regions.lips)

  const eyeMid = {
    x: (eyeL.x + eyeR.x) / 2,
    y: (eyeL.y + eyeR.y) / 2,
    z: (eyeL.z + eyeR.z) / 2,
  }

  const across = sub(eyeL, eyeR) // eixo horizontal, de um olho ao outro
  const down = sub(mouth, eyeMid) // dos olhos para a boca

  const x = unit(across)
  const z = unit(cross(x, down)) // normal ao plano do rosto
  const y = cross(z, x) // ja unitario: produto de dois ortonormais

  return { origin: eyeMid, x, y, z, scale: length(across) || 1 }
}

/**
 * Leva os pontos para o espaco canonico do rosto.
 *
 * Centrado entre os olhos, alinhado com o referencial e dividido pela
 * distancia interocular. Dois rostos diferentes, em poses diferentes, viram
 * duas formas diretamente comparaveis — e subtrair uma da outra passa a
 * significar alguma coisa.
 *
 * @returns {Float32Array} [x0,y0,z0, x1,y1,z1, ...]
 */
export function toCanonical(points, frame, out) {
  const { origin, x, y, z, scale } = frame
  const dst = out ?? new Float32Array(points.length * 3)

  for (let i = 0; i < points.length; i++) {
    const p = points[i]
    const dx = p.x - origin.x
    const dy = p.y - origin.y
    const dz = (p.z ?? 0) - origin.z
    const o = i * 3
    dst[o] = (dx * x.x + dy * x.y + dz * x.z) / scale
    dst[o + 1] = (dx * y.x + dy * y.y + dz * y.z) / scale
    dst[o + 2] = (dx * z.x + dy * z.y + dz * z.z) / scale
  }
  return dst
}

/**
 * Operacao inversa: devolve uma forma canonica ao espaco da imagem, na pose
 * descrita pelo referencial.
 *
 * A base e ortonormal, entao a inversa da rotacao e a sua transposta — por
 * isso aqui os eixos entram como colunas, e em toCanonical como linhas.
 *
 * Reaproveita os objetos de `out` para nao alocar 468 objetos por quadro.
 */
export function fromCanonical(shape, frame, out) {
  const { origin, x, y, z, scale } = frame
  const n = shape.length / 3
  const dst = out ?? Array.from({ length: n }, () => ({ x: 0, y: 0, z: 0 }))

  for (let i = 0; i < n; i++) {
    const o = i * 3
    const a = shape[o] * scale
    const b = shape[o + 1] * scale
    const c = shape[o + 2] * scale
    const p = dst[i]
    p.x = origin.x + a * x.x + b * y.x + c * z.x
    p.y = origin.y + a * x.y + b * y.y + c * z.y
    p.z = origin.z + a * x.z + b * y.z + c * z.z
  }
  return dst
}

/**
 * Combina a identidade do alvo com a expressao do usuario.
 *
 *   forma = usuario_agora + quanto * (alvo - usuario_neutro)
 *
 * O segundo termo e a diferenca de IDENTIDADE entre as duas pessoas, medida
 * no instante da captura. Somada a pose atual, ela troca as proporcoes do
 * rosto sem congelar o movimento: a expressao continua sendo a do usuario,
 * porque `usuario_agora - usuario_neutro` sobrevive a subtracao.
 *
 *   quanto = 0  -> o proprio rosto do usuario (comportamento antigo)
 *   quanto = 1  -> as proporcoes do alvo, com a expressao do usuario
 *
 * Sem um neutro do usuario (uma foto carregada antes de qualquer deteccao),
 * cai para a forma do alvo pura, de expressao fixa.
 */
export function morphIdentity(canonLive, canonTarget, canonNeutral, amount, out) {
  const dst = out ?? new Float32Array(canonLive.length)

  if (!canonTarget || amount <= 0) {
    dst.set(canonLive)
    return dst
  }

  for (let i = 0; i < dst.length; i++) {
    const reference = canonNeutral ? canonNeutral[i] : canonLive[i]
    dst[i] = canonLive[i] + amount * (canonTarget[i] - reference)
  }
  return dst
}

/**
 * Triangulos que o rosto-alvo de fato mostra na foto.
 *
 * Uma foto so tem pixels do que estava virado para a camera. Os triangulos do
 * outro lado do nariz existem na malha, mas nao tem textura correspondente —
 * e, desenhados, recebem a imagem espelhada do lado visivel. Sao eles que
 * aparecem como faixas rasgadas sobre o rosto.
 *
 * Nao ha o que consertar neles: a informacao nao esta na foto. O certo e nao
 * desenha-los, deixando um vazio onde a foto nao viu.
 *
 * A deteccao e pela orientacao da projecao 2D. Num rosto a maioria dos
 * triangulos esta de frente, entao o sinal majoritario define o que e "de
 * frente" — sem precisar conhecer a convencao da tabela de topologia.
 *
 * Roda uma vez por alvo, fora do laco de renderizacao.
 *
 * @param {number[]} indices  topologia completa
 * @param {{x:number,y:number}[]} points  landmarks do alvo, no espaco da foto
 * @returns {number[]} subconjunto dos indices
 */
export function visibleTriangles(indices, points) {
  const signedArea = (i) => {
    const a = points[indices[i]]
    const b = points[indices[i + 1]]
    const c = points[indices[i + 2]]
    return (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x)
  }

  let positive = 0
  let negative = 0
  for (let i = 0; i < indices.length; i += 3) {
    const s = signedArea(i)
    if (s > 0) positive++
    else if (s < 0) negative++
  }
  const frontIsPositive = positive >= negative

  const out = []
  for (let i = 0; i < indices.length; i += 3) {
    const s = signedArea(i)
    if (s === 0) continue
    if (s > 0 !== frontIsPositive) continue
    out.push(indices[i], indices[i + 1], indices[i + 2])
  }
  return out
}
