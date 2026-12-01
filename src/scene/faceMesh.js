/**
 * scene/faceMesh.js — o objeto 3D controlado pelos dados de PDI e IA.
 *
 * Este arquivo e o ponto de encontro das tres tecnologias:
 *
 *   TensorFlow.js  ->  posicao dos vertices  (468 pontos do FaceMesh, por frame)
 *   Delaunay       ->  indices dos triangulos (topologia, calculada uma vez)
 *   rosto-alvo     ->  coordenadas de textura (UV, calculadas uma vez)
 *   OpenCV.js      ->  a propria textura e o canal alfa (por frame)
 *
 * A malha nao existe sem os tres. Nenhum vertice e escrito a mao.
 */

import * as THREE from 'three'

export class FaceSwapMesh {
  /**
   * @param {number} width  largura do espaco de imagem dos landmarks
   * @param {number} height altura do espaco de imagem dos landmarks
   * @param {number} count  numero de vertices (468)
   */
  constructor(width, height, count) {
    this.width = width
    this.height = height
    this.count = count

    // Escala que leva pixels da imagem para unidades de mundo. Quem manda e
    // Stage.worldScaleForOverlay(), para que a malha caia exatamente sobre o
    // rosto do plano de fundo; este valor so vale como default caso a malha
    // seja usada fora de uma cena com fundo.
    this.worldScale = 2.4 / width
    this.depthScale = 1.0
    this.smoothing = 0.55 // 0 = sem suavizacao, 1 = congelado

    this.positions = new Float32Array(count * 3)
    this.smoothed = new Float32Array(count * 3)
    this.hasPrevious = false

    this.geometry = new THREE.BufferGeometry()
    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3))
    this.geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2))

    this.material = new THREE.MeshStandardMaterial({
      color: 0xffffff,
      roughness: 0.72,
      metalness: 0.0,
      side: THREE.DoubleSide,
      transparent: true,
      alphaTest: 0.05,
    })

    this.mesh = new THREE.Mesh(this.geometry, this.material)
    this.mesh.visible = false
    this.mesh.frustumCulled = false // a bbox muda a cada frame

    // Wireframe sobreposto: liga/desliga pela UI. Util na apresentacao para
    // mostrar que existe uma malha 3D de verdade por tras da imagem.
    this.wireMaterial = new THREE.MeshBasicMaterial({
      color: 0x5b8cff,
      wireframe: true,
      transparent: true,
      opacity: 0.35,
    })
    this.wireMesh = new THREE.Mesh(this.geometry, this.wireMaterial)
    this.wireMesh.visible = false
    this.wireMesh.frustumCulled = false

    this.texture = null
  }

  /** Adiciona a malha (e o wireframe) a cena. */
  addTo(scene) {
    scene.add(this.mesh)
    scene.add(this.wireMesh)
  }

  /**
   * Define a topologia da malha (quais pontos formam cada triangulo).
   *
   * Calculada uma unica vez por Delaunay. Como os indices do FaceMesh sao
   * semanticamente fixos, a mesma topologia serve para qualquer rosto.
   *
   * @param {number[]} indices  lista achatada de triangulos
   */
  setIndices(indices) {
    this.geometry.setIndex(indices)
    this.hasTopology = indices.length > 0
  }

  /**
   * Define de onde cada vertice tira sua cor.
   *
   * Aqui mora a troca de rostos: o vertice i da malha do usuario recebe a cor
   * que estava no ponto i do rosto FORNECIDO. Passando os landmarks do
   * rosto-alvo, o canto do olho do usuario passa a exibir o canto do olho do
   * alvo. Passando os landmarks do proprio usuario, a malha vira um espelho 3D.
   *
   * @param {{x:number,y:number}[]} points  landmarks da imagem que da a textura
   */
  setUV(points) {
    const uv = this.geometry.getAttribute('uv')
    for (let i = 0; i < this.count; i++) {
      const p = points[i]
      uv.setXY(i, p.x / this.width, 1 - p.y / this.height)
    }
    uv.needsUpdate = true
  }

  /** Troca a textura exibida pela malha (canvas produzido pelo OpenCV). */
  setTexture(canvas) {
    if (this.texture) this.texture.dispose()
    this.texture = new THREE.CanvasTexture(canvas)
    this.texture.colorSpace = THREE.SRGBColorSpace
    this.material.map = this.texture
    this.material.needsUpdate = true
  }

  /** O canvas de textura mudou neste frame e precisa voltar para a GPU. */
  markTextureDirty() {
    if (this.texture) this.texture.needsUpdate = true
  }

  /**
   * Atualiza as posicoes dos vertices a partir dos landmarks do frame atual.
   *
   * Aplica media movel exponencial: o FaceMesh oscila alguns pixels entre
   * quadros consecutivos e, sem suavizacao, a malha treme visivelmente.
   *
   * @param {{x:number,y:number,z:number}[]} points
   */
  updateGeometry(points) {
    const s = this.worldScale
    const cx = this.width / 2
    const cy = this.height / 2
    const a = this.hasPrevious ? Math.min(0.99, Math.max(0, this.smoothing)) : 0

    for (let i = 0; i < this.count; i++) {
      const p = points[i]
      const x = (p.x - cx) * s
      // y da imagem cresce para baixo; no espaco 3D cresce para cima.
      const y = -(p.y - cy) * s
      // z do FaceMesh fica mais negativo conforme o ponto se aproxima.
      const z = -(p.z ?? 0) * s * this.depthScale

      const o = i * 3
      this.smoothed[o] = a * this.smoothed[o] + (1 - a) * x
      this.smoothed[o + 1] = a * this.smoothed[o + 1] + (1 - a) * y
      this.smoothed[o + 2] = a * this.smoothed[o + 2] + (1 - a) * z

      this.positions[o] = this.smoothed[o]
      this.positions[o + 1] = this.smoothed[o + 1]
      this.positions[o + 2] = this.smoothed[o + 2]
    }

    this.hasPrevious = true
    this.geometry.getAttribute('position').needsUpdate = true
    // Normais recalculadas a cada frame para a luz direcional responder a
    // mudanca de expressao e de angulo da cabeca.
    this.geometry.computeVertexNormals()
  }

  setVisible(v) {
    this.mesh.visible = v
    this.wireMesh.visible = v && this.wireVisible === true
  }

  setWireframeVisible(v) {
    this.wireVisible = v
    this.wireMesh.visible = v && this.mesh.visible
  }

  /** Esconde a malha quando nenhum rosto e detectado. */
  onFaceLost() {
    this.mesh.visible = false
    this.wireMesh.visible = false
    this.hasPrevious = false
  }

  dispose() {
    this.geometry.dispose()
    this.material.dispose()
    this.wireMaterial.dispose()
    if (this.texture) this.texture.dispose()
  }
}
