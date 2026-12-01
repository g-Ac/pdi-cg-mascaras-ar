/**
 * scene/faceMesh.js — o objeto 3D controlado pelos dados de PDI e IA.
 *
 * Este arquivo e o ponto de encontro das tres tecnologias:
 *
 *   TensorFlow.js  ->  posicao dos vertices  (468 pontos do FaceMesh, por frame)
 *   FaceMeshFaceGeometry -> índices canônicos dos triângulos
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

    // O modo webcam usa a mesma escala de unidades por pixel no fundo e na malha.
    this.worldScale = 2.4 / width
    this.depthScale = 1.0
    this.smoothing = 0.55 // 0 = sem suavizacao, 1 = congelado

    this.positions = new Float32Array(count * 3)
    this.smoothedDepth = new Float32Array(count)
    this.hasPrevious = false

    this.geometry = new THREE.BufferGeometry()
    this.geometry.setAttribute('position', new THREE.BufferAttribute(this.positions, 3))
    this.geometry.setAttribute('uv', new THREE.BufferAttribute(new Float32Array(count * 2), 2))
    this.geometry.setAttribute('uv1', new THREE.BufferAttribute(new Float32Array(count * 2), 2))

    const surface = { transparent: true, alphaTest: 0.05 }
    // Na webcam, desenha só faces voltadas à câmera. Triângulos virados no
    // contorno de um perfil podem puxar a textura para o lado oposto.
    this.webcamMaterial = new THREE.MeshBasicMaterial({ ...surface, side: THREE.FrontSide, toneMapped: false })
    this.inspectionMaterial = new THREE.MeshStandardMaterial({
      ...surface,
      side: THREE.DoubleSide,
      roughness: 0.72,
      metalness: 0,
    })
    this.materials = [this.webcamMaterial, this.inspectionMaterial]

    this.mesh = new THREE.Mesh(this.geometry, this.webcamMaterial)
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
    this.blendTexture = null
  }

  /** Adiciona a malha (e o wireframe) a cena. */
  addTo(scene) {
    scene.add(this.mesh)
    scene.add(this.wireMesh)
  }

  /** Define os índices da topologia uma vez, antes de processar os quadros. */
  setIndices(indices) {
    this.geometry.setIndex(indices)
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
    for (const material of this.materials) {
      material.map = this.texture
      material.needsUpdate = true
    }
  }

  /** Usa o canal verde da máscara em escala de cinza como alfa da face. */
  setBlendMask(canvas) {
    if (canvas) {
      if (!this.blendTexture) {
        this.blendTexture = new THREE.CanvasTexture(canvas)
        this.blendTexture.channel = 1 // uv1, no espaço da webcam
        this.blendTexture.generateMipmaps = false
        this.blendTexture.minFilter = THREE.LinearFilter
      }
      this.blendTexture.image = canvas
      this.blendTexture.needsUpdate = true
    }

    const alphaMap = canvas ? this.blendTexture : null
    if (this.webcamMaterial.alphaMap !== alphaMap) {
      for (const material of this.materials) {
        material.alphaMap = alphaMap
        material.alphaTest = alphaMap ? 0.01 : 0.05
        material.needsUpdate = true
      }
    }
  }

  setInspectionMode(enabled) {
    this.mesh.material = enabled ? this.inspectionMaterial : this.webcamMaterial
  }

  setWebcamOpacity(opacity) {
    this.webcamMaterial.opacity = opacity
  }

  /** O canvas de textura mudou neste frame e precisa voltar para a GPU. */
  markTextureDirty() {
    if (this.texture) this.texture.needsUpdate = true
  }

  /**
   * Atualiza as posicoes dos vertices a partir dos landmarks do frame atual.
   *
   * Suaviza a profundidade sem atrasar a posição x/y em relação ao vídeo.
   *
   * @param {{x:number,y:number,z:number}[]} points posicoes dos vertices
   * @param {{x:number,y:number}[]} webcamPoints pontos no espaco da webcam,
   *        para o canal uv1 da mascara de mistura. Quando a geometria passa a
   *        ser a do rosto-alvo, ela nao esta mais no espaco da webcam — mas a
   *        mascara continua precisando estar.
   */
  updateGeometry(points, webcamPoints = points) {
    const s = this.worldScale
    const cx = this.width / 2
    const cy = this.height / 2
    const blendUV = this.geometry.getAttribute('uv1')
    const a = this.hasPrevious ? Math.min(0.99, Math.max(0, this.smoothing)) : 0

    for (let i = 0; i < this.count; i++) {
      const p = points[i]
      const x = (p.x - cx) * s
      // y da imagem cresce para baixo; no espaco 3D cresce para cima.
      const y = -(p.y - cy) * s
      // z do FaceMesh fica mais negativo conforme o ponto se aproxima.
      const z = -(p.z ?? 0)
      this.smoothedDepth[i] = a * this.smoothedDepth[i] + (1 - a) * z

      const o = i * 3
      this.positions[o] = x
      this.positions[o + 1] = y
      this.positions[o + 2] = this.smoothedDepth[i] * s * this.depthScale
      const w = webcamPoints[i]
      blendUV.setXY(i, w.x / this.width, 1 - w.y / this.height)
    }

    this.hasPrevious = true
    this.geometry.getAttribute('position').needsUpdate = true
    blendUV.needsUpdate = true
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
    for (const material of this.materials) material.dispose()
    this.wireMaterial.dispose()
    if (this.texture) this.texture.dispose()
    this.blendTexture?.dispose()
  }
}
