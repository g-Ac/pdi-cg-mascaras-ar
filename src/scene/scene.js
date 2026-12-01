/**
 * scene/scene.js — Computacao Grafica: cena, camera, luzes e renderer.
 *
 * Atende ao requisito 2 do enunciado:
 *   - camera perspectiva + OrbitControls
 *   - duas fontes de luz (direcional + hemisferica)
 *   - texturas dinamicas (o fundo usa o frame da webcam a cada quadro)
 *   - animacao via renderer.setAnimationLoop (configurado em main.js)
 *
 * A luz direcional NAO e fixa: sua posicao e intensidade sao escritas pelo
 * resultado de estimateLighting() do OpenCV, entao a iluminacao da cena 3D
 * acompanha a luz real do ambiente do usuario.
 */

import * as THREE from 'three'
import { OrbitControls } from 'three/addons/controls/OrbitControls.js'

export class Stage {
  constructor(container, backgroundCanvas) {
    this.scene = new THREE.Scene()
    this.scene.background = new THREE.Color(0x0b0d12)

    this.camera = new THREE.PerspectiveCamera(
      45,
      window.innerWidth / window.innerHeight,
      0.1,
      100
    )
    this.camera.position.set(0, 0, 4)

    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false })
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2))
    this.renderer.setSize(window.innerWidth, window.innerHeight)
    this.renderer.outputColorSpace = THREE.SRGBColorSpace
    container.appendChild(this.renderer.domElement)

    this.controls = new OrbitControls(this.camera, this.renderer.domElement)
    this.controls.enableDamping = true
    this.controls.dampingFactor = 0.08
    this.controls.target.set(0, 0, 0)
    this.controls.minDistance = 1.5
    this.controls.maxDistance = 12

    // --- Luz 1: direcional, dirigida pelo PDI -------------------------
    this.keyLight = new THREE.DirectionalLight(0xffffff, 2.0)
    this.keyLight.position.set(1, 1, 2)
    this.scene.add(this.keyLight)

    // --- Luz 2: hemisferica, preenche as sombras ----------------------
    this.fillLight = new THREE.HemisphereLight(0x9fc4ff, 0x20242e, 0.8)
    this.scene.add(this.fillLight)

    // Alvo da luz direcional, para poder reposiciona-la por direcao.
    this.lightTarget = new THREE.Object3D()
    this.scene.add(this.lightTarget)
    this.keyLight.target = this.lightTarget

    // --- Plano de fundo com textura dinamica da webcam ----------------
    this.backgroundTexture = new THREE.CanvasTexture(backgroundCanvas)
    this.backgroundTexture.colorSpace = THREE.SRGBColorSpace
    const bgGeometry = new THREE.PlaneGeometry(8, 6)
    const bgMaterial = new THREE.MeshBasicMaterial({
      map: this.backgroundTexture,
      toneMapped: false,
    })
    this.backdrop = new THREE.Mesh(bgGeometry, bgMaterial)
    this.backdrop.position.set(0, 0, -2.5)
    this.scene.add(this.backdrop)

    // Chao sutil, para dar referencia espacial ao orbitar.
    const grid = new THREE.GridHelper(10, 20, 0x2a3140, 0x1a1f29)
    grid.position.y = -1.6
    this.scene.add(grid)
    this.grid = grid

    this._onResize = this._onResize.bind(this)
    window.addEventListener('resize', this._onResize)
  }

  _onResize() {
    this.camera.aspect = window.innerWidth / window.innerHeight
    this.camera.updateProjectionMatrix()
    this.renderer.setSize(window.innerWidth, window.innerHeight)
  }

  /**
   * Aplica a iluminacao estimada pelo OpenCV.
   * @param {{intensity:number, dirX:number, dirY:number}} light
   */
  applyEstimatedLighting(light, { enabled = true, boost = 2.5 } = {}) {
    if (!enabled) return
    this.keyLight.position.set(light.dirX * 3, light.dirY * 3, 2.5)
    this.keyLight.intensity = 0.4 + light.intensity * boost
    this.fillLight.intensity = 0.3 + light.intensity * 0.8
  }

  /** O fundo so precisa ser reenviado a GPU quando ha frame novo. */
  markBackgroundDirty() {
    this.backgroundTexture.needsUpdate = true
  }

  render() {
    this.controls.update()
    this.renderer.render(this.scene, this.camera)
  }

  dispose() {
    window.removeEventListener('resize', this._onResize)
    this.backgroundTexture.dispose()
    this.backdrop.geometry.dispose()
    this.backdrop.material.dispose()
    this.grid.geometry.dispose()
    this.grid.material.dispose()
    this.controls.dispose()
    this.renderer.dispose()
  }
}
