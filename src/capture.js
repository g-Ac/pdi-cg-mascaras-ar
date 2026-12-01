/**
 * capture.js — aquisicao de imagem.
 *
 * Responsabilidade unica: entregar frames da webcam (ou de uma foto carregada)
 * como ImageData numa resolucao reduzida e constante.
 *
 * Por que resolucao reduzida: tanto a inferencia do TensorFlow.js quanto as
 * operacoes do OpenCV.js custam proporcionalmente ao numero de pixels. O
 * enunciado sugere 320x240 para manter >= 15 FPS; a renderizacao 3D continua
 * acontecendo na resolucao cheia da tela.
 */

export const WORK_WIDTH = 320
export const WORK_HEIGHT = 240

export class Capture {
  constructor(videoEl) {
    this.video = videoEl
    this.stream = null
    this.mirrored = true

    // Fonte alternativa: quando definida, substitui a webcam como entrada do
    // pipeline. Permite que a aplicacao continue utilizavel num computador sem
    // camera (ou com a permissao negada) e e o que torna o autoteste possivel.
    this.stillSource = null

    // Canvas de trabalho: todo frame da webcam passa por aqui antes de ir
    // para o OpenCV ou para o modelo.
    this.canvas = document.createElement('canvas')
    this.canvas.width = WORK_WIDTH
    this.canvas.height = WORK_HEIGHT
    this.ctx = this.canvas.getContext('2d', { willReadFrequently: true })
  }

  /** Pede acesso a webcam e espera o primeiro frame estar disponivel. */
  async start() {
    this.stream = await navigator.mediaDevices.getUserMedia({
      video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
      audio: false,
    })
    this.video.srcObject = this.stream
    await this.video.play()

    // readyState >= 2 garante que ha dados de video para desenhar.
    if (this.video.readyState < 2) {
      await new Promise((resolve) => {
        this.video.addEventListener('loadeddata', resolve, { once: true })
      })
    }
    return this.video
  }

  /** Passa a alimentar o pipeline com uma imagem fixa em vez da webcam. */
  useStillImage(source) {
    this.stillSource = source
  }

  /** Volta a usar a webcam como entrada. */
  useCamera() {
    this.stillSource = null
  }

  get isStill() {
    return this.stillSource !== null
  }

  /** true quando ha um frame novo pronto para ser lido. */
  get isReady() {
    if (this.stillSource) return true
    return this.video.readyState >= 2 && this.video.videoWidth > 0
  }

  /**
   * Desenha o frame atual no canvas de trabalho, com recorte "cover" para
   * preservar a proporcao do rosto (esticar deformaria os landmarks).
   */
  grabFrame() {
    if (!this.isReady) return null

    if (this.stillSource) {
      // A imagem fixa ja vem no tamanho do canvas de trabalho e nao e
      // espelhada: ela representa uma foto, nao um reflexo.
      this.ctx.drawImage(this.stillSource, 0, 0, WORK_WIDTH, WORK_HEIGHT)
      return this.canvas
    }

    const vw = this.video.videoWidth
    const vh = this.video.videoHeight
    const scale = Math.max(WORK_WIDTH / vw, WORK_HEIGHT / vh)
    const dw = vw * scale
    const dh = vh * scale
    const dx = (WORK_WIDTH - dw) / 2
    const dy = (WORK_HEIGHT - dh) / 2

    this.ctx.save()
    if (this.mirrored) {
      // Efeito espelho: o usuario ve a cena reagir do mesmo lado que se moveu.
      // Espelhar aqui (e nao na cena) mantem imagem, landmarks e mascara
      // sempre no mesmo sistema de coordenadas.
      this.ctx.translate(WORK_WIDTH, 0)
      this.ctx.scale(-1, 1)
    }
    this.ctx.drawImage(this.video, dx, dy, dw, dh)
    this.ctx.restore()

    return this.canvas
  }

  /** ImageData do canvas de trabalho, formato esperado pelo cv.matFromImageData. */
  getImageData() {
    return this.ctx.getImageData(0, 0, WORK_WIDTH, WORK_HEIGHT)
  }

  /** Copia independente do frame atual — usada ao capturar o rosto-alvo. */
  snapshot() {
    const copy = document.createElement('canvas')
    copy.width = WORK_WIDTH
    copy.height = WORK_HEIGHT
    copy.getContext('2d').drawImage(this.canvas, 0, 0)
    return copy
  }

  stop() {
    if (this.stream) {
      for (const track of this.stream.getTracks()) track.stop()
      this.stream = null
    }
    this.video.srcObject = null
  }
}

/**
 * Carrega um arquivo de imagem num canvas do mesmo tamanho do canvas de
 * trabalho, para que o rosto-alvo vindo de arquivo e o vindo da webcam
 * sigam exatamente o mesmo caminho no pipeline.
 */
export async function imageFileToCanvas(file) {
  const url = URL.createObjectURL(file)
  try {
    const img = new Image()
    img.src = url
    await img.decode()

    const canvas = document.createElement('canvas')
    canvas.width = WORK_WIDTH
    canvas.height = WORK_HEIGHT
    const ctx = canvas.getContext('2d', { willReadFrequently: true })

    const scale = Math.max(WORK_WIDTH / img.width, WORK_HEIGHT / img.height)
    const dw = img.width * scale
    const dh = img.height * scale
    ctx.drawImage(img, (WORK_WIDTH - dw) / 2, (WORK_HEIGHT - dh) / 2, dw, dh)

    return canvas
  } finally {
    URL.revokeObjectURL(url)
  }
}
