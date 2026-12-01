/**
 * capture.js — aquisicao de imagem.
 *
 * Entrega duas versões do mesmo quadro: 640×480 para o FaceMesh e
 * 320×240 para o OpenCV e a composição.
 */

export const WORK_WIDTH = 320
export const WORK_HEIGHT = 240

export class Capture {
  constructor(videoEl) {
    this.video = videoEl
    this.stream = null
    this.mirrored = true
    this.lastVideoTime = null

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

    this.trackingCanvas = document.createElement('canvas')
    this.trackingCanvas.width = WORK_WIDTH * 2
    this.trackingCanvas.height = WORK_HEIGHT * 2
    this.trackingCtx = this.trackingCanvas.getContext('2d')
  }

  /** Pede acesso a webcam e espera o primeiro frame estar disponivel. */
  async start() {
    this.lastVideoTime = null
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
   * Desenha o quadro inteiro no canvas de trabalho, preservando a proporção.
   */
  grabFrame() {
    if (!this.isReady) return null

    if (this.stillSource) {
      // A imagem fixa ja vem no tamanho do canvas de trabalho e nao e
      // espelhada: ela representa uma foto, nao um reflexo.
      this.ctx.drawImage(this.stillSource, 0, 0, WORK_WIDTH, WORK_HEIGHT)
      return this.canvas
    }

    const time = this.video.currentTime
    if (time === this.lastVideoTime) return null
    this.lastVideoTime = time

    this.trackingCtx.save()
    if (this.mirrored) {
      // As duas versões do quadro compartilham a mesma orientação e recorte.
      this.trackingCtx.translate(this.trackingCanvas.width, 0)
      this.trackingCtx.scale(-1, 1)
    }
    drawFittedFrame(this.trackingCtx, this.video, this.video.videoWidth, this.video.videoHeight)
    this.trackingCtx.restore()
    this.ctx.drawImage(this.trackingCanvas, 0, 0, WORK_WIDTH, WORK_HEIGHT)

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

    drawFittedFrame(ctx, img, img.naturalWidth, img.naturalHeight)

    return canvas
  } finally {
    URL.revokeObjectURL(url)
  }
}

function drawFittedFrame(ctx, source, width, height) {
  const frameWidth = ctx.canvas.width
  const frameHeight = ctx.canvas.height
  const scale = Math.min(frameWidth / width, frameHeight / height)
  const dw = width * scale
  const dh = height * scale
  ctx.fillStyle = '#000'
  ctx.fillRect(0, 0, frameWidth, frameHeight)
  ctx.drawImage(source, (frameWidth - dw) / 2, (frameHeight - dh) / 2, dw, dh)
}
