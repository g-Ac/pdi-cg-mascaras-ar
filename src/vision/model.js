/**
 * vision/model.js — aprendizado de maquina (TensorFlow.js).
 *
 * Usa o MediaPipe FaceMesh atraves do pacote @tensorflow-models/face-landmarks-detection
 * com runtime 'tfjs' (sem depender do runtime WASM do MediaPipe).
 *
 * O modelo devolve 468 pontos 3D por rosto. No nosso pipeline esses pontos nao
 * sao apenas um "resultado exibido": eles SAO a geometria da malha renderizada
 * pelo Three.js. E o elo de integracao entre IA e Computacao Grafica.
 */

import * as tf from '@tensorflow/tfjs'
import * as faceLandmarksDetection from '@tensorflow-models/face-landmarks-detection'

/** O FaceMesh base tem 468 pontos. Fixamos esse numero para que a triangulacao
 *  calculada uma vez continue valida em todos os frames. */
export const NUM_LANDMARKS = 468

// Contornos internos fechados do FaceMesh para preservar olhos e boca da webcam.
export const EXPRESSION_CONTOURS = [
  [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246],
  [263, 249, 390, 373, 374, 380, 381, 382, 362, 398, 384, 385, 386, 387, 388, 466],
  [78, 95, 88, 178, 87, 14, 317, 402, 318, 324, 308, 415, 310, 311, 312, 13, 82, 81, 80, 191],
]

/** Estima a rotação lateral pelo eixo 3D entre as duas laterais do rosto. */
export function faceYaw(points) {
  const left = points[234]
  const right = points[454]
  return Math.atan2((right.z ?? 0) - (left.z ?? 0), Math.hypot(right.x - left.x, right.y - left.y))
}

/** Atenua a foto entre 22,5° e 45° de diferença em relação ao ângulo de captura. */
export function swapOpacityForPose(points, targetYaw) {
  const difference = Math.abs(faceYaw(points) - targetYaw)
  const progress = Math.min(1, Math.max(0, (difference - Math.PI / 8) / (Math.PI / 8)))
  return 1 - progress * progress * (3 - 2 * progress)
}

/**
 * Pesos servidos pela propria aplicacao (public/models/).
 *
 * Por padrao o pacote busca os modelos em tfhub.dev em tempo de execucao. Num
 * laboratorio sem internet — ou atras de um proxy — a aplicacao simplesmente
 * nao carregaria. Com os pesos locais (1,85 MB) ela funciona offline e abre
 * em milissegundos em vez de segundos.
 */
const LOCAL_MODELS = {
  landmarkModelUrl: `${import.meta.env.BASE_URL}models/face_mesh/model.json`,
  detectorModelUrl: `${import.meta.env.BASE_URL}models/face_detection/model.json`,
}

/** Origem oficial, usada so se os arquivos locais faltarem. */
const REMOTE_MODELS = {
  landmarkModelUrl:
    'https://tfhub.dev/mediapipe/tfjs-model/face_landmarks_detection/face_mesh/1/model.json?tfjs-format=file',
  detectorModelUrl:
    'https://tfhub.dev/mediapipe/tfjs-model/face_detection/short/1/model.json?tfjs-format=file',
}

export class FaceModel {
  constructor() {
    this.detector = null
    this.inference = Promise.resolve()
    this.backend = null
    /** 'local' ou 'remoto' — exibido na UI. */
    this.modelSource = null
  }

  async load() {
    // WebGL e exigido pelo enunciado e e o unico backend que sustenta
    // inferencia em tempo real nesta carga.
    try {
      await tf.setBackend('webgl')
    } catch {
      await tf.setBackend('cpu')
    }
    await tf.ready()
    this.backend = tf.getBackend()

    try {
      this.detector = await this._createDetector(LOCAL_MODELS)
      this.modelSource = 'local'
    } catch (err) {
      console.warn('[model] pesos locais indisponíveis, tentando tfhub.dev:', err?.message ?? err)
      this.detector = await this._createDetector(REMOTE_MODELS)
      this.modelSource = 'remoto'
    }
    return this
  }

  _createDetector(urls) {
    return faceLandmarksDetection.createDetector(
      faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
      {
        runtime: 'tfjs',
        refineLandmarks: false, // true acrescenta 10 pontos de iris e muda a topologia
        maxFaces: 1,
        ...urls,
      }
    )
  }

  /** Devolve os landmarks sem compartilhar o rastreamento da webcam com a foto. */
  estimate(input, { staticImageMode = false } = {}) {
    const result = this.inference.then(async () => {
      const detector = this.detector
      if (!detector) return null

      // Mesmo em staticImageMode, o detector pode associar a região anterior.
      if (staticImageMode) detector.reset()
      try {
        const faces = await detector.estimateFaces(input, { flipHorizontal: false, staticImageMode })
        const points = faces?.[0]?.keypoints
        return points?.length >= NUM_LANDMARKS ? points.slice(0, NUM_LANDMARKS) : null
      } finally {
        if (staticImageMode && detector === this.detector) detector.reset()
      }
    })
    // Um erro em uma foto não impede a próxima inferência da webcam.
    this.inference = result.catch(() => {})
    return result
  }

  /** Numero de tensores vivos — exibido na UI para evidenciar que nao ha vazamento. */
  memory() {
    return tf.memory()
  }

  dispose() {
    if (this.detector) {
      this.detector.dispose()
      this.detector = null
    }
  }
}

/**
 * Indices de contorno do rosto (borda externa) fornecidos pelo proprio pacote.
 * Usados para construir a envoltoria convexa da mascara no OpenCV.
 */
export function getFaceOvalIndices() {
  const contours = faceLandmarksDetection.util.getKeypointIndexByContour(
    faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh
  )
  return contours.faceOval ?? []
}
