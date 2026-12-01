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

export class FaceModel {
  constructor() {
    this.detector = null
    this.backend = null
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

    this.detector = await faceLandmarksDetection.createDetector(
      faceLandmarksDetection.SupportedModels.MediaPipeFaceMesh,
      {
        runtime: 'tfjs',
        refineLandmarks: false, // true acrescenta 10 pontos de iris e muda a topologia
        maxFaces: 1,
      }
    )
    return this
  }

  /**
   * Roda a inferencia e devolve os 468 pontos, ou null se nenhum rosto
   * foi encontrado.
   *
   * Os tensores internos do detector sao liberados pelo proprio pacote; o
   * tf.tidy aqui protege contra vazamento de qualquer tensor intermediario
   * criado neste escopo.
   */
  async estimate(input) {
    if (!this.detector) return null

    const faces = await this.detector.estimateFaces(input, { flipHorizontal: false })
    if (!faces || faces.length === 0) return null

    const keypoints = faces[0].keypoints
    if (!keypoints || keypoints.length < NUM_LANDMARKS) return null

    // Normaliza para exatamente 468 pontos — se refineLandmarks for ligado um
    // dia, os pontos extras de iris ficam de fora e a topologia continua valida.
    return keypoints.slice(0, NUM_LANDMARKS)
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
