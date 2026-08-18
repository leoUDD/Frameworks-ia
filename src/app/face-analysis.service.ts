/**
 * face-analysis.service.ts
 *
 * Carga los tres modelos ONNX y ejecuta la inferencia en el navegador.
 * Proyecto Final - Frameworks de IA
 *
 * PREPROCESAMIENTO - LEER ANTES DE MODIFICAR
 *
 * 1) Rango 0-255, NO dividir por 255.
 *    Los modelos se construyeron con MobileNetV3(include_preprocessing=True),
 *    asi que la normalizacion esta DENTRO del grafo ONNX. Si aqui se divide
 *    por 255, la entrada queda normalizada dos veces y las predicciones salen
 *    mal sin lanzar ningun error.
 *
 * 2) NO convertir BGR a RGB.
 *    En Python habia que hacerlo porque cv2.imread devuelve BGR. El canvas
 *    del navegador entrega RGBA ya en orden RGB, asi que no hay nada que
 *    invertir. Aplicar la conversion aqui rompe los canales.
 *
 * 3) Escala de grises solo para emociones.
 *    Se usa la misma formula de luminancia que cv2.COLOR_BGR2GRAY
 *    (0.299 R + 0.587 G + 0.114 B) y luego se replica en los 3 canales,
 *    igual que en el entrenamiento con FER2013.
 *
 * 4) Recorte ajustado.
 *    Los experimentos mostraron que ampliar la caja detectada un 10% puede
 *    voltear la prediccion de emociones (happy 96.4% -> neutral 90.4% sobre
 *    la misma foto). MARGEN_CAJA apreta el recorte para acercarlo al encuadre
 *    de FER2013 y UTKFace.
 */

import { Injectable } from '@angular/core';
import * as ort from 'onnxruntime-web';

export interface Prediccion {
  clase: string;
  probabilidad: number;
}

export interface ResultadoAnalisis {
  emocion: Prediccion[];
  sexo: Prediccion[];
  edad: Prediccion[];
  msInferencia: number;
}

/** Caja devuelta por el detector, en pixeles del frame original. */
export interface CajaCara {
  x: number;
  y: number;
  ancho: number;
  alto: number;
}

const TAM_ENTRADA = 96;

/**
 * Recorte relativo a la caja detectada. Negativo = mas ajustado.
 * -0.1 fue el valor que mejor funciono en las pruebas con Haar cascade.
 * Con otro detector conviene recalibrarlo.
 */
const MARGEN_CAJA = -0.1;

/**
 * El orden de las clases es el ALFABETICO con que Keras las asigno al
 * entrenar. Cambiarlo cruza las etiquetas en silencio: el modelo sigue
 * respondiendo, pero con los nombres equivocados.
 */
const CLASES = {
  emocion: ['angry', 'fear', 'happy', 'neutral', 'surprise'],
  sexo: ['hombre', 'mujer'],
  edad: ['adolescente', 'adulto', 'adulto_joven', 'adulto_mayor', 'nino'],
};

/** Etiquetas legibles para la interfaz. */
export const ETIQUETAS: Record<string, string> = {
  angry: 'Enojo',
  fear: 'Miedo',
  happy: 'Alegria',
  neutral: 'Neutral',
  surprise: 'Sorpresa',
  hombre: 'Hombre',
  mujer: 'Mujer',
  nino: 'Nino (0-9)',
  adolescente: 'Adolescente (10-19)',
  adulto_joven: 'Adulto joven (20-29)',
  adulto: 'Adulto (30-59)',
  adulto_mayor: 'Adulto mayor (60+)',
};

@Injectable({ providedIn: 'root' })
export class FaceAnalysisService {
  private sesiones: Record<string, ort.InferenceSession> = {};
  private cargando: Promise<void> | null = null;

  /** Canvas reutilizado para el recorte: crear uno por frame satura el GC. */
  private canvas: HTMLCanvasElement | null = null;
  private ctx: CanvasRenderingContext2D | null = null;

  /**
   * Carga los tres modelos. Es idempotente: llamadas concurrentes comparten
   * la misma promesa en vez de disparar tres descargas.
   */
  async inicializar(): Promise<void> {
    if (this.cargando) return this.cargando;

    this.cargando = (async () => {
      // Los .wasm de onnxruntime deben servirse como assets estaticos.
      // Ver la configuracion de angular.json en el README.
      ort.env.wasm.wasmPaths = '/assets/ort/';
      ort.env.wasm.numThreads = 1; // sin SharedArrayBuffer no hay multihilo

      const opciones: ort.InferenceSession.SessionOptions = {
        executionProviders: ['wasm'],
        graphOptimizationLevel: 'disabled',
      };

      const [emocion, sexo, edad] = await Promise.all([
        ort.InferenceSession.create('assets/models/emociones.onnx', opciones),
        ort.InferenceSession.create('assets/models/sexo.onnx', opciones),
        ort.InferenceSession.create('assets/models/edad.onnx', opciones),
      ]);

      this.sesiones = { emocion, sexo, edad };

      this.canvas = document.createElement('canvas');
      this.canvas.width = TAM_ENTRADA;
      this.canvas.height = TAM_ENTRADA;
      // willReadFrequently evita que el navegador suba el canvas a GPU:
      // aqui solo se lee con getImageData, nunca se dibuja en pantalla.
      this.ctx = this.canvas.getContext('2d', { willReadFrequently: true });
    })();

    return this.cargando;
  }

  get listo(): boolean {
    return Object.keys(this.sesiones).length === 3;
  }

  /**
   * Analiza una cara ya localizada dentro de una imagen o frame de video.
   *
   * Se hace UN solo recorte y se reutiliza para los tres modelos, de modo que
   * los tres vean exactamente la misma region. Solo cambia el numero de
   * canales efectivos (grises para emociones, color para los otros dos).
   */
  async analizar(
    fuente: HTMLVideoElement | HTMLImageElement | HTMLCanvasElement,
    caja: CajaCara,
  ): Promise<ResultadoAnalisis> {
    if (!this.listo) throw new Error('Los modelos aun no estan cargados');
    if (!this.ctx || !this.canvas) throw new Error('Canvas no inicializado');

    const t0 = performance.now();

    const anchoFuente =
      fuente instanceof HTMLVideoElement ? fuente.videoWidth : fuente.width;
    const altoFuente =
      fuente instanceof HTMLVideoElement ? fuente.videoHeight : fuente.height;

    const ajustada = this.ajustarCaja(caja, anchoFuente, altoFuente);

    this.ctx.drawImage(
      fuente,
      ajustada.x, ajustada.y, ajustada.ancho, ajustada.alto,
      0, 0, TAM_ENTRADA, TAM_ENTRADA,
    );
    const pixeles = this.ctx.getImageData(0, 0, TAM_ENTRADA, TAM_ENTRADA).data;

    const tensorColor = this.aTensor(pixeles, false);
    const tensorGris = this.aTensor(pixeles, true);

    const emocion = await this.inferir('emocion', tensorGris, CLASES.emocion);
    const sexo = await this.inferir('sexo', tensorColor, CLASES.sexo);
    const edad = await this.inferir('edad', tensorColor, CLASES.edad);

    return { emocion, sexo, edad, msInferencia: performance.now() - t0 };
  }

  /** Aplica MARGEN_CAJA y recorta contra los bordes del frame. */
  private ajustarCaja(caja: CajaCara, anchoMax: number, altoMax: number): CajaCara {
    const dx = caja.ancho * MARGEN_CAJA;
    const dy = caja.alto * MARGEN_CAJA;

    const x = Math.max(0, Math.round(caja.x - dx));
    const y = Math.max(0, Math.round(caja.y - dy));
    const ancho = Math.min(anchoMax - x, Math.round(caja.ancho + 2 * dx));
    const alto = Math.min(altoMax - y, Math.round(caja.alto + 2 * dy));

    return { x, y, ancho: Math.max(1, ancho), alto: Math.max(1, alto) };
  }

  /**
   * RGBA del canvas -> Float32Array NHWC en rango 0-255.
   *
   * El canvas entrega 4 bytes por pixel (R,G,B,A) y el modelo espera 3
   * canales sin alfa, de ahi el salto de 4 en 4.
   */
  private aTensor(pixeles: Uint8ClampedArray, grises: boolean): ort.Tensor {
    const n = TAM_ENTRADA * TAM_ENTRADA;
    const datos = new Float32Array(n * 3);

    for (let i = 0; i < n; i++) {
      const p = i * 4;
      const r = pixeles[p];
      const g = pixeles[p + 1];
      const b = pixeles[p + 2];

      if (grises) {
        // Misma formula que cv2.COLOR_BGR2GRAY, replicada a 3 canales
        const y = 0.299 * r + 0.587 * g + 0.114 * b;
        datos[i * 3] = y;
        datos[i * 3 + 1] = y;
        datos[i * 3 + 2] = y;
      } else {
        datos[i * 3] = r;
        datos[i * 3 + 1] = g;
        datos[i * 3 + 2] = b;
      }
    }

    return new ort.Tensor('float32', datos, [1, TAM_ENTRADA, TAM_ENTRADA, 3]);
  }

  /**
   * Ejecuta un modelo y devuelve las clases ordenadas por probabilidad.
   *
   * Los nombres de entrada y salida se leen de la sesion en vez de
   * escribirse a mano: dependen de como quedo el grafo al convertir con
   * tf2onnx y pueden cambiar si se reexporta.
   */
  private async inferir(
    modelo: string,
    tensor: ort.Tensor,
    clases: string[],
  ): Promise<Prediccion[]> {
    const sesion = this.sesiones[modelo];
    const salida = await sesion.run({ [sesion.inputNames[0]]: tensor });
    const probs = salida[sesion.outputNames[0]].data as Float32Array;

    if (probs.length !== clases.length) {
      throw new Error(
        `El modelo '${modelo}' devolvio ${probs.length} salidas pero hay ` +
        `${clases.length} clases definidas. Las etiquetas quedarian cruzadas.`,
      );
    }

    // La softmax ya esta en el grafo: estos valores suman 1
    return clases
      .map((clase, i) => ({ clase, probabilidad: probs[i] }))
      .sort((a, b) => b.probabilidad - a.probabilidad);
  }

  /**
   * Diferencia entre las dos primeras probabilidades.
   *
   * Util sobre todo en edad: en las pruebas hubo un caso de 47.7% vs 47.7%
   * entre 'adulto_joven' y 'adulto'. Mostrar solo la ganadora en ese
   * escenario transmite una certeza que el modelo no tiene.
   */
  esAmbiguo(preds: Prediccion[], umbral = 0.10): boolean {
    return preds.length >= 2 &&
      preds[0].probabilidad - preds[1].probabilidad < umbral;
  }
}
