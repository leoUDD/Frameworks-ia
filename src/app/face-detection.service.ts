/**
 * face-detection.service.ts
 *
 * Deteccion de rostros sobre OpenCV.js (ya cargado por opencv.service.ts).
 * Proyecto Final - Frameworks de IA
 *
 * POR QUE YUNET Y NO HAAR
 *   En las pruebas con Python, el Haar cascade detecto 2 caras en una foto
 *   de una sola persona y devolvio cajas mas amplias que el encuadre de
 *   entrenamiento. Eso importa: ampliar la caja un 10% volteo la prediccion
 *   de emociones de 'happy' (96.4%) a 'neutral' (90.4%) sobre la misma foto.
 *   YuNet devuelve cajas mas ajustadas y menos falsos positivos.
 *
 * FALLBACK
 *   cv.FaceDetectorYN no esta expuesto en todos los builds de opencv.js.
 *   El servicio lo detecta en tiempo de ejecucion y, si no esta, cae a
 *   CascadeClassifier, que si esta siempre. La app funciona igual, con
 *   deteccion algo peor.
 *
 * MEMORIA
 *   opencv.js usa un heap WASM sin recoleccion automatica: cada cv.Mat debe
 *   liberarse con .delete(). Todos los Mat de este servicio se liberan en
 *   bloques finally, incluso si la deteccion lanza una excepcion. Una fuga
 *   aqui se acumula 30 veces por segundo y tumba la pestana en un minuto.
 *
 * ARCHIVOS NECESARIOS en src/assets/models/
 *   face_detection_yunet_2023mar.onnx
 *     https://github.com/opencv/opencv_zoo/tree/main/models/face_detection_yunet
 *   haarcascade_frontalface_default.xml   (solo si se usa el fallback)
 *     https://github.com/opencv/opencv/tree/4.x/data/haarcascades
 */

import { Injectable } from '@angular/core';
import { CajaCara } from './face-analysis.service';

declare const cv: any;

const RUTA_YUNET = 'assets/models/face_detection_yunet_2023mar.onnx';
const RUTA_HAAR = 'assets/models/haarcascade_frontalface_default.xml';

/** Descarta detecciones dudosas. YuNet devuelve score en [0,1]. */
const UMBRAL_SCORE = 0.7;

@Injectable({ providedIn: 'root' })
export class FaceDetectionService {
  private detectorYuNet: any = null;
  private cascada: any = null;
  private tamConfigurado = { ancho: 0, alto: 0 };

  /** Mat reutilizados entre frames: crearlos por frame fragmenta el heap. */
  private matFrame: any = null;
  private matGris: any = null;

  usandoFallback = false;

  /**
   * Debe llamarse DESPUES de que opencv.js este listo.
   * Si se llama antes, `cv` no existe o esta incompleto.
   */
  async inicializar(): Promise<void> {
    if (typeof cv === 'undefined' || !cv.Mat) {
      throw new Error('OpenCV.js no esta cargado todavia');
    }

    const tieneYuNet = typeof cv.FaceDetectorYN !== 'undefined';

    if (tieneYuNet) {
      try {
        await this.cargarEnFS(RUTA_YUNET, 'yunet.onnx');
        // El tamano real se fija en el primer frame con setInputSize
        this.detectorYuNet = new cv.FaceDetectorYN(
          'yunet.onnx', '', new cv.Size(320, 320), UMBRAL_SCORE, 0.3, 5000,
        );
        return;
      } catch (e) {
        console.warn('YuNet no se pudo inicializar, se usa Haar cascade:', e);
      }
    } else {
      console.warn('cv.FaceDetectorYN no existe en este build de opencv.js');
    }

    await this.cargarEnFS(RUTA_HAAR, 'haar.xml');
    this.cascada = new cv.CascadeClassifier();
    if (!this.cascada.load('haar.xml')) {
      throw new Error('No se pudo cargar el clasificador Haar');
    }
    this.usandoFallback = true;
  }

  /**
   * opencv.js no lee de rutas HTTP: los modelos deben escribirse en el
   * sistema de archivos virtual de Emscripten antes de usarlos.
   */
  private async cargarEnFS(url: string, nombre: string): Promise<void> {
    const resp = await fetch(url);
    if (!resp.ok) throw new Error(`No se pudo descargar ${url} (${resp.status})`);
    const datos = new Uint8Array(await resp.arrayBuffer());
    try {
      cv.FS_unlink(nombre);   // por si quedo de una recarga previa
    } catch { /* no existia */ }
    cv.FS_createDataFile('/', nombre, datos, true, false, false);
  }

  get listo(): boolean {
    return this.detectorYuNet !== null || this.cascada !== null;
  }

  /**
   * Detecta caras en un frame y devuelve las cajas en pixeles.
   * Ordenadas de mayor a menor area: la primera suele ser el sujeto principal.
   */
  detectar(fuente: HTMLVideoElement | HTMLCanvasElement): CajaCara[] {
    if (!this.listo) return [];

    const ancho = fuente instanceof HTMLVideoElement ? fuente.videoWidth : fuente.width;
    const alto = fuente instanceof HTMLVideoElement ? fuente.videoHeight : fuente.height;
    if (!ancho || !alto) return [];

    this.asegurarMats(ancho, alto);

    // cv.imread necesita un canvas; si la fuente ya lo es, se usa directo
    const canvasFuente = this.comoCanvas(fuente, ancho, alto);

    let src: any = null;
    try {
      src = cv.imread(canvasFuente);
      return this.detectorYuNet
        ? this.detectarYuNet(src, ancho, alto)
        : this.detectarHaar(src);
    } catch (e) {
      console.error('Error en la deteccion:', e);
      return [];
    } finally {
      src?.delete();
    }
  }

  private detectarYuNet(src: any, ancho: number, alto: number): CajaCara[] {
    if (this.tamConfigurado.ancho !== ancho || this.tamConfigurado.alto !== alto) {
      this.detectorYuNet.setInputSize(new cv.Size(ancho, alto));
      this.tamConfigurado = { ancho, alto };
    }

    // YuNet espera 3 canales; cv.imread entrega RGBA
    let rgb: any = null;
    let caras: any = null;
    try {
      rgb = new cv.Mat();
      cv.cvtColor(src, rgb, cv.COLOR_RGBA2BGR);

      caras = new cv.Mat();
      this.detectorYuNet.detect(rgb, caras);

      // Cada fila: [x, y, w, h, 5 landmarks (10 valores), score]
      const salida: CajaCara[] = [];
      for (let i = 0; i < caras.rows; i++) {
        const score = caras.floatAt(i, 14);
        if (score < UMBRAL_SCORE) continue;
        salida.push({
          x: Math.round(caras.floatAt(i, 0)),
          y: Math.round(caras.floatAt(i, 1)),
          ancho: Math.round(caras.floatAt(i, 2)),
          alto: Math.round(caras.floatAt(i, 3)),
        });
      }
      return this.ordenarPorArea(salida);
    } finally {
      rgb?.delete();
      caras?.delete();
    }
  }

  private detectarHaar(src: any): CajaCara[] {
    let gris: any = null;
    let caras: any = null;
    try {
      gris = new cv.Mat();
      cv.cvtColor(src, gris, cv.COLOR_RGBA2GRAY);
      cv.equalizeHist(gris, gris);   // ayuda con iluminacion despareja

      caras = new cv.RectVector();
      // minNeighbors alto reduce los falsos positivos que se vieron en Python
      this.cascada.detectMultiScale(gris, caras, 1.1, 6, 0, new cv.Size(60, 60));

      const salida: CajaCara[] = [];
      for (let i = 0; i < caras.size(); i++) {
        const r = caras.get(i);
        salida.push({ x: r.x, y: r.y, ancho: r.width, alto: r.height });
      }
      return this.ordenarPorArea(salida);
    } finally {
      gris?.delete();
      caras?.delete();
    }
  }

  private ordenarPorArea(cajas: CajaCara[]): CajaCara[] {
    return cajas.sort((a, b) => b.ancho * b.alto - a.ancho * a.alto);
  }

  private asegurarMats(ancho: number, alto: number): void {
    if (this.matFrame && (this.matFrame.cols !== ancho || this.matFrame.rows !== alto)) {
      this.liberarMats();
    }
    if (!this.matFrame) {
      this.matFrame = new cv.Mat(alto, ancho, cv.CV_8UC4);
      this.matGris = new cv.Mat(alto, ancho, cv.CV_8UC1);
    }
  }

  /** Canvas intermedio solo cuando la fuente es un <video>. */
  private canvasAux: HTMLCanvasElement | null = null;

  private comoCanvas(
    fuente: HTMLVideoElement | HTMLCanvasElement,
    ancho: number,
    alto: number,
  ): HTMLCanvasElement {
    if (fuente instanceof HTMLCanvasElement) return fuente;

    if (!this.canvasAux) {
      this.canvasAux = document.createElement('canvas');
    }
    if (this.canvasAux.width !== ancho || this.canvasAux.height !== alto) {
      this.canvasAux.width = ancho;
      this.canvasAux.height = alto;
    }
    const ctx = this.canvasAux.getContext('2d', { willReadFrequently: true })!;
    ctx.drawImage(fuente, 0, 0, ancho, alto);
    return this.canvasAux;
  }

  private liberarMats(): void {
    this.matFrame?.delete();
    this.matGris?.delete();
    this.matFrame = null;
    this.matGris = null;
  }

  /** Llamar desde ngOnDestroy de la pagina. */
  destruir(): void {
    this.liberarMats();
    this.detectorYuNet?.delete?.();
    this.cascada?.delete?.();
    this.detectorYuNet = null;
    this.cascada = null;
    this.canvasAux = null;
  }
}
