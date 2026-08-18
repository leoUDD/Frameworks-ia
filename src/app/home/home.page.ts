/**
 * home.page.ts
 *
 * Camara + deteccion facial + los tres modelos.
 * Proyecto Final - Frameworks de IA
 *
 * PATRON DEL LOOP
 *   requestAnimationFrame corre FUERA de NgZone: a 60 fps, dejarlo dentro
 *   dispararia deteccion de cambios 60 veces por segundo y la UI se arrastra.
 *   Solo se entra a la zona cuando hay resultados nuevos que mostrar.
 *
 * THROTTLING
 *   Los tres modelos suman ~250 ms en WASM sin multihilo. Analizar cada frame
 *   es imposible, asi que se analiza 1 de cada FRAMES_POR_ANALISIS. El video
 *   sigue fluido; solo los resultados se actualizan mas lento.
 *
 *   El flag `analizando` evita encolar inferencias: sin el, si una tarda mas
 *   que el intervalo, se acumulan en paralelo y la pestana se congela.
 */

import {
  Component, ElementRef, NgZone, OnDestroy, ViewChild, ChangeDetectorRef,
} from '@angular/core';
import { CommonModule } from '@angular/common';
import { IonicModule } from '@ionic/angular';

import {
  FaceAnalysisService, ResultadoAnalisis, Prediccion, ETIQUETAS, CajaCara,
} from '../face-analysis.service';
import { FaceDetectionService } from '../face-detection.service';

declare const cv: any;

/** A 60 fps, 15 => ~4 analisis por segundo. Subir si el equipo va lento. */
const FRAMES_POR_ANALISIS = 5;

@Component({
  selector: 'app-home',
  standalone: true,
  imports: [CommonModule, IonicModule],
  templateUrl: './home.page.html',
  styleUrls: ['./home.page.scss'],
})
export class HomePage implements OnDestroy {
  @ViewChild('video', { static: false }) videoRef!: ElementRef<HTMLVideoElement>;
  @ViewChild('overlay', { static: false }) overlayRef!: ElementRef<HTMLCanvasElement>;

  estado = 'Iniciando...';
  error = '';
  activa = false;
  usandoFallback = false;

  fps = 0;
  msInferencia = 0;
  resultado: ResultadoAnalisis | null = null;
  sinCara = false;

  private stream: MediaStream | null = null;
  private detenido = true;
  private frame = 0;
  private analizando = false;
  private ultimoT = 0;
  private cajaActual: CajaCara | null = null;

  constructor(
    private analisis: FaceAnalysisService,
    private deteccion: FaceDetectionService,
    private zone: NgZone,
    private cdr: ChangeDetectorRef,
  ) {}

  async iniciar(): Promise<void> {
    this.error = '';
    try {
      this.estado = 'Esperando OpenCV.js...';
      this.cdr.detectChanges();
      await this.esperarOpenCV();

      this.estado = 'Cargando modelos...';
      this.cdr.detectChanges();
      await Promise.all([
        this.analisis.inicializar(),
        this.deteccion.inicializar(),
      ]);
      this.usandoFallback = this.deteccion.usandoFallback;

      this.estado = 'Pidiendo camara...';
      this.cdr.detectChanges();
      this.stream = await navigator.mediaDevices.getUserMedia({
        video: { width: { ideal: 640 }, height: { ideal: 480 }, facingMode: 'user' },
        audio: false,
      });

      const video = this.videoRef.nativeElement;
      video.srcObject = this.stream;
      await video.play();

      const overlay = this.overlayRef.nativeElement;
      overlay.width = video.videoWidth;
      overlay.height = video.videoHeight;

      this.activa = true;
      this.detenido = false;
      this.estado = 'Analizando';
      this.ultimoT = performance.now();

      this.zone.runOutsideAngular(() => this.loop());
    } catch (e: any) {
      // getUserMedia falla si no hay permiso, no hay camara, o el origen
      // no es seguro (https o localhost)
      this.error = e?.message ?? String(e);
      this.estado = 'Error';
      this.cdr.detectChanges();
    }
  }

  detener(): void {
    this.detenido = true;
    this.activa = false;
    this.stream?.getTracks().forEach(t => t.stop());
    this.stream = null;
    this.estado = 'Detenido';
  }

  /**
   * opencv.js expone cv.Mat solo cuando el WASM termino de inicializar.
   * Si el proyecto ya tiene un opencv.service.ts con una promesa de listo,
   * conviene usar esa en vez de este sondeo.
   */
  private esperarOpenCV(timeoutMs = 30000): Promise<void> {
    return new Promise((resolve, reject) => {
      const t0 = Date.now();
      const revisar = () => {
        if (typeof cv !== 'undefined' && cv.Mat) return resolve();
        if (Date.now() - t0 > timeoutMs) {
          return reject(new Error('OpenCV.js no cargo (revisa el script en index.html)'));
        }
        setTimeout(revisar, 100);
      };
      revisar();
    });
  }

  private loop(): void {
    if (this.detenido) return;
    requestAnimationFrame(() => this.loop());

    const ahora = performance.now();
    const delta = ahora - this.ultimoT;
    this.ultimoT = ahora;
    if (delta > 0) {
      // Suavizado exponencial: evita que el numero salte en cada frame
      this.fps = this.fps === 0 ? 1000 / delta : 0.85 * this.fps + 0.15 * (1000 / delta);
    }

    this.dibujarCaja();

    this.frame++;
    if (this.frame % FRAMES_POR_ANALISIS !== 0 || this.analizando) return;

    const video = this.videoRef.nativeElement;
    const cajas = this.deteccion.detectar(video);

    if (!cajas.length) {
      this.cajaActual = null;
      if (!this.sinCara) {
        this.zone.run(() => { this.sinCara = true; });
      }
      return;
    }

    this.cajaActual = cajas[0];
    this.analizando = true;

    this.analisis.analizar(video, cajas[0])
      .then(r => this.zone.run(() => {
        this.resultado = r;
        this.msInferencia = r.msInferencia;
        this.sinCara = false;
      }))
      .catch(e => console.error('Error de inferencia:', e))
      .finally(() => { this.analizando = false; });
  }

  /** Se redibuja cada frame para que el recuadro siga la cara sin saltos. */
  private dibujarCaja(): void {
    const ctx = this.overlayRef?.nativeElement?.getContext('2d');
    if (!ctx) return;

    const { width, height } = this.overlayRef.nativeElement;
    ctx.clearRect(0, 0, width, height);
    if (!this.cajaActual) return;

    const c = this.cajaActual;
    ctx.strokeStyle = '#2dd36f';
    ctx.lineWidth = 3;
    ctx.strokeRect(c.x, c.y, c.ancho, c.alto);
  }

  // ---- helpers para el template ----

  etiqueta(clase: string): string {
    return ETIQUETAS[clase] ?? clase;
  }

  porcentaje(p: Prediccion): string {
    return (p.probabilidad * 100).toFixed(1) + '%';
  }

  /**
   * En edad hubo un caso de 47.7% vs 47.7% entre 'adulto_joven' y 'adulto'.
   * Mostrar solo la ganadora ahi transmite una certeza que el modelo no tiene.
   */
  esAmbiguo(preds: Prediccion[] | undefined): boolean {
    return !!preds && this.analisis.esAmbiguo(preds);
  }

  ngOnDestroy(): void {
    this.detener();
    this.deteccion.destruir();
  }
}
