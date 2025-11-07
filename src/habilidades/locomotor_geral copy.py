import cv2
import mediapipe as mp
import numpy as np
import pandas as pd
from scipy.signal import find_peaks
import matplotlib.pyplot as plt
from collections import defaultdict

def detect_trials(video_path: str, n_trials: int = None, plot: bool = False, 
                  mode: str = 'simples', visual_debug: bool = False):
    """
    Detecta tentativas de 'corrida' analisando os extremos (esquerda/direita)
    da posição X do indivíduo no vídeo.
    """
    
    # ------------------------------------------------------------
    # CONFIGURAÇÃO
    # ------------------------------------------------------------
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose(static_image_mode=False, 
                        model_complexity=1, 
                        enable_segmentation=False, 
                        min_detection_confidence=0.5)

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Erro ao abrir o vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0: fps = 30.0 # Fallback

    # ------------------------------------------------------------
    # ETAPA 1: Extração (Com ou Sem Debug Visual)
    # ------------------------------------------------------------
    positions_by_id = defaultdict(list)
    frame_idx = 0
    user_interrupted = False

    if visual_debug:
        print("\n--- INICIANDO DEPURAÇÃO VISUAL (Pressione 'q' para pular) ---")
        while True:
            ret, frame = cap.read()
            if not ret: break
            debug_frame = frame.copy()
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            
            if results.pose_landmarks:
                mp_drawing.draw_landmarks(debug_frame, results.pose_landmarks, mp_pose.POSE_CONNECTIONS)
                lm = results.pose_landmarks.landmark
                x_vals_list = [
                    lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.RIGHT_HIP].x,
                    lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x,
                ]
                x_center = np.mean(x_vals_list)
                positions_by_id[0].append((frame_idx, x_center))
                cv2.putText(debug_frame, f"X: {x_center:.2f}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                positions_by_id[0].append((frame_idx, np.nan))
                cv2.putText(debug_frame, "POSE NAO DETECTADA", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)

            # Redimensiona para caber na tela
            h, w, _ = debug_frame.shape
            scale = 1080 / w # Ajuste 1080 para a largura da sua tela
            if scale < 1:
                 debug_frame = cv2.resize(debug_frame, (int(w * scale), int(h * scale)))

            cv2.imshow("Debug MediaPipe - Pressione 'q' para pular", debug_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                print("Depuração visual interrompida pelo usuário.")
                user_interrupted = True
                break
            frame_idx += 1
        cv2.destroyAllWindows()

    else:
        # Modo "Headless" (sem debug visual, mais rápido)
        print("Iniciando extração de pose (modo headless)...")
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                x_vals_list = [
                    lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.RIGHT_HIP].x,
                    lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x,
                ]
                x_center = np.mean(x_vals_list)
                positions_by_id[0].append((frame_idx, x_center))
            else:
                positions_by_id[0].append((frame_idx, np.nan))
            
            if frame_idx % 100 == 0:
                print(f"  ... processado frame {frame_idx}/{frame_count}")
            frame_idx += 1
        print(f"Extração finalizada. {frame_idx} frames processados.")

    cap.release()
    pose.close()

    if user_interrupted:
        return [] # Retorna lista vazia se usuário cancelou

    # ------------------------------------------------------------
    # ETAPA 2: Escolher trajetória e interpolar
    # ------------------------------------------------------------
    if mode == "auto":
        # (Sua lógica para escolher a pessoa principal viria aqui)
        main_id = 0 # Mantendo 'simples' por enquanto
    else:
        main_id = 0

    coords = positions_by_id[main_id]
    if not coords:
        print("Nenhuma coordenada extraída.")
        return []
        
    frames = np.array([f for f, _ in coords])
    x_vals = np.array([x for _, x in coords])

    x_series = pd.Series(x_vals)
    x_vals_interpolated = x_series.interpolate(method='linear', limit_direction='both').values

    # ------------------------------------------------------------
    # ETAPA 3 e 4: Suavizar e Detectar extremos
    # ------------------------------------------------------------
    # Ajuste de parâmetros (do seu script)
    PROMINENCIA_MINIMA = 0.2 
    DISTANCIA_MINIMA_FRAMES = int(fps * 5) 
    window = int(fps) or 1
    
    x_smooth = np.convolve(x_vals_interpolated, np.ones(window) / window, mode="same")

    print(f"Buscando picos com Prominência > {PROMINENCIA_MINIMA} e Distância > {DISTANCIA_MINIMA_FRAMES} frames...")
    peaks_right, _ = find_peaks(x_smooth, distance=DISTANCIA_MINIMA_FRAMES, prominence=PROMINENCIA_MINIMA)
    peaks_left, _ = find_peaks(-x_smooth, distance=DISTANCIA_MINIMA_FRAMES, prominence=PROMINENCIA_MINIMA)
    extremes = sorted(list(peaks_right) + list(peaks_left))
    extremes = np.array(extremes, dtype=int)

    # ------------------------------------------------------------
    # ETAPA 3.5: Plot de diagnóstico (se plot=True)
    # ------------------------------------------------------------
    if plot:
        print("Gerando gráfico de diagnóstico...")
        plt.figure(figsize=(20, 6))
        plt.title("Sinal de Posição X (Suavizado) e Picos Detectados")
        plt.plot(frames, x_smooth, label='Posição X Suavizada')
        plt.plot(frames[peaks_right], x_smooth[peaks_right], "x", color='red', label='Extremo Direito (Picos)')
        plt.plot(frames[peaks_left], x_smooth[peaks_left], "o", color='green', label='Extremo Esquerdo (Vales)')
        plt.xlabel("Frame")
        plt.ylabel("Posição X Normalizada")
        plt.legend()
        plt.grid(True)
        plt.show() # Usamos show() ao invés de savefig() para ser interativo

    if len(extremes) < 2:
        print("Movimento insuficiente para detectar tentativas. Verifique os parâmetros.")
        return [] # Retorna lista vazia


    # ------------------------------------------------------------
    # ETAPA 5: Determinar tentativas completas
    # ------------------------------------------------------------
    segments = []
    for i in range(0, len(extremes) - 1, 2):
        start = frames[extremes[i]]
        if i + 2 < len(extremes):
            end = frames[extremes[i + 2]]
        else:
            end = frames[-1]
        segments.append((int(start), int(end)))

    # Garante cobertura total
    if segments[0][0] > 0:
        segments[0] = (0, segments[0][1])
    if segments[-1][1] < frames[-1]:
        segments[-1] = (segments[-1][0], frames[-1])

    print(f"Tentativas detectadas: {len(segments)}")
    for i, (s, e) in enumerate(segments):
        print(f" → Tentativa {i+1}: frames {s} até {e}")

    # ETAPA 6 (Recorte) é removida. Apenas retornamos os segmentos.
    return segments