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
    Detecta tentativas de habilidades locomotoras (A-B) analisando
    os extremos (esquerda/direita) da posição X do indivíduo.
    
    Modos Suportados:
    - 'simples'/'auto': Captura a "ida e volta" completa.
    - 'ida': Captura apenas os trechos de "ida". A direção da "ida" é definida
             pelo primeiro movimento detectado no vídeo.
    """
    
    # ------------------------------------------------------------
    # ETAPAS 1 a 4 (Extração e Detecção de Extremos)
    # ------------------------------------------------------------
    mp_pose = mp.solutions.pose
    mp_drawing = mp.solutions.drawing_utils
    pose = mp_pose.Pose(static_image_mode=False, model_complexity=1, enable_segmentation=False, min_detection_confidence=0.5)
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened(): raise IOError(f"Erro ao abrir o vídeo: {video_path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps == 0: fps = 30.0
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
                x_vals_list = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.RIGHT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x]
                x_center = np.mean(x_vals_list)
                positions_by_id[0].append((frame_idx, x_center))
                cv2.putText(debug_frame, f"X: {x_center:.2f}", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 0), 2)
            else:
                positions_by_id[0].append((frame_idx, np.nan))
                cv2.putText(debug_frame, "POSE NAO DETECTADA", (50, 50), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2)
            h, w, _ = debug_frame.shape
            scale = 1080 / w
            if scale < 1: debug_frame = cv2.resize(debug_frame, (int(w * scale), int(h * scale)))
            cv2.imshow("Debug MediaPipe", debug_frame)
            if cv2.waitKey(1) & 0xFF == ord('q'):
                user_interrupted = True
                break
            frame_idx += 1
        cv2.destroyAllWindows()
    else:
        print("Iniciando extração de pose (modo headless)...")
        while True:
            ret, frame = cap.read()
            if not ret: break
            frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            results = pose.process(frame_rgb)
            if results.pose_landmarks:
                lm = results.pose_landmarks.landmark
                x_vals_list = [lm[mp_pose.PoseLandmark.LEFT_HIP].x, lm[mp_pose.PoseLandmark.RIGHT_HIP].x, lm[mp_pose.PoseLandmark.LEFT_ANKLE].x, lm[mp_pose.PoseLandmark.RIGHT_ANKLE].x]
                x_center = np.mean(x_vals_list)
                positions_by_id[0].append((frame_idx, x_center))
            else:
                positions_by_id[0].append((frame_idx, np.nan))
            if frame_idx % 100 == 0: print(f"  ... processado frame {frame_idx}/{frame_count}")
            frame_idx += 1
    cap.release()
    pose.close()
    if user_interrupted: return []
    main_id = 0
    coords = positions_by_id[main_id]
    if not coords: return []
    frames = np.array([f for f, _ in coords])
    x_vals = np.array([x for _, x in coords])
    x_series = pd.Series(x_vals)
    x_vals_interpolated = x_series.interpolate(method='linear', limit_direction='both').values
    PROMINENCIA_MINIMA = 0.25
    DISTANCIA_MINIMA_FRAMES = int(fps * 2)
    window = int(fps * 0.5) or 1
    x_smooth = np.convolve(x_vals_interpolated, np.ones(window) / window, mode="same")
    peaks_right, _ = find_peaks(x_smooth, distance=DISTANCIA_MINIMA_FRAMES, prominence=PROMINENCIA_MINIMA)
    peaks_left, _ = find_peaks(-x_smooth, distance=DISTANCIA_MINIMA_FRAMES, prominence=PROMINENCIA_MINIMA)
    extremes = sorted(list(peaks_right) + list(peaks_left))
    extremes = np.array(extremes, dtype=int)
    if plot:
        plt.figure(figsize=(20, 6))
        plt.title("Sinal de Posição X e Picos Detectados")
        plt.plot(frames, x_smooth, label='Posição X Suavizada')
        plt.plot(frames[peaks_right], x_smooth[peaks_right], "x", color='red', label='Extremo Direito')
        plt.plot(frames[peaks_left], x_smooth[peaks_left], "o", color='green', label='Extremo Esquerdo')
        plt.legend()
        plt.grid(True)
        plt.show()
    
    if len(extremes) < 2:
        print("Movimento insuficiente para detectar tentativas.")
        return [] 

    # ------------------------------------------------------------
    # ETAPA 5: Determinar tentativas (LÓGICA RELATIVA "PRIMEIRO MOVIMENTO")
    # ------------------------------------------------------------
    segments = []
    
    if mode == 'ida':
        print("\nModo de detecção: Apenas 'Ida' (com análise de direção relativa)")
        
        # Posição X de cada extremo detectado no sinal suavizado
        pos_extremos = x_smooth[extremes]
        
        # O primeiro movimento (entre o extremo 0 e 1) define a "direção da ida"
        # np.sign retorna +1 se for E->D, -1 se for D->E
        direcao_da_ida = np.sign(pos_extremos[1] - pos_extremos[0])

        if direcao_da_ida > 0:
            print("Direção da 'ida' definida pelo primeiro movimento: Esquerda para a Direita.")
        else:
            print("Direção da 'ida' definida pelo primeiro movimento: Direita para a Esquerda.")

        # Itera por todos os trechos entre os extremos
        for i in range(len(extremes) - 1):
            start_extremo_idx = extremes[i]
            end_extremo_idx = extremes[i+1]
            
            # Direção deste trecho específico
            direcao_trecho_atual = np.sign(x_smooth[end_extremo_idx] - x_smooth[start_extremo_idx])
            
            # Se a direção do trecho atual for a mesma da "ida", é uma tentativa válida
            if direcao_trecho_atual == direcao_da_ida:
                start_frame = frames[start_extremo_idx]
                end_frame = frames[end_extremo_idx]
                segments.append((int(start_frame), int(end_frame)))
                print(f"  → 'Ida' (direção correspondente) válida encontrada: frames {start_frame} a {end_frame}")
            else:
                start_frame = frames[start_extremo_idx]
                end_frame = frames[end_extremo_idx]
                print(f"  → 'Volta' (direção oposta) ignorada: frames {start_frame} a {end_frame}")

    else: # Modo 'simples' ou 'auto' (Lógica original de ida-e-volta)
        print("\nModo de detecção: 'Ida e Volta'")
        for i in range(0, len(extremes) - 1, 2):
            start = frames[extremes[i]]
            if i + 2 < len(extremes):
                end = frames[extremes[i + 2]]
            else:
                end = frames[-1]
            segments.append((int(start), int(end)))
    
    print(f"\nProcessamento finalizado. {len(segments)} tentativas salvas.")
    return segments