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
    
    Modos Suportados (via --mode):
    - 'simples' (padrão): Captura "ida e volta" completa (A->B + B->A) como 1 tentativa.
    - 'so_ida_direcional': Captura apenas "idas" (A->B), descarta "voltas" (B->A).
    - 'cada_trecho': Captura "ida" (A->B) como T1 e "volta" (B->A) como T2.
    """
    
    # ------------------------------------------------------------
    # ETAPAS 1-4 (Extração, Detecção de Picos)
    # (Exatamente como o seu código anterior, omitido por brevidade)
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

    # (Loop de extração de pose omitido...)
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
            h, w, _ = debug_frame.shape
            scale = 1080 / w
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
    if user_interrupted: return []
    main_id = 0
    coords = positions_by_id[main_id]
    if not coords:
        print("Nenhuma coordenada extraída.")
        return []
    frames = np.array([f for f, _ in coords])
    x_vals = np.array([x for _, x in coords])
    x_series = pd.Series(x_vals)
    x_vals_interpolated = x_series.interpolate(method='linear', limit_direction='both').values

    PROMINENCIA_MINIMA = 0.15 
    DISTANCIA_MINIMA_FRAMES = int(fps * 2) # ~119 frames
    window = int(fps * 0.5) or 1
    
    x_smooth = np.convolve(x_vals_interpolated, np.ones(window) / window, mode="same")

    print(f"Buscando picos com Prominência > {PROMINENCIA_MINIMA} e Distância > {DISTANCIA_MINIMA_FRAMES} frames...")
    peaks_right, _ = find_peaks(x_smooth, distance=DISTANCIA_MINIMA_FRAMES, prominence=PROMINENCIA_MINIMA)
    peaks_left, _ = find_peaks(-x_smooth, distance=DISTANCIA_MINIMA_FRAMES, prominence=PROMINENCIA_MINIMA)
    
    # --- LÓGICA ROBUSTA DE DETECÇÃO DE EXTREMOS (COM PLATÔ) ---
    extremes_detectados = sorted(list(peaks_right) + list(peaks_left))
    if not extremes_detectados:
        print("Nenhum pico de movimento detectado.")
        return []

    frames_finais_index = frames[-1]
    tolerancia_frames = int(fps * 1.5) 
    
    extremes_finais = []
    if extremes_detectados[0] > tolerancia_frames:
        extremes_finais.append(0) 
    extremes_finais.extend(extremes_detectados)
    if (frames_finais_index - extremes_detectados[-1]) > tolerancia_frames:
        extremes_finais.append(frames_finais_index) 
    
    extremes = np.array(sorted(list(set(extremes_finais))), dtype=int)
    # --- FIM DA LÓGICA DE DETECÇÃO ---
    
    if plot:
        print("Gerando gráfico de diagnóstico...")
        plt.figure(figsize=(20, 6))
        plt.title("Sinal de Posição X (Suavizado) e Picos Detectados")
        plt.plot(frames, x_smooth, label='Posição X Suavizada')
        plt.plot(frames[peaks_right], x_smooth[peaks_right], "x", color='red', label='Extremo Direito (Picos)')
        plt.plot(frames[peaks_left], x_smooth[peaks_left], "o", color='green', label='Extremo Esquerdo (Vales)')
        plt.plot(frames[extremes], x_smooth[extremes], "v", color='purple', markersize=8, label='Extremos Finais Usados')
        plt.xlabel("Frame")
        plt.ylabel("Posição X Normalizada")
        plt.legend()
        plt.grid(True)
        plt.show()

    if len(extremes) < 2:
        print("Movimento insuficiente para detectar tentativas.")
        return []

    # ------------------------------------------------------------
    # ETAPA 5: LÓGICA DE AGRUPAMENTO COM 3 CENÁRIOS
    # ------------------------------------------------------------
    segments = []
    
    if mode == 'so_ida_direcional':
        # CENÁRIO 2: (A->B = T1), (B->A = descarta), (A->B = T2)
        print("\nModo de detecção: 'Só Ida Direcional' (descarta voltas)")
        pos_extremos = x_smooth[extremes]
        if len(pos_extremos) < 2: return [] 
        
        direcao_da_ida = np.sign(pos_extremos[1] - pos_extremos[0])
        if direcao_da_ida > 0: print("Direção da 'ida' definida: Esquerda para a Direita.")
        else: print("Direção da 'ida' definida: Direita para a Esquerda.")
            
        for i in range(len(extremes) - 1):
            start_extremo_idx = extremes[i]
            end_extremo_idx = extremes[i+1]
            direcao_trecho_atual = np.sign(x_smooth[end_extremo_idx] - x_smooth[start_extremo_idx])
            
            if direcao_trecho_atual == direcao_da_ida:
                start_frame = frames[start_extremo_idx]
                end_frame = frames[end_extremo_idx]
                segments.append((int(start_frame), int(end_frame)))
                print(f"  → 'Ida' (direção correspondente) válida encontrada: frames {start_frame} a {end_frame}")
            else:
                start_frame = frames[start_extremo_idx]
                end_frame = frames[end_extremo_idx]
                print(f"  → 'Volta' (direção oposta) ignorada: frames {start_frame} a {end_frame}")

    elif mode == 'cada_trecho':
        # CENÁRIO 3: (A->B = T1), (B->A = T2), (A->B = T3)
        print("\nModo de detecção: 'Cada Trecho' (Ida = 1 tentativa, Volta = 1 tentativa)")
        for i in range(len(extremes) - 1):
            start = frames[extremes[i]]
            end = frames[extremes[i+1]]
            segments.append((int(start), int(end)))

    else: # Padrão ('simples')
        # CENÁRIO 1: (A->B + B->A = T1), (A->B + B->A = T2)
        print(f"\nModo de detecção: 'Ida e Volta' (A->B + B->A = 1 tentativa)")
        # Agrupa 0->2, 2->4, 4->6, etc.
        for i in range(0, len(extremes) - 1, 2):
            start = frames[extremes[i]]
            
            if i + 2 < len(extremes):
                end = frames[extremes[i + 2]]
                segments.append((int(start), int(end)))
            # Se não houver 'i+2', o loop para, ignorando o último trecho ímpar.
            
    print(f"\nTentativas detectadas: {len(segments)}")
    for i, (s, e) in enumerate(segments):
        print(f" → Tentativa {i+1}: frames {s} até {e}")

    return segments