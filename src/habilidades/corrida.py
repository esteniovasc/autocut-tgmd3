import cv2
import mediapipe as mp
import numpy as np
from scipy.signal import find_peaks
import matplotlib.pyplot as plt

# --- CORREÇÃO AQUI ---
# Adicionamos '**kwargs' para que a função possa aceitar argumentos extras
# (como 'mode' e 'visual_debug') sem quebrar, mesmo que não os use.
def detect_trials(video_path: str, n_trials: int = None, plot: bool = False, **kwargs):
    """
    Detecta tentativas de 'corrida' usando MediaPipe Pose para extrair
    um sinal de energia (velocidade) e encontrar vales (paradas).
    
    Retorna uma lista de tuplas (frame_inicio, frame_fim).
    """
    
    # --------------------------
    # Abrir vídeo
    # --------------------------
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Erro ao abrir vídeo: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    
    if fps == 0:
        print("Aviso: FPS do vídeo é 0. Usando 30.0 como padrão.")
        fps = 30.0

    # --------------------------
    # Inicializar MediaPipe
    # --------------------------
    mp_pose = mp.solutions.pose
    pose = mp_pose.Pose(static_image_mode=False,
                         model_complexity=1,
                         enable_segmentation=False,
                         min_detection_confidence=0.5,
                         min_tracking_confidence=0.5)

    # --------------------------
    # ETAPA 1 - Extrair sinal de energia (velocidade média)
    # --------------------------
    velocidades = []
    timestamps = []
    frame_idx = 0
    prev_landmarks = None

    print("Extraindo poses e calculando energia (pode demorar um pouco)...")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        image_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        results = pose.process(image_rgb)

        if results.pose_landmarks:
            lm = results.pose_landmarks.landmark
            pontos = [
                lm[mp_pose.PoseLandmark.LEFT_ANKLE.value],
                lm[mp_pose.PoseLandmark.RIGHT_ANKLE.value],
                lm[mp_pose.PoseLandmark.LEFT_HIP.value],
                lm[mp_pose.PoseLandmark.RIGHT_HIP.value]
            ]

            if prev_landmarks is not None:
                vels = [np.sqrt((p.x - q.x)**2 + (p.y - q.y)**2) for p, q in zip(pontos, prev_landmarks)]
                velocidades.append(np.mean(vels))
                timestamps.append(frame_idx / fps)

            prev_landmarks = pontos
        else:
            if prev_landmarks is not None:
                velocidades.append(np.nan)
                timestamps.append(frame_idx / fps)

        frame_idx += 1
        if frame_idx % 100 == 0:
            print(f"  ... processado frame {frame_idx}/{frame_count}")

    cap.release()
    pose.close()

    if len(velocidades) == 0:
        raise ValueError("Nenhuma pose útil extraída. O vídeo pode estar vazio ou o modelo falhou.")

    velocidades = np.array(velocidades)
    timestamps = np.array(timestamps)

    # --------------------------
    # ETAPA 2 - Pré-processamento: interpolar NaNs e suavizar
    # --------------------------
    nan_mask = np.isnan(velocidades)
    if np.any(nan_mask):
        not_nan_idx = np.flatnonzero(~nan_mask)
        if len(not_nan_idx) >= 2:
            velocidades[nan_mask] = np.interp(np.flatnonzero(nan_mask), not_nan_idx, velocidades[not_nan_idx])
        else:
            raise ValueError("Muitos frames sem pose detectada. Considere vídeo com melhor visibilidade.")

    window_size = max(3, int(round(fps * 0.08)))
    kernel = np.ones(window_size) / window_size
    smoothed = np.convolve(velocidades, kernel, mode='same')

    # --------------------------
    # ETAPA 3 - Detectar vales (paradas / freadas)
    # --------------------------
    min_distance_sec = 0.8
    distance_frames = max(1, int(round(min_distance_sec * fps)))
    
    prominence_val = np.max(smoothed) * 0.10
    prominence = max(prominence_val, 1e-6)

    vales, _ = find_peaks(-smoothed, distance=distance_frames, prominence=prominence)
    print(f"Vales (paradas) detectados: {len(vales)}")

    # --------------------------
    # ETAPA 4 - Agrupar vales em tentativas
    # --------------------------
    detected_trials = []
    K = len(vales)

    if K < 2:
        print("Poucas paradas detectadas. Não foi possível segmentar tentativas.")
        return [] 

    last_frame_index = frame_idx - 1 
    for i in range(0, K, 2):
        if i == 0:
            start_frame_of_attempt = 0
        else:
            start_frame_of_attempt = vales[i]

        if (i + 2) < K:
            end_frame_of_attempt = vales[i + 2]
        else:
            end_frame_of_attempt = last_frame_index

        start_frame_video = max(0, int(start_frame_of_attempt + 1))
        end_frame_video = min(last_frame_index, int(end_frame_of_attempt + 1))

        if end_frame_video <= start_frame_video:
            end_frame_video = min(last_frame_index, start_frame_video + int(round(0.5 * fps))) 

        detected_trials.append((start_frame_video, end_frame_video))

    print(f"Tentativas agrupadas: {len(detected_trials)}")

    # --------------------------
    # ETAPA 6 - Plot de verificação (Opcional)
    # --------------------------
    if plot:
        print("Gerando gráfico de depuração...")
        plt.figure(figsize=(12, 4.5))
        t = timestamps
        plt.plot(t, smoothed, label="Energia do movimento (suavizado)", linewidth=1.2)
        plt.scatter(t[vales], smoothed[vales], color="red", label="Paradas detectadas (vales)")

        colors = ["#ffd699", "#d6b3ff", "#b7e4c7", "#f4c2c2", "#ffe4b5"]
        for idx, (s_frame, e_frame) in enumerate(detected_trials):
            start_t = s_frame / fps
            end_t = e_frame / fps
            plt.axvspan(start_t, end_t, color=colors[idx % len(colors)], alpha=0.35)

        plt.title("Detecção de Tentativas (corrida) — segmentos salvos")
        plt.xlabel("Tempo (s)")
        plt.ylabel("Energia média (velocidade)")
        plt.grid(alpha=0.3)
        plt.legend()
        plt.tight_layout()
        plt.show() 

    return detected_trials