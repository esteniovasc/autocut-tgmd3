import cv2

def divisao_uniforme(video_path: str, n_trials: int):
    """
    Divide o vídeo em n_trials partes iguais.
    Retorna uma lista de tuplas (start_frame, end_frame).
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise IOError(f"Erro ao abrir o vídeo: {video_path}")

    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()

    if total_frames == 0:
         raise ValueError("O vídeo parece estar vazio (0 frames).")

    duracao_tentativa = total_frames // n_trials
    tentativas = []

    for i in range(n_trials):
        inicio = i * duracao_tentativa
        # Garante que o último bloco vá até o final
        fim = (i + 1) * duracao_tentativa if i < n_trials - 1 else total_frames
        
        # -1 no 'fim' porque o corte é inclusivo (frame 0 até frame 99 são 100 frames)
        tentativas.append((inicio, fim - 1)) 

    return tentativas