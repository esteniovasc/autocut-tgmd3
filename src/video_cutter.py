import cv2
import os
import math

# --- PARÂMETROS DE SAÍDA FIXOS ---
OUTPUT_FPS = 30.0
OUTPUT_WIDTH = 1920
OUTPUT_HEIGHT = 1080
OUTPUT_SIZE = (OUTPUT_WIDTH, OUTPUT_HEIGHT)
# -----------------------------------

def cortar_e_salvar(video_path: str, lista_tentativas: list, output_dir="output", prefixo="trial"):
    """
    Recebe um vídeo e uma lista de tuplas (frame_inicio, frame_fim) e salva
    cada intervalo como um novo arquivo de vídeo, ajustando o framerate
    para manter a velocidade normal.
    """
    try:
        os.makedirs(output_dir, exist_ok=True)
        cap = cv2.VideoCapture(video_path)
        if not cap.isOpened():
            raise IOError(f"Não foi possível abrir o vídeo: {video_path}")

        # --- Parâmetros Originais do Vídeo ---
        orig_fps = cap.get(cv2.CAP_PROP_FPS)
        orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        orig_size = (orig_width, orig_height)

        # --- Parâmetros Finais (fixos) ---
        final_fps = OUTPUT_FPS
        final_size = OUTPUT_SIZE
        final_width, final_height = final_size

        precisa_redimensionar = final_size != orig_size
        fourcc = cv2.VideoWriter_fourcc(*'mp4v')

        # --- LÓGICA DE PULAR FRAMES (NOVA) ---
        # Se o FPS original for maior que o de saída, calculamos quantos frames pular.
        # Ex: 60fps -> 30fps, frame_step = 2. Vamos ler o frame 0, 2, 4, ...
        # Se o FPS original for menor ou igual, frame_step = 1 (lê todos).
        if orig_fps > final_fps and final_fps > 0:
            frame_step = round(orig_fps / final_fps)
        else:
            frame_step = 1 # Não pula frames
        # ------------------------------------

        print(f"Configuração de saída (fixa): {final_width}x{final_height} @ {final_fps:.2f}fps")
        if frame_step > 1:
            print(f"(Vídeo original de {orig_fps:.2f}fps. Lendo a cada {frame_step} frames para manter velocidade)")
        
        for i, (frame_inicio, frame_fim) in enumerate(lista_tentativas, 1):
            out_name = os.path.join(output_dir, f"{prefixo}_{i:03d}.mp4")
            out = cv2.VideoWriter(out_name, fourcc, final_fps, final_size)
            
            frame_atual = frame_inicio
            
            while frame_atual <= frame_fim:
                # Posiciona o leitor no frame exato que queremos
                cap.set(cv2.CAP_PROP_POS_FRAMES, frame_atual)
                ret, frame = cap.read()
                if not ret:
                    break
                
                if precisa_redimensionar:
                    frame_para_salvar = cv2.resize(frame, final_size, interpolation=cv2.INTER_AREA)
                else:
                    frame_para_salvar = frame
                
                out.write(frame_para_salvar)

                # Pula para o próximo frame a ser lido
                frame_atual += frame_step # <-- MUDANÇA CRÍTICA AQUI

            out.release()
            print(f"Salvo: {out_name} (Frames: {frame_inicio} a {frame_fim})")
            
    except Exception as e:
        print(f"Erro durante o corte: {e}")
    finally:
        if 'cap' in locals() and cap.isOpened():
            cap.release()
            
    print("Processo de corte finalizado.")