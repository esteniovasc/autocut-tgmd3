from divisao_uniforme import divisao_uniforme
from habilidades import corrida as corrida_velocidade # Renomeamos o import para clareza
from habilidades import locomotor_geral # <-- NOVO IMPORT
# Importe outras habilidades aqui
# from habilidades import arremesso, chute

# --- NOVO ---
# Lista de todas as habilidades que usam a lógica de deslocamento A->B
HABILIDADES_LOCOMOTORAS = {
    "correr",
    "galopar",
    "saltar_com_um_pe",
    "skip",
    "salto_horizontal",
    "deslizar"
}
# -------------

def detectar_tentativas(video_path: str, habilidade: str, n_trials: int = None, 
                        forcar_divisao_uniforme: bool = False, **kwargs):
    """
    Ponto de entrada principal para detecção de tentativas.
    Repassa kwargs (como 'plot', 'mode', 'visual_debug') para a função.
    Retorna uma lista de tuplas (frame_inicio, frame_fim).
    """
    
    if forcar_divisao_uniforme:
        if not n_trials:
             raise ValueError("n_trials é obrigatório para split uniforme.")
        print(f"Forçando divisão uniforme em {n_trials} partes.")
        return divisao_uniforme(video_path, n_trials)

    # Mapeamento das lógicas de detecção
    # (Esta seção foi totalmente refatorada)
    
    if habilidade in HABILIDADES_LOCOMOTORAS:
        # Se a habilidade for C-qualquer uma das 6, usa a lógica geral
        print(f"Habilidade '{habilidade}' detectada como Locomotora. Usando lógica de Extremos (A->B).")
        funcao_deteccao = locomotor_geral.detect_trials
    
    elif habilidade == "corrida_velocidade":
        # Mantemos a lógica de velocidade como uma opção separada
        print("Usando lógica de 'corrida_velocidade' (análise de energia).")
        funcao_deteccao = corrida_velocidade.detect_trials
        
    # --- EXEMPLO DE FUTURAS HABILIDADES ---
    # elif habilidade == "arremesso":
    #     print("Usando lógica de 'arremesso'.")
    #     funcao_deteccao = arremesso.detect_trials
    # -------------------------------------
        
    else:
        raise ValueError(f"Habilidade '{habilidade}' não suportada ou não mapeada no dispatcher.py.")
    
    # Passa n_trials e os kwargs (plot, mode, etc.)
    return funcao_deteccao(video_path, n_trials=n_trials, **kwargs)