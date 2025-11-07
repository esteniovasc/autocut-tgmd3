import argparse
import os
from dispatcher import detectar_tentativas
from video_cutter import cortar_e_salvar

def main():
    parser = argparse.ArgumentParser(description="Autocut TGMD - Processador de Habilidades")
    
    # --- Argumentos Obrigatórios ---
    parser.add_argument("video_path", help="Caminho do vídeo de origem")
    parser.add_argument("habilidade", help="Nome da habilidade (ex: corrida, galopar, etc.)")

    # --- Flags Opcionais de Comportamento ---
    parser.add_argument("--split-uniforme", 
                        action="store_true", 
                        help="Força a divisão em N partes iguais (ignora detecção da habilidade)")
    parser.add_argument("--n-trials", 
                        type=int, 
                        default=None, 
                        help="Número de tentativas (obrigatório se usar --split-uniforme)")

    # --- Flags Específicas de Habilidades ---
    parser.add_argument("--mode", 
                        default="simples", 
                        help="Modo de detecção (ex: 'simples', 'ida', 'cada_trecho')")
    parser.add_argument("--visual-debug", 
                        action="store_true", 
                        help="Exibe a janela de depuração do MediaPipe (se suportado)")

    # --- Flags Opcionais de Saída ---
    parser.add_argument("--prefix", 
                        default=None, 
                        help="Prefixo dos arquivos de saída (default: usa o nome da 'habilidade')")
    parser.add_argument("--plot", 
                        action="store_true", 
                        help="Exibe um gráfico de depuração da detecção (se suportado)")
    
    args = parser.parse_args()

    # --- Validação de Argumentos ---
    if args.split_uniforme:
        if not args.n_trials or args.n_trials < 2:
            parser.error("--split-uniforme requer --n-trials (um valor >= 2).")
    
    # --- LÓGICA DE DIRETÓRIO AUTOMÁTICO (ATUALIZADA) ---
    
    # 1. Define a pasta raiz de todos os resultados
    pasta_raiz_resultados = "resultados"
    
    # 2. Pega o nome base do arquivo (ex: "meu_video.mp4")
    nome_base_arquivo = os.path.basename(args.video_path)
    
    # 3. Remove a extensão (ex: "meu_video")
    nome_pasta_video, _ = os.path.splitext(nome_base_arquivo)
    
    # 4. Combina tudo: "resultados/meu_video"
    output_dir_calculado = os.path.join(pasta_raiz_resultados, nome_pasta_video)
    # ----------------------------------------------------

    try:
        print(f"Processando vídeo: {args.video_path}")
        print(f"Habilidade: {args.habilidade}")
        print(f"Diretório de Saída: {output_dir_calculado}")

        # 1. DETECÇÃO
        kwargs_deteccao = {
            'plot': args.plot,
            'mode': args.mode,
            'visual_debug': args.visual_debug
        }
        
        lista_tentativas = detectar_tentativas(
            video_path=args.video_path,
            habilidade=args.habilidade,
            n_trials=args.n_trials,
            forcar_divisao_uniforme=args.split_uniforme, 
            **kwargs_deteccao
        )
        
        if not lista_tentativas:
            print("Nenhuma tentativa foi detectada. Encerrando.")
            return

        print(f"Detecção concluída. {len(lista_tentativas)} tentativas encontradas:")
        for i, (inicio, fim) in enumerate(lista_tentativas, 1):
            print(f"  {i}: frame {inicio}..{fim}")

        # 2. CORTE
        prefixo_saida = args.prefix or args.habilidade
        
        print(f"\nIniciando cortes (prefixo: '{prefixo_saida}')...")
        cortar_e_salvar(
            video_path=args.video_path,
            lista_tentativas=lista_tentativas,
            output_dir=output_dir_calculado, # <-- Passa o novo caminho
            prefixo=prefixo_saida
        )

    except Exception as e:
        print(f"Erro fatal: {e}")

if __name__ == "__main__":
    main()