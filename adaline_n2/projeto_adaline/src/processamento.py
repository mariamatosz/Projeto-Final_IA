import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

def gerar_dataset_base():
    alfabeto = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
    imagens = []
    letras = []
    for letra in alfabeto:
        img_pil = Image.new('L', (50, 50), color=255)
        draw = ImageDraw.Draw(img_pil)
        try:
            font = ImageFont.truetype("arial.ttf", 40)
        except IOError:
            font = ImageFont.load_default()
        draw.text((10, 0), letra, font=font, fill=0)
        img_cv2 = np.array(img_pil)
        imagens.append(img_cv2)
        letras.append(letra)
    return imagens, letras

def binarizar_e_redimensionar(img_cv2, tamanho=(20, 20)):
    _, binaria = cv2.threshold(img_cv2, 127, 1, cv2.THRESH_BINARY_INV)
    img_redimensionada = cv2.resize(binaria, tamanho, interpolation=cv2.INTER_NEAREST)
    return img_redimensionada

def pipeline_completo(img_cv2, tamanho=(20, 20)):
    """
    Executa o fluxo completo de processamento e retorna cada etapa
    para visualização no frontend.
    """
    passos = {}

    # Etapa 1 — Aquisição (imagem original já chegou)
    passos["1_aquisicao"] = {
        "descricao": "Aquisição da Imagem",
        "shape": list(img_cv2.shape),
    }

    # Etapa 2 — Escala de cinza (já é grayscale se vier do canvas)
    cinza = img_cv2 if len(img_cv2.shape) == 2 else cv2.cvtColor(img_cv2, cv2.COLOR_BGR2GRAY)
    passos["2_cinza"] = {
        "descricao": "Conversão para escala de cinza",
        "shape": list(cinza.shape),
        "min": int(cinza.min()),
        "max": int(cinza.max()),
    }

    # Etapa 3 — Redimensionamento para tamanho padrão intermediário
    redim = cv2.resize(cinza, (50, 50), interpolation=cv2.INTER_AREA)
    passos["3_redimensionamento"] = {
        "descricao": f"Redimensionamento para 50×50 (padronizar tamanhos)",
        "shape": list(redim.shape),
    }

    # Etapa 4 — Binarização
    _, binaria = cv2.threshold(redim, 127, 1, cv2.THRESH_BINARY_INV)
    passos["4_binarizacao"] = {
        "descricao": "Binarização — pixels transformados em 0 ou 1",
        "shape": list(binaria.shape),
        "valores_unicos": sorted([int(v) for v in np.unique(binaria)]),
    }

    # Etapa 5 — Redimensionamento final para entrada da rede
    final = cv2.resize(binaria, tamanho, interpolation=cv2.INTER_NEAREST)
    passos["5_redimensionamento_final"] = {
        "descricao": f"Redimensionamento final para {tamanho[0]}×{tamanho[1]}",
        "shape": list(final.shape),
    }

    # Etapa 6 — Vetorização / Extração
    vetor = final.flatten()
    # Converter para -1/+1 para o adaline
    vetor_bipolar = np.where(vetor == 1, 1, -1)
    passos["6_vetor"] = {
        "descricao": f"Vetorização — matriz {tamanho[0]}×{tamanho[1]} → vetor de {len(vetor)} elementos",
        "tamanho": int(len(vetor)),
        "amostra_inicio": [int(v) for v in vetor[:10]],
        "amostra_fim": [int(v) for v in vetor[-10:]],
        "pixels_ativos": int(np.sum(vetor)),
    }

    return passos, vetor_bipolar
