import numpy as np
from adaline import Adaline
from processamento import gerar_dataset_base, binarizar_e_redimensionar
from extracao import extrair_caracteristicas

class TreinadorOneVsAll:
    def __init__(self, taxa_aprendizado=0.0005, epocas=150):
        self.alfabeto = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
        self.modelos = {}
        self.taxa_aprendizado = taxa_aprendizado
        self.epocas = epocas

    def preparar_dados(self):
        imagens, letras = gerar_dataset_base()
        X = []
        y = []
        for img, letra in zip(imagens, letras):
            img_proc = binarizar_e_redimensionar(img)
            vetor = extrair_caracteristicas(img_proc)
            X.append(vetor)
            y.append(letra)
        return np.array(X), np.array(y)

    def treinar_rede(self, X, y):
        for letra in self.alfabeto:
            t_bipolar = np.where(y == letra, 1, -1)
            modelo = Adaline(self.taxa_aprendizado, self.epocas)
            modelo.treinar(X, t_bipolar)
            self.modelos[letra] = modelo
        return self.modelos
