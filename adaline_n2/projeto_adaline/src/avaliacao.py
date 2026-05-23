import numpy as np

def calcular_acuracia(modelos, X, y):
    acertos = 0
    for xi, yi in zip(X, y):
        maior_ativacao = -float('inf')
        letra_prevista = None
        
        for letra, modelo in modelos.items():
            ativacao_linear = np.dot(xi, modelo.w) + modelo.b
            if ativacao_linear > maior_ativacao:
                maior_ativacao = ativacao_linear
                letra_prevista = letra
                
        if letra_prevista == yi:
            acertos += 1
    return (acertos / len(y)) * 100
